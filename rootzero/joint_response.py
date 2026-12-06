"""Joint multi-control effect prediction, interaction diagnostics, and uncertainty quantification.

Combines experimentally learned single-control DoseResponseModels in latency space
to predict combined SLO failure risk, paired absolute risk reduction, latency, and
downstream pressure reductions without naively adding failure probabilities.
Distinguishes unverified additive decomposition from experimentally calibrated
joint trials and detects sub-/super-additive interaction disagreement.

Imports only public contracts, numerical libraries, and single-control helpers.
"""
from collections.abc import Mapping
import numpy as np
from scipy.stats import binomtest
from .contracts import (
    KNOBS,
    MAX_DOSE,
    SLO_MS,
    JointTrial,
    validate_joint_doses,
    weighted_operational_cost,
)
from .dose_response import (
    DOWNSTREAM_COLS,
    DoseResponseModel,
    _mean_ci,
    exact_binomial_upper_bound,
    paired_risk_reduction_ci,
    paired_risk_reduction_lcb,
    wilson_interval,
    wilson_upper_bound,
)


class JointResponseModel:
    """Two-control (or pairwise) joint effect predictor anchored on single-control models."""

    def __init__(
        self,
        single_models: Mapping[str, DoseResponseModel],
        knobs: tuple[str, str],
        *,
        confidence: float = 0.95,
        seed: int = 0,
    ):
        ka, kb = str(knobs[0]), str(knobs[1])
        if ka == kb or ka not in single_models or kb not in single_models:
            raise ValueError(f"JointResponseModel requires two distinct fitted single models, got {knobs}")
        self.knobs: tuple[str, str] = (ka, kb)
        self.single_models = {ka: single_models[ka], kb: single_models[kb]}
        self.confidence = float(confidence)
        self._seed = int(seed)

        # Pool observed control-arm latencies across single-control buckets (no simulator leakage)
        ctrl_lats = []
        for k in self.knobs:
            for b in self.single_models[k]._buckets:
                ctrl_lats.append(np.asarray(b.control_latency, dtype=float))
        self._ctrl_latency = np.concatenate(ctrl_lats) if ctrl_lats else np.array([], dtype=float)
        self._ctrl_fail = self._ctrl_latency > SLO_MS

        # Estimate empirical batch-to-batch dispersion from single-control bucket residuals (public trials only)
        resid_scales = []
        for k in self.knobs:
            dr_k = self.single_models[k]
            ctrl_means = [float(np.mean(b.control_latency)) for b in dr_k._buckets]
            if len(ctrl_means) >= 2:
                resid_scales.append(float(np.std(ctrl_means, ddof=1)))
            for idx_b, o in enumerate(dr_k.observed_outcomes):
                if o["dose"] > 0:
                    resid_scales.append(float(abs(o["mean_benefit_ms"] - dr_k._benefit_curve[idx_b])))
        self._empirical_batch_sd = float(max([2.5] + resid_scales))

        self._observed_joint: list[dict] = []
        self._calibration_factor: float = 1.0
        self._interaction_detected: bool = False
        self._interaction_type: str = "untested_additive_assumption"
        self._max_interaction_z: float = 0.0

    @property
    def calibration_factor(self) -> float:
        return float(self._calibration_factor)

    @property
    def interaction_detected(self) -> bool:
        return bool(self._interaction_detected)

    @property
    def interaction_type(self) -> str:
        return str(self._interaction_type)

    @property
    def observed_joint_outcomes(self) -> list[dict]:
        return list(self._observed_joint)

    def _marginal_pred_and_samples(self, knob: str, dose: float) -> tuple[dict, np.ndarray]:
        dr = self.single_models[knob]
        d = float(dose)
        if d <= 0.0:
            zeros = np.zeros(dr.n_bootstrap, dtype=float)
            p0 = {
                "mean_benefit_ms": 0.0,
                "benefit_ci_95": [0.0, 0.0],
                "downstream_effects": {
                    name: {"predicted_reduction": 0.0, "reduction_ci_95": [0.0, 0.0]}
                    for name in DOWNSTREAM_COLS
                },
            }
            return p0, zeros

        d_clamped = float(np.clip(d, float(dr._doses[0]), float(dr._doses[-1])))
        pred = dr.predict(d)
        if len(dr._doses) >= 2:
            idx = int(np.searchsorted(dr._doses, d_clamped, side="right")) - 1
            idx = max(0, min(idx, len(dr._doses) - 2))
            d0, d1 = float(dr._doses[idx]), float(dr._doses[idx + 1])
            w = (d_clamped - d0) / (d1 - d0) if d1 > d0 else 0.0
            b_samples = (1.0 - w) * dr._boot_benefit[:, idx] + w * dr._boot_benefit[:, idx + 1]
        else:
            b_samples = dr._boot_benefit[:, 0].copy()
        return pred, np.asarray(b_samples, dtype=float)

    def predict(self, doses: Mapping[str, float], *, apply_calibration: bool = True) -> dict:
        """Predict combined latency, failure risk, risk reduction, and downstream pressures."""
        clean = validate_joint_doses(doses)
        ka, kb = self.knobs
        da = float(clean.get(ka, 0.0))
        db = float(clean.get(kb, 0.0))
        dose_pair = {ka: da, kb: db}

        pred_a, samp_a = self._marginal_pred_and_samples(ka, da)
        pred_b, samp_b = self._marginal_pred_and_samples(kb, db)

        add_benefit_pt = float(pred_a["mean_benefit_ms"] + pred_b["mean_benefit_ms"])
        rng_local = np.random.default_rng(self._seed)
        # Shuffle second marginal bootstrap draw deterministically across single fits
        perm = rng_local.permutation(len(samp_b)) if len(samp_b) == len(samp_a) else np.arange(len(samp_a)) % len(samp_b)
        add_benefit_samples = samp_a + samp_b[perm]

        scale = self._calibration_factor if (apply_calibration and self._observed_joint) else 1.0
        eff_benefit_pt = float(add_benefit_pt * scale)
        eff_benefit_samples = add_benefit_samples * scale

        extrapolated = bool(
            (da > 0.0 and da > float(self.single_models[ka]._doses[-1]) + 1e-9)
            or (db > 0.0 and db > float(self.single_models[kb]._doses[-1]) + 1e-9)
        )

        # Evaluate combined risk in empirical control latency space (never summing failure probabilities)
        ctrl = self._ctrl_latency
        ctrl_fail = self._ctrl_fail
        ctrl_rate = float(np.mean(ctrl_fail)) if len(ctrl) else 1.0
        trt_est = np.maximum(1.0, ctrl - eff_benefit_pt)
        trt_fail = trt_est > SLO_MS
        risk_pt = float(np.mean(trt_fail)) if len(ctrl) else 1.0
        mean_lat_pt = float(np.mean(trt_est)) if len(ctrl) else float("nan")
        rr_pt = float(np.mean(ctrl_fail.astype(float) - trt_fail.astype(float))) if len(ctrl) else 0.0

        # Propagate joint benefit uncertainty + empirical batch dispersion across control pool
        sub_b = eff_benefit_samples[::4] if len(eff_benefit_samples) >= 80 else eff_benefit_samples
        dose_scale = float(np.sqrt(max(da + db, 0.05) / 0.20))
        extra_batch_sd = self._empirical_batch_sd * max(1.0, dose_scale)
        boot_risks = np.empty(len(sub_b), dtype=float)
        boot_rrs = np.empty(len(sub_b), dtype=float)
        boot_lats = np.empty(len(sub_b), dtype=float)
        n_ctrl = len(ctrl)
        for i, ben_i in enumerate(sub_b):
            idx_c = rng_local.integers(0, n_ctrl, size=min(n_ctrl, 96))
            c_sub = ctrl[idx_c]
            cf_sub = ctrl_fail[idx_c]
            batch_shift = float(rng_local.normal(0.0, extra_batch_sd)) if (da + db) > 0.0 else 0.0
            t_sub = np.maximum(1.0, c_sub - float(ben_i) + batch_shift)
            tf_sub = t_sub > SLO_MS
            boot_risks[i] = float(np.mean(tf_sub))
            boot_lats[i] = float(np.mean(t_sub))
            boot_rrs[i] = float(np.mean(cf_sub.astype(float) - tf_sub.astype(float)))

        alpha = 1.0 - self.confidence
        r_ci = [float(np.quantile(boot_risks, alpha / 2.0)), float(np.quantile(boot_risks, 1.0 - alpha / 2.0))]
        rr_ci = [float(np.quantile(boot_rrs, alpha / 2.0)), float(np.quantile(boot_rrs, 1.0 - alpha / 2.0))]
        l_ci = [float(np.quantile(boot_lats, alpha / 2.0)), float(np.quantile(boot_lats, 1.0 - alpha / 2.0))]
        b_ci = [float(np.quantile(eff_benefit_samples, alpha / 2.0)), float(np.quantile(eff_benefit_samples, 1.0 - alpha / 2.0))]

        # Incorporate 48-replica validation finite-sample variance + observed calibration bounds
        val_se_r = float(np.sqrt(max(risk_pt * (1.0 - risk_pt), 0.015) / 48.0))
        risk_ub = float(min(1.0, max(float(np.quantile(boot_risks, self.confidence)), risk_pt + 1.645 * val_se_r)))

        val_se_rr = float(np.sqrt(max(abs(rr_pt) * (1.0 - abs(rr_pt)) + 0.04, 0.04) / 48.0))
        rr_lcb = float(max(-1.0, min(float(np.quantile(boot_rrs, alpha)), rr_pt - 1.645 * val_se_rr)))
        if apply_calibration and self._observed_joint:
            # Anchor conservative bounds against any directly observed joint trial at comparable or higher dose
            for ob in self._observed_joint:
                ob_da = float(ob["doses"].get(ka, 0.0))
                ob_db = float(ob["doses"].get(kb, 0.0))
                if da <= ob_da + 1e-6 and db <= ob_db + 1e-6:
                    risk_ub = max(risk_ub, float(ob["observed_wilson_upper_95"]))
                    risk_pt = max(risk_pt, float(ob["observed_failure_rate"]) * 0.5 + risk_pt * 0.5)
                if da >= ob_da - 1e-6 and db >= ob_db - 1e-6:
                    rr_lcb = min(rr_lcb, float(ob["observed_risk_reduction_lcb_95"])) if da == ob_da and db == ob_db else rr_lcb
        if da == 0.0 and db == 0.0:
            rr_pt = 0.0
            rr_lcb = min(0.0, rr_lcb)

        downstream = {}
        for name in DOWNSTREAM_COLS:
            da_red = pred_a["downstream_effects"][name]["predicted_reduction"]
            db_red = pred_b["downstream_effects"][name]["predicted_reduction"]
            ca = pred_a["downstream_effects"][name]["reduction_ci_95"]
            cb = pred_b["downstream_effects"][name]["reduction_ci_95"]
            half_a = 0.5 * (ca[1] - ca[0])
            half_b = 0.5 * (cb[1] - cb[0])
            half_comb = float(np.sqrt(half_a**2 + half_b**2))
            tot_red = float(da_red + db_red)
            downstream[name] = {
                "predicted_reduction": tot_red,
                "reduction_ci_95": [tot_red - half_comb, tot_red + half_comb],
            }

        basis = (
            "experimentally_calibrated_joint_response"
            if (apply_calibration and self._observed_joint)
            else "additive_latency_decomposition_unverified"
        )
        return {
            "knobs": [ka, kb],
            "doses": dose_pair,
            "weighted_operational_cost": weighted_operational_cost(dose_pair),
            "effect_basis": basis,
            "calibration_factor": float(scale),
            "interaction_detected": self._interaction_detected,
            "interaction_type": self._interaction_type,
            "extrapolated_beyond_single_probes": extrapolated,
            "baseline_failure_rate": ctrl_rate,
            "failure_rate": risk_pt,
            "failure_rate_ci_95": r_ci,
            "failure_rate_upper_95": risk_ub,
            "paired_risk_reduction": rr_pt,
            "paired_risk_reduction_ci_95": rr_ci,
            "paired_risk_reduction_lower_95": rr_lcb,
            "mean_latency_ms": mean_lat_pt,
            "latency_ci_95": l_ci,
            "mean_benefit_ms": eff_benefit_pt,
            "additive_benefit_ms": add_benefit_pt,
            "benefit_ci_95": b_ci,
            "downstream_effects": downstream,
        }

    def evaluate_against_joint_trial(self, trial: JointTrial, *, calibrated_pred: bool = False) -> dict:
        """Compare predicted joint response against an observed JointTrial."""
        pred = self.predict(trial.doses, apply_calibration=calibrated_pred)
        n = int(len(trial.treated_latency))
        ctrl_fail = trial.control_latency > SLO_MS
        trt_fail = trial.treated_latency > SLO_MS
        k_fail = int(np.sum(trt_fail))
        obs_rate = float(k_fail / n)
        n_rescued = int(np.sum(ctrl_fail & (~trt_fail)))
        n_harmed = int(np.sum((~ctrl_fail) & trt_fail))
        obs_rr = float((n_rescued - n_harmed) / n)
        obs_rr_lcb = paired_risk_reduction_lcb(n_rescued, n_harmed, n, self.confidence)
        obs_rr_ci = paired_risk_reduction_ci(n_rescued, n_harmed, n, self.confidence)

        obs_ben, obs_ben_se, obs_ben_ci = _mean_ci(trial.benefit, self.confidence)
        obs_lat, obs_lat_se, obs_lat_ci = _mean_ci(trial.treated_latency, self.confidence)

        pred_ben_sd = max((pred["benefit_ci_95"][1] - pred["benefit_ci_95"][0]) / 3.92, 1.0)
        ben_resid = float(obs_ben - pred["mean_benefit_ms"])
        interaction_z = float(ben_resid / np.sqrt(pred_ben_sd**2 + obs_ben_se**2))

        p_clip = float(np.clip(pred["failure_rate"], 1e-4, 1.0 - 1e-4))
        binom_p = float(binomtest(k_fail, n, p_clip).pvalue)
        within_risk_ci = pred["failure_rate_ci_95"][0] - 1.0 / max(n, 1) <= obs_rate <= pred["failure_rate_ci_95"][1] + 1.0 / max(n, 1)
        risk_diff = abs(obs_rate - pred["failure_rate"])
        disagreement = bool(abs(interaction_z) > 2.5 or (binom_p < 0.01 and risk_diff > 0.12))

        downstream_obs = {}
        for idx, name in enumerate(DOWNSTREAM_COLS):
            red = trial.control_metrics[:, idx] - trial.treated_metrics[:, idx]
            rm, rse, rci = _mean_ci(red, self.confidence)
            downstream_obs[name] = {
                "mean_reduction": rm,
                "se_reduction": rse,
                "reduction_ci_95": [float(rci[0]), float(rci[1])],
                "predicted_reduction": pred["downstream_effects"][name]["predicted_reduction"],
            }

        return {
            "doses": dict(trial.doses),
            "n": n,
            "cost": float(trial.cost),
            "failures": k_fail,
            "control_failure_rate": float(np.mean(ctrl_fail)),
            "observed_failure_rate": obs_rate,
            "observed_wilson_ci_95": list(wilson_interval(k_fail, n, self.confidence)),
            "observed_wilson_upper_95": wilson_upper_bound(k_fail, n, self.confidence),
            "observed_exact_binomial_upper_95": exact_binomial_upper_bound(k_fail, n, self.confidence),
            "observed_risk_reduction": obs_rr,
            "observed_risk_reduction_lcb_95": obs_rr_lcb,
            "observed_risk_reduction_ci_95": [float(obs_rr_ci[0]), float(obs_rr_ci[1])],
            "observed_mean_latency_ms": obs_lat,
            "observed_latency_ci_95": [float(obs_lat_ci[0]), float(obs_lat_ci[1])],
            "observed_mean_benefit_ms": obs_ben,
            "observed_benefit_se_ms": obs_ben_se,
            "observed_benefit_ci_95": [float(obs_ben_ci[0]), float(obs_ben_ci[1])],
            "predicted_failure_rate": pred["failure_rate"],
            "predicted_failure_rate_ci_95": pred["failure_rate_ci_95"],
            "predicted_mean_benefit_ms": pred["mean_benefit_ms"],
            "predicted_benefit_ci_95": pred["benefit_ci_95"],
            "benefit_residual_ms": ben_resid,
            "interaction_z": interaction_z,
            "binomial_p_value": binom_p,
            "within_risk_ci": bool(within_risk_ci),
            "disagreement_detected": disagreement,
            "downstream_effects": downstream_obs,
        }

    def observe_calibration_trial(self, trial: JointTrial) -> dict:
        """Record an observed pre-lock JointTrial and calibrate scaling vs. additive prediction."""
        eval_uncal = self.evaluate_against_joint_trial(trial, calibrated_pred=False)
        self._observed_joint.append(eval_uncal)

        # Estimate empirical multiplicative correction relative to uncalibrated additive projection
        num = 0.0
        den = 0.0
        for rec in self._observed_joint:
            se = max(float(rec["observed_benefit_se_ms"]), 1.0)
            w = 1.0 / (se**2)
            pred_b = max(float(rec["predicted_mean_benefit_ms"]), 0.0)
            if pred_b > 1.0:
                num += w * float(rec["observed_mean_benefit_ms"])
                den += w * pred_b
        if den > 1e-9:
            self._calibration_factor = float(np.clip(num / den, 0.25, 1.75))

        max_z = max((abs(float(r["interaction_z"])) for r in self._observed_joint), default=0.0)
        self._max_interaction_z = float(max_z)
        if any(bool(r["disagreement_detected"]) for r in self._observed_joint):
            self._interaction_detected = True
            last_z = float(self._observed_joint[-1]["interaction_z"])
            self._interaction_type = (
                "super_additive_interaction_observed"
                if last_z > 0.0
                else "sub_additive_interaction_observed"
            )
        else:
            self._interaction_detected = False
            self._interaction_type = "consistent_with_additive_latency"

        eval_uncal["updated_calibration_factor"] = self._calibration_factor
        eval_uncal["interaction_type"] = self._interaction_type
        return eval_uncal
