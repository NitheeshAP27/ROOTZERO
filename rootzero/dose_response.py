"""Dose-response learning, uncertainty quantification, and mismatch diagnostics.

Fits a conservative monotone risk and latency response curve from paired
interventional trials (e.g., 0%, 5%, 10%, 20%), predicts intermediate untested
doses (including 7%), quantifies uncertainty via Wilson bounds and
episode-level stratified bootstrap, and detects nonlinearity / model mismatch.

Imports only public contracts and numerical libraries.
"""
from dataclasses import dataclass
from typing import Sequence
import numpy as np
from scipy.stats import beta as beta_dist, chi2, norm, t as student_t, binomtest
from .contracts import KNOBS, SLO_MS, MAX_DOSE, Trial

DOWNSTREAM_COLS = ("demand", "cache_pressure", "db_pressure", "worker_pressure", "log_pressure")
DEFAULT_PROBE_DOSES = (0.0, 0.05, 0.10, 0.20)


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided Wilson score confidence interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 1.0)
    z = float(norm.ppf(0.5 + confidence / 2.0))
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def wilson_upper_bound(k: int, n: int, confidence: float = 0.95) -> float:
    """One-sided Wilson score upper bound for failure probability k/n."""
    if n <= 0:
        return 1.0
    z = float(norm.ppf(confidence))
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    margin = (z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return float(min(1.0, center + margin))


def exact_binomial_upper_bound(k: int, n: int, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson exact binomial upper confidence bound for k/n."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k < 0:
        raise ValueError("k must be non-negative")
    return float(beta_dist.ppf(confidence, k + 1, n - k))


def paired_risk_reduction_lcb(
    n_rescued: int,
    n_harmed: int,
    n: int,
    confidence: float = 0.95,
) -> float:
    """One-sided Agresti-Min / Bonett-Price adjusted paired risk-reduction lower bound.

    Models matched paired episode differences d_i = 1[ctrl_fail] - 1[trt_fail] in {-1, 0, +1}
    with +0.5 continuity adjustment per 2x2 cell (+2 to n) to avoid zero-variance collapse,
    and Student-t_{n-1} quantile for finite-sample conservatism.
    """
    if n <= 1:
        return -1.0
    n_adj = float(n + 2)
    diff = float(n_rescued - n_harmed)
    delta_adj = diff / n_adj
    var_sum = float(n_rescued + n_harmed + 1) - (diff**2) / n_adj
    se_adj = float(np.sqrt(max(var_sum, 1e-12) / (n_adj * (n_adj - 1.0))))
    tcrit = float(student_t.ppf(confidence, df=n - 1))
    return float(max(-1.0, delta_adj - tcrit * se_adj))


def paired_risk_reduction_ci(
    n_rescued: int,
    n_harmed: int,
    n: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Two-sided adjusted paired confidence interval for absolute risk reduction."""
    if n <= 1:
        return (-1.0, 1.0)
    n_adj = float(n + 2)
    diff = float(n_rescued - n_harmed)
    delta_adj = diff / n_adj
    var_sum = float(n_rescued + n_harmed + 1) - (diff**2) / n_adj
    se_adj = float(np.sqrt(max(var_sum, 1e-12) / (n_adj * (n_adj - 1.0))))
    tcrit = float(student_t.ppf(0.5 + confidence / 2.0, df=n - 1))
    return (float(max(-1.0, delta_adj - tcrit * se_adj)), float(min(1.0, delta_adj + tcrit * se_adj)))


def _mean_ci(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float, tuple[float, float]]:
    n = len(values)
    mean = float(np.mean(values))
    if n <= 1:
        return mean, 0.0, (mean, mean)
    se = float(np.std(values, ddof=1) / np.sqrt(n))
    tcrit = float(student_t.ppf(0.5 + confidence / 2.0, df=n - 1))
    return mean, se, (mean - tcrit * se, mean + tcrit * se)


def pava_nonincreasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm for a non-increasing sequence."""
    blocks = [[float(v), float(w), 1] for v, w in zip(values, weights)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:
            w_tot = blocks[i][1] + blocks[i + 1][1]
            val = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / max(w_tot, 1e-12)
            blocks[i] = [val, w_tot, blocks[i][2] + blocks[i + 1][2]]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out = []
    for val, _, cnt in blocks:
        out.extend([val] * cnt)
    return np.asarray(out, dtype=float)


def pava_nondecreasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm for a non-decreasing sequence."""
    return -pava_nonincreasing(-np.asarray(values, dtype=float), np.asarray(weights, dtype=float))


@dataclass
class _DoseBucket:
    dose: float
    control_latency: np.ndarray
    treated_latency: np.ndarray
    control_metrics: np.ndarray
    treated_metrics: np.ndarray
    total_cost: float


class DoseResponseModel:
    """Nonparametric monotone dose-response model with episode-level bootstrap CIs."""

    def __init__(self, *, confidence: float = 0.95, n_bootstrap: int = 400, seed: int = 0):
        self.confidence = float(confidence)
        self.n_bootstrap = int(n_bootstrap)
        self.rng = np.random.default_rng(seed)
        self.knob: str | None = None
        self._buckets: list[_DoseBucket] = []
        self._doses: np.ndarray = np.array([], dtype=float)
        self._observed: list[dict] = []
        self._risk_curve: np.ndarray = np.array([], dtype=float)
        self._risk_red_curve: np.ndarray = np.array([], dtype=float)
        self._latency_curve: np.ndarray = np.array([], dtype=float)
        self._benefit_curve: np.ndarray = np.array([], dtype=float)
        self._downstream_curves: dict[str, np.ndarray] = {}
        self._boot_risk: np.ndarray = np.array([], dtype=float)
        self._boot_risk_red: np.ndarray = np.array([], dtype=float)
        self._boot_latency: np.ndarray = np.array([], dtype=float)
        self._boot_benefit: np.ndarray = np.array([], dtype=float)
        self._boot_downstream: dict[str, np.ndarray] = {}
        self.monotone_supported: bool = False
        self.nonlinear_detected: bool = False
        self.non_monotone_risk_detected: bool = False
        self.mismatch_warning: bool = False
        self.mismatch_details: dict = {}

    @property
    def observed_doses(self) -> list[float]:
        return [float(d) for d in self._doses]

    @property
    def observed_outcomes(self) -> list[dict]:
        return list(self._observed)

    def fit(self, trials: Sequence[Trial], knob: str | None = None) -> "DoseResponseModel":
        if not trials:
            raise ValueError("Cannot fit DoseResponseModel without trials.")
        knobs = {t.knob for t in trials}
        if knob is not None:
            if any(t.knob != knob for t in trials):
                raise ValueError(f"Expected all trials for knob '{knob}', got {knobs}")
            self.knob = knob
        elif len(knobs) != 1:
            raise ValueError(f"Trials must belong to a single knob, got {knobs}")
        else:
            self.knob = next(iter(knobs))

        grouped: dict[float, list[Trial]] = {}
        for tr in trials:
            key = round(float(tr.level), 6)
            grouped.setdefault(key, []).append(tr)

        self._buckets = []
        for d in sorted(grouped):
            grp = grouped[d]
            self._buckets.append(
                _DoseBucket(
                    dose=d,
                    control_latency=np.concatenate([t.control_latency for t in grp]),
                    treated_latency=np.concatenate([t.treated_latency for t in grp]),
                    control_metrics=np.concatenate([t.control_metrics for t in grp], axis=0),
                    treated_metrics=np.concatenate([t.treated_metrics for t in grp], axis=0),
                    total_cost=float(sum(t.cost for t in grp)),
                )
            )

        self._doses = np.array([b.dose for b in self._buckets], dtype=float)
        self._observed = [self._summarize_bucket(b) for b in self._buckets]
        self._check_support_and_mismatch()
        self._fit_curves_and_bootstrap()
        return self

    def _summarize_bucket(self, b: _DoseBucket) -> dict:
        n = len(b.treated_latency)
        ctrl_failures = b.control_latency > SLO_MS
        failures = b.treated_latency > SLO_MS
        k_fail = int(np.sum(failures))
        k_ctrl_fail = int(np.sum(ctrl_failures))
        n_rescued = int(np.sum(ctrl_failures & (~failures)))
        n_harmed = int(np.sum((~ctrl_failures) & failures))
        rate = float(k_fail / n)
        ctrl_rate = float(k_ctrl_fail / n)
        risk_red = float((n_rescued - n_harmed) / n)
        risk_red_lcb = paired_risk_reduction_lcb(n_rescued, n_harmed, n, self.confidence)
        risk_red_ci = paired_risk_reduction_ci(n_rescued, n_harmed, n, self.confidence)
        ci_low, ci_high = wilson_interval(k_fail, n, self.confidence)
        ub = wilson_upper_bound(k_fail, n, self.confidence)

        lat_mean, lat_se, lat_ci = _mean_ci(b.treated_latency, self.confidence)
        ben = b.control_latency - b.treated_latency
        ben_mean, ben_se, ben_ci = _mean_ci(ben, self.confidence)

        downstream = {}
        for col_idx, name in enumerate(DOWNSTREAM_COLS):
            ctrl = b.control_metrics[:, col_idx]
            trt = b.treated_metrics[:, col_idx]
            red = ctrl - trt
            red_mean, red_se, red_ci = _mean_ci(red, self.confidence)
            downstream[name] = {
                "control_mean": float(np.mean(ctrl)),
                "treated_mean": float(np.mean(trt)),
                "mean_reduction": red_mean,
                "se_reduction": red_se,
                "reduction_ci_95": [float(red_ci[0]), float(red_ci[1])],
            }

        return {
            "knob": self.knob,
            "dose": float(b.dose),
            "dose_percent": round(float(b.dose) * 100.0, 4),
            "source": "observed",
            "n": int(n),
            "cost": float(b.total_cost),
            "failures": k_fail,
            "control_failures": k_ctrl_fail,
            "control_failure_rate": ctrl_rate,
            "rescued_count": n_rescued,
            "harmed_count": n_harmed,
            "paired_risk_reduction": risk_red,
            "paired_risk_reduction_lcb_95": risk_red_lcb,
            "paired_risk_reduction_ci_95": [float(risk_red_ci[0]), float(risk_red_ci[1])],
            "failure_rate": rate,
            "failure_rate_ci_95": [ci_low, ci_high],
            "failure_rate_upper_95": ub,
            "mean_latency_ms": lat_mean,
            "latency_se_ms": lat_se,
            "latency_ci_95": [float(lat_ci[0]), float(lat_ci[1])],
            "mean_benefit_ms": ben_mean,
            "benefit_se_ms": ben_se,
            "benefit_ci_95": [float(ben_ci[0]), float(ben_ci[1])],
            "downstream_effects": downstream,
        }

    def _check_support_and_mismatch(self) -> None:
        rates = np.array([o["failure_rate"] for o in self._observed], dtype=float)
        ns = np.array([o["n"] for o in self._observed], dtype=float)
        bens = np.array([o["mean_benefit_ms"] for o in self._observed], dtype=float)
        ben_ses = np.array([max(o["benefit_se_ms"], 1e-6) for o in self._observed], dtype=float)

        # Monotone support check: compare max dose vs baseline (or min dose)
        if len(self._doses) < 2 or self._doses[-1] <= self._doses[0]:
            self.monotone_supported = False
        else:
            max_ben = bens[-1] - (bens[0] if self._doses[0] > 0 else 0.0)
            max_ben_se = ben_ses[-1] if self._doses[0] == 0 else np.sqrt(ben_ses[-1]**2 + ben_ses[0]**2)
            risk_drop = rates[0] - rates[-1]
            # Supported if positive benefit (> 1.5 SE) or clear risk drop without negative benefit
            self.monotone_supported = bool(
                (max_ben > 1.5 * max_ben_se and risk_drop >= -0.05) or (risk_drop > 0.10 and max_ben > 0.0)
            )

        # Non-monotonicity check on observed failure rates
        non_mono_pairs = []
        for i in range(len(rates)):
            for j in range(i + 1, len(rates)):
                se_diff = np.sqrt(
                    max(rates[i] * (1 - rates[i]), 0.02) / ns[i]
                    + max(rates[j] * (1 - rates[j]), 0.02) / ns[j]
                )
                if rates[j] - rates[i] > 2.0 * se_diff:
                    non_mono_pairs.append((float(self._doses[i]), float(self._doses[j]), float(rates[j] - rates[i])))
        self.non_monotone_risk_detected = len(non_mono_pairs) > 0

        # Proportional linear lack-of-fit check on benefit vs dose (d > 0)
        pos_mask = self._doses > 0
        self.nonlinear_detected = False
        lof_chi2 = 0.0
        lof_p = 1.0
        max_z = 0.0
        beta_hat = 0.0
        if np.sum(pos_mask) >= 2:
            x = self._doses[pos_mask] / 0.20
            y = bens[pos_mask]
            w = 1.0 / np.maximum(ben_ses[pos_mask], 0.5) ** 2
            beta_hat = float(np.sum(w * x * y) / max(np.sum(w * x**2), 1e-12))
            resid = y - beta_hat * x
            z_res = resid / np.maximum(ben_ses[pos_mask], 0.5)
            lof_chi2 = float(np.sum(z_res**2))
            df = int(np.sum(pos_mask) - 1)
            lof_p = float(1.0 - chi2.cdf(lof_chi2, df)) if df >= 1 else 1.0
            max_z = float(np.max(np.abs(z_res)))
            if lof_p < 0.01 or max_z > 3.0:
                self.nonlinear_detected = True

        self.mismatch_warning = bool(self.non_monotone_risk_detected or self.nonlinear_detected)
        self.mismatch_details = {
            "linear_beta_at_020_ms": beta_hat,
            "linear_lack_of_fit_chi2": lof_chi2,
            "linear_lack_of_fit_p": lof_p,
            "max_linear_residual_z": max_z,
            "non_monotone_risk_pairs": non_mono_pairs,
        }

    def _fit_single(self, rates: np.ndarray, risk_reds: np.ndarray, lats: np.ndarray, bens: np.ndarray, down: dict[str, np.ndarray], weights: np.ndarray):
        if self.monotone_supported:
            r_curve = np.clip(pava_nonincreasing(rates, weights), 0.0, 1.0)
            rr_curve = np.clip(pava_nondecreasing(risk_reds, weights), -1.0, 1.0)
            l_curve = pava_nonincreasing(lats, weights)
            b_curve = pava_nondecreasing(bens, weights)
            d_curves = {name: pava_nondecreasing(vals, weights) for name, vals in down.items()}
        else:
            # No supported monotone benefit: use conservative constant pooled baseline / flat curve
            pooled_r = float(np.average(rates, weights=weights))
            pooled_l = float(np.average(lats, weights=weights))
            r_curve = np.full_like(rates, pooled_r)
            rr_curve = np.zeros_like(risk_reds)
            l_curve = np.full_like(lats, pooled_l)
            b_curve = np.zeros_like(bens)
            d_curves = {name: np.zeros_like(vals) for name, vals in down.items()}
        return r_curve, rr_curve, l_curve, b_curve, d_curves

    def _fit_curves_and_bootstrap(self) -> None:
        ns = np.array([len(b.treated_latency) for b in self._buckets], dtype=float)
        rates = np.array([float(np.mean(b.treated_latency > SLO_MS)) for b in self._buckets], dtype=float)
        risk_reds = np.array([
            float(np.mean((b.control_latency > SLO_MS).astype(float) - (b.treated_latency > SLO_MS).astype(float)))
            for b in self._buckets
        ], dtype=float)
        lats = np.array([float(np.mean(b.treated_latency)) for b in self._buckets], dtype=float)
        bens = np.array([float(np.mean(b.control_latency - b.treated_latency)) for b in self._buckets], dtype=float)
        down = {
            name: np.array(
                [float(np.mean(b.control_metrics[:, idx] - b.treated_metrics[:, idx])) for b in self._buckets],
                dtype=float,
            )
            for idx, name in enumerate(DOWNSTREAM_COLS)
        }

        self._risk_curve, self._risk_red_curve, self._latency_curve, self._benefit_curve, self._downstream_curves = self._fit_single(
            rates, risk_reds, lats, bens, down, ns
        )

        m = len(self._buckets)
        B = self.n_bootstrap
        self._boot_risk = np.empty((B, m), dtype=float)
        self._boot_risk_red = np.empty((B, m), dtype=float)
        self._boot_latency = np.empty((B, m), dtype=float)
        self._boot_benefit = np.empty((B, m), dtype=float)
        self._boot_downstream = {name: np.empty((B, m), dtype=float) for name in DOWNSTREAM_COLS}

        for b_idx in range(B):
            b_rates = np.empty(m, dtype=float)
            b_risk_reds = np.empty(m, dtype=float)
            b_lats = np.empty(m, dtype=float)
            b_bens = np.empty(m, dtype=float)
            b_down = {name: np.empty(m, dtype=float) for name in DOWNSTREAM_COLS}
            for j, bucket in enumerate(self._buckets):
                n_j = len(bucket.treated_latency)
                idx_s = self.rng.integers(0, n_j, size=n_j)
                trt = bucket.treated_latency[idx_s]
                ctrl = bucket.control_latency[idx_s]
                b_rates[j] = float(np.mean(trt > SLO_MS))
                b_risk_reds[j] = float(np.mean((ctrl > SLO_MS).astype(float) - (trt > SLO_MS).astype(float)))
                b_lats[j] = float(np.mean(trt))
                b_bens[j] = float(np.mean(ctrl - trt))
                for col_idx, name in enumerate(DOWNSTREAM_COLS):
                    b_down[name][j] = float(np.mean(bucket.control_metrics[idx_s, col_idx] - bucket.treated_metrics[idx_s, col_idx]))

            rc, rrc, lc, bc, dc = self._fit_single(b_rates, b_risk_reds, b_lats, b_bens, b_down, ns)
            self._boot_risk[b_idx] = rc
            self._boot_risk_red[b_idx] = rrc
            self._boot_latency[b_idx] = lc
            self._boot_benefit[b_idx] = bc
            for name in DOWNSTREAM_COLS:
                self._boot_downstream[name][b_idx] = dc[name]

    def predict(self, dose: float) -> dict:
        """Predict failure probability, latency, benefit, and downstream effects at `dose`."""
        d = float(dose)
        if not 0.0 <= d <= MAX_DOSE + 1e-12:
            raise ValueError(f"Dose {d} outside permitted [0, {MAX_DOSE}]")
        d = min(d, MAX_DOSE)

        min_obs = float(self._doses[0])
        max_obs = float(self._doses[-1])
        extrapolated = bool(d < min_obs - 1e-9 or d > max_obs + 1e-9)
        d_clamped = float(np.clip(d, min_obs, max_obs))
        is_obs = any(abs(d - od) <= 1e-9 for od in self._doses)

        # Piecewise-linear interpolation on fitted curve & bootstrap curves
        risk_pt = float(np.interp(d_clamped, self._doses, self._risk_curve))
        rr_pt = float(np.interp(d_clamped, self._doses, self._risk_red_curve))
        lat_pt = float(np.interp(d_clamped, self._doses, self._latency_curve))
        ben_pt = float(np.interp(d_clamped, self._doses, self._benefit_curve))

        # Vectorized linear interpolation across bootstrap samples
        idx = int(np.searchsorted(self._doses, d_clamped, side="right")) - 1
        idx = max(0, min(idx, len(self._doses) - 2)) if len(self._doses) >= 2 else 0
        if len(self._doses) >= 2:
            d0, d1 = float(self._doses[idx]), float(self._doses[idx + 1])
            w = (d_clamped - d0) / (d1 - d0) if d1 > d0 else 0.0
            r_samples = (1.0 - w) * self._boot_risk[:, idx] + w * self._boot_risk[:, idx + 1]
            rr_samples = (1.0 - w) * self._boot_risk_red[:, idx] + w * self._boot_risk_red[:, idx + 1]
            l_samples = (1.0 - w) * self._boot_latency[:, idx] + w * self._boot_latency[:, idx + 1]
            b_samples = (1.0 - w) * self._boot_benefit[:, idx] + w * self._boot_benefit[:, idx + 1]
        else:
            r_samples = self._boot_risk[:, 0]
            rr_samples = self._boot_risk_red[:, 0]
            l_samples = self._boot_latency[:, 0]
            b_samples = self._boot_benefit[:, 0]

        alpha = 1.0 - self.confidence
        r_ci = [float(np.quantile(r_samples, alpha / 2.0)), float(np.quantile(r_samples, 1.0 - alpha / 2.0))]
        boot_upper = float(np.quantile(r_samples, self.confidence))
        obs_wilsons = np.array([o["failure_rate_upper_95"] for o in self._observed], dtype=float)
        if self.monotone_supported:
            obs_wilsons = np.clip(pava_nonincreasing(obs_wilsons, np.ones_like(obs_wilsons)), 0.0, 1.0)
        else:
            obs_wilsons = np.full_like(obs_wilsons, float(np.max(obs_wilsons)))
        wilson_interp_upper = float(np.interp(d_clamped, self._doses, obs_wilsons))
        r_upper = max(boot_upper, wilson_interp_upper)
        if extrapolated and d > max_obs:
            # Never extrapolate risk downward beyond highest tested dose
            r_upper = max(r_upper, float(self._observed[-1]["failure_rate_upper_95"]))

        rr_ci = [float(np.quantile(rr_samples, alpha / 2.0)), float(np.quantile(rr_samples, 1.0 - alpha / 2.0))]
        boot_rr_lower = float(np.quantile(rr_samples, alpha))
        obs_rr_lcbs = np.array([o["paired_risk_reduction_lcb_95"] for o in self._observed], dtype=float)
        if self.monotone_supported:
            obs_rr_lcbs = pava_nondecreasing(obs_rr_lcbs, np.ones_like(obs_rr_lcbs))
        else:
            obs_rr_lcbs = np.full_like(obs_rr_lcbs, float(np.min(obs_rr_lcbs)))
        rr_lcb_interp = float(np.interp(d_clamped, self._doses, obs_rr_lcbs))
        rr_lower = min(boot_rr_lower, rr_lcb_interp)
        if d <= 0.0:
            rr_pt = 0.0
            rr_lower = min(0.0, rr_lower)

        l_ci = [float(np.quantile(l_samples, alpha / 2.0)), float(np.quantile(l_samples, 1.0 - alpha / 2.0))]
        b_ci = [float(np.quantile(b_samples, alpha / 2.0)), float(np.quantile(b_samples, 1.0 - alpha / 2.0))]

        downstream_pred = {}
        for name in DOWNSTREAM_COLS:
            val_pt = float(np.interp(d_clamped, self._doses, self._downstream_curves[name]))
            boot_d = self._boot_downstream[name]
            if len(self._doses) >= 2:
                d_samples = (1.0 - w) * boot_d[:, idx] + w * boot_d[:, idx + 1]
            else:
                d_samples = boot_d[:, 0]
            downstream_pred[name] = {
                "predicted_reduction": val_pt,
                "reduction_ci_95": [
                    float(np.quantile(d_samples, alpha / 2.0)),
                    float(np.quantile(d_samples, 1.0 - alpha / 2.0)),
                ],
            }

        return {
            "knob": self.knob,
            "dose": d,
            "dose_percent": round(d * 100.0, 4),
            "source": "predicted",
            "is_observed_dose": is_obs,
            "extrapolated_beyond_tested_range": extrapolated,
            "failure_rate": risk_pt,
            "failure_rate_ci_95": r_ci,
            "failure_rate_upper_95": r_upper,
            "paired_risk_reduction": rr_pt,
            "paired_risk_reduction_ci_95": rr_ci,
            "paired_risk_reduction_lower_95": rr_lower,
            "mean_latency_ms": lat_pt,
            "latency_ci_95": l_ci,
            "mean_benefit_ms": ben_pt,
            "benefit_ci_95": b_ci,
            "downstream_effects": downstream_pred,
        }

    def predict_grid(self, doses: Sequence[float]) -> list[dict]:
        return [self.predict(float(d)) for d in doses]

    def evaluate_against_trial(self, trial: Trial) -> dict:
        """Compare predicted outcome at trial.level against a fresh independent Trial."""
        if trial.knob != self.knob:
            raise ValueError(f"Trial knob {trial.knob} != model knob {self.knob}")
        pred = self.predict(trial.level)
        n = len(trial.treated_latency)
        k_fail = int(np.sum(trial.treated_failures))
        obs_rate = float(k_fail / n)
        obs_lat = float(np.mean(trial.treated_latency))
        obs_lat_se = float(np.std(trial.treated_latency, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        obs_ben = float(np.mean(trial.benefit))
        obs_ben_se = float(np.std(trial.benefit, ddof=1) / np.sqrt(n)) if n > 1 else 0.0

        # Check compatibility using binomial test around predicted rate & latency CI
        p_clip = float(np.clip(pred["failure_rate"], 1e-4, 1.0 - 1e-4))
        binom_p = float(binomtest(k_fail, n, p_clip).pvalue)
        within_risk_ci = pred["failure_rate_ci_95"][0] - 1.0 / max(n, 1) <= obs_rate <= pred["failure_rate_ci_95"][1] + 1.0 / max(n, 1)
        pred_lat_sd = max((pred["latency_ci_95"][1] - pred["latency_ci_95"][0]) / 3.92, 1.0)
        lat_z = (obs_lat - pred["mean_latency_ms"]) / np.sqrt(pred_lat_sd**2 + obs_lat_se**2)
        within_latency_ci = abs(lat_z) <= 2.5
        mismatch = bool((binom_p < 0.01 and not within_risk_ci) or abs(lat_z) > 3.0)

        return {
            "knob": self.knob,
            "dose": float(trial.level),
            "n": n,
            "predicted_failure_rate": pred["failure_rate"],
            "predicted_failure_rate_ci_95": pred["failure_rate_ci_95"],
            "observed_failure_rate": obs_rate,
            "observed_wilson_ci_95": list(wilson_interval(k_fail, n, self.confidence)),
            "observed_wilson_upper_95": wilson_upper_bound(k_fail, n, self.confidence),
            "observed_exact_binomial_upper_95": exact_binomial_upper_bound(k_fail, n, self.confidence),
            "risk_abs_error": abs(obs_rate - pred["failure_rate"]),
            "predicted_mean_latency_ms": pred["mean_latency_ms"],
            "observed_mean_latency_ms": obs_lat,
            "latency_abs_error_ms": abs(obs_lat - pred["mean_latency_ms"]),
            "latency_residual_z": float(lat_z),
            "observed_mean_benefit_ms": obs_ben,
            "observed_benefit_se_ms": obs_ben_se,
            "binomial_p_value": binom_p,
            "within_risk_ci": bool(within_risk_ci),
            "within_latency_ci": bool(within_latency_ci),
            "mismatch_detected": mismatch,
        }
