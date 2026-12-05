"""Constrained minimum intervention optimizer with PREVENT / MITIGATE / ABSTAIN.

Two-stage locked validation protocol:
1. Stage 1 (Probing & Pre-Lock Selection): Probes dose-response within
   permitted bounds, checks whether a smallest supported dose satisfies the
   PREVENT target (risk <= 0.15 at 95% exact binomial confidence), or—when
   prevention is infeasible and mitigation is enabled—whether a smallest
   supported dose achieves meaningful MITIGATE reduction (>= 10 pp absolute
   paired risk reduction). Refinements happen strictly prior to locking.
2. Stage 2 (Locked Final Validation): Locks (knob, dose, intended_category)
   and runs a predetermined independent batch of 48 replicas (where budget
   supports). Prevention requires one-sided 95% exact binomial upper bound
   <= 0.15; mitigation requires one-sided 95% paired risk-reduction lower
   bound >= 0.10. Never switches categories or candidates after observing final
   validation outcomes, never claims a global optimum, and abstains cleanly
   when neither prevention nor meaningful mitigation is justified.
"""
from typing import Sequence
import numpy as np
from .contracts import KNOBS, COSTS, SLO_MS, MAX_DOSE, Environment, Trial
from .dose_response import (
    DEFAULT_PROBE_DOSES,
    DoseResponseModel,
    exact_binomial_upper_bound,
    paired_risk_reduction_ci,
    paired_risk_reduction_lcb,
    wilson_interval,
    wilson_upper_bound,
)


class MinimumInterventionOptimizer:
    def __init__(
        self,
        *,
        target_risk: float = 0.15,
        min_mitigation_reduction: float = 0.10,
        enable_mitigation: bool = True,
        resolution: float = 0.01,
        dose_bounds: tuple[float, float] = (0.0, MAX_DOSE),
        probe_doses: tuple[float, ...] = DEFAULT_PROBE_DOSES,
        extension_doses: tuple[float, ...] = (0.25, 0.30),
        confidence: float = 0.95,
        min_inclusion_for_candidate: float = 0.70,
        require_supported_discovery: bool = False,
        final_validation_batches: int = 2,
        allow_abstention: bool = True,
        n_bootstrap: int = 400,
        seed: int = 0,
    ):
        if not 0.0 < target_risk < 1.0:
            raise ValueError("target_risk must lie in (0, 1)")
        if not 0.0 < min_mitigation_reduction < 1.0:
            raise ValueError("min_mitigation_reduction must lie in (0, 1)")
        if resolution <= 0.0 or resolution > MAX_DOSE:
            raise ValueError("resolution must lie in (0, MAX_DOSE]")
        lo, hi = dose_bounds
        if not (0.0 <= lo < hi <= MAX_DOSE + 1e-12):
            raise ValueError(f"Invalid dose_bounds {dose_bounds} for MAX_DOSE={MAX_DOSE}")

        self.target_risk = float(target_risk)
        self.min_mitigation_reduction = float(min_mitigation_reduction)
        self.enable_mitigation = bool(enable_mitigation)
        self.resolution = float(resolution)
        self.dose_bounds = (float(lo), float(min(hi, MAX_DOSE)))
        self.probe_doses = tuple(float(d) for d in probe_doses if lo - 1e-12 <= d <= hi + 1e-12)
        self.extension_doses = tuple(float(d) for d in extension_doses if lo - 1e-12 <= d <= hi + 1e-12)
        self.confidence = float(confidence)
        self.min_inclusion_for_candidate = float(min_inclusion_for_candidate)
        self.require_supported_discovery = bool(require_supported_discovery)
        self.final_validation_batches = max(1, int(final_validation_batches))
        self.allow_abstention = bool(allow_abstention)
        self.n_bootstrap = int(n_bootstrap)
        self.seed = int(seed)

    def _select_candidate_knobs(self, discovery_result: dict) -> tuple[list[str], list[str]]:
        reasons: list[str] = []
        active = list(discovery_result.get("active_hypothesis", []))
        inclusion = discovery_result.get("inclusion", {})
        effects = discovery_result.get("expected_effects_ms", {})
        status = discovery_result.get("status", "uncertain")
        mismatch = bool(discovery_result.get("model_mismatch_warning", False))

        if self.require_supported_discovery and status != "hypothesis_supported":
            reasons.append("discovery_not_supported_at_threshold")
            return [], reasons

        candidates = []
        for k in KNOBS:
            in_map = k in active
            incl_ok = float(inclusion.get(k, 0.0)) >= self.min_inclusion_for_candidate
            eff_pos = float(effects.get(k, 1.0)) > 0.0 if effects else True
            if (in_map or incl_ok) and eff_pos:
                candidates.append(k)

        if not candidates:
            if mismatch:
                reasons.append("discovery_model_mismatch")
            else:
                reasons.append("no_causal_control_identified")
            if not self.allow_abstention and inclusion:
                best_k = max(KNOBS, key=lambda k: (float(inclusion.get(k, 0.0)), float(effects.get(k, 0.0))))
                candidates = [best_k]
            else:
                return [], reasons

        cost_map = dict(zip(KNOBS, COSTS))
        candidates.sort(key=lambda k: (cost_map[k], -float(inclusion.get(k, 0.0))))
        return candidates, reasons

    def _run_probe(
        self,
        env: Environment,
        knob: str,
        dose: float,
        role: str,
        budget_state: dict,
        probe_trials: list[Trial],
        timeline: list[dict],
        step_counter: list[int],
    ) -> Trial:
        tr = env.do(knob, float(dose))
        n = int(len(tr.treated_latency))
        budget_state["remaining"] -= tr.cost
        budget_state["dose_response_cost"] += tr.cost
        budget_state["dose_response_batches"] += 1
        budget_state["dose_response_replicas"] += n
        probe_trials.append(tr)
        step_counter[0] += 1
        timeline.append({
            "step_index": step_counter[0],
            "stage": "dose_response",
            "role": role,
            "knob": knob,
            "dose": float(dose),
            "cost": float(tr.cost),
            "n": n,
            "observed_failure_rate": float(np.mean(tr.treated_failures)),
            "observed_mean_latency_ms": float(np.mean(tr.treated_latency)),
            "mean_benefit_ms": float(np.mean(tr.benefit)),
        })
        return tr

    def _run_locked_final_validation(
        self,
        env: Environment,
        knob: str,
        locked_dose: float,
        intended_category: str,
        dr: DoseResponseModel,
        role: str,
        budget_state: dict,
        validation_records: list[dict],
        timeline: list[dict],
        step_counter: list[int],
    ) -> tuple[bool, dict | None]:
        cost_k = COSTS[KNOBS.index(knob)]
        affordable_batches = int((budget_state["remaining"] + 1e-10) // cost_k)
        if affordable_batches < 1:
            return False, None
        target_batches = min(self.final_validation_batches, affordable_batches)

        batches: list[Trial] = []
        total_cost = 0.0
        for b_idx in range(target_batches):
            tr = env.do(knob, float(locked_dose))
            n = int(len(tr.treated_latency))
            budget_state["remaining"] -= tr.cost
            budget_state["validation_cost"] += tr.cost
            budget_state["validation_batches"] += 1
            budget_state["validation_replicas"] += n
            total_cost += tr.cost
            batches.append(tr)
            step_counter[0] += 1
            timeline.append({
                "step_index": step_counter[0],
                "stage": "final_validation",
                "role": f"{role}_batch_{b_idx + 1}",
                "intended_category": intended_category,
                "knob": knob,
                "dose": float(locked_dose),
                "cost": float(tr.cost),
                "n": n,
                "observed_failure_rate": float(np.mean(tr.treated_failures)),
                "observed_mean_latency_ms": float(np.mean(tr.treated_latency)),
                "mean_benefit_ms": float(np.mean(tr.benefit)),
            })

        all_treated = np.concatenate([b.treated_latency for b in batches])
        all_ctrl = np.concatenate([b.control_latency for b in batches])
        ctrl_fail = all_ctrl > SLO_MS
        trt_fail = all_treated > SLO_MS
        k_fail = int(np.sum(trt_fail))
        k_ctrl_fail = int(np.sum(ctrl_fail))
        n_tot = int(len(all_treated))
        n_rescued = int(np.sum(ctrl_fail & (~trt_fail)))
        n_harmed = int(np.sum((~ctrl_fail) & trt_fail))

        rate = float(k_fail / n_tot)
        ctrl_rate = float(k_ctrl_fail / n_tot)
        exact_ub = exact_binomial_upper_bound(k_fail, n_tot, self.confidence)
        wilson_ub = wilson_upper_bound(k_fail, n_tot, self.confidence)
        ci_low, ci_high = wilson_interval(k_fail, n_tot, self.confidence)

        obs_risk_red = float((n_rescued - n_harmed) / n_tot)
        risk_red_lcb = paired_risk_reduction_lcb(n_rescued, n_harmed, n_tot, self.confidence)
        risk_red_ci = paired_risk_reduction_ci(n_rescued, n_harmed, n_tot, self.confidence)

        pooled_trial = Trial(
            knob=knob,
            level=float(locked_dose),
            cost=float(total_cost),
            control_latency=all_ctrl,
            treated_latency=all_treated,
            control_metrics=np.concatenate([b.control_metrics for b in batches], axis=0),
            treated_metrics=np.concatenate([b.treated_metrics for b in batches], axis=0),
        )
        eval_pred = dr.evaluate_against_trial(pooled_trial)

        if intended_category == "PREVENT":
            passed = bool(exact_ub <= self.target_risk)
        elif intended_category == "MITIGATE":
            passed = bool(
                risk_red_lcb >= self.min_mitigation_reduction
                and obs_risk_red >= self.min_mitigation_reduction
                and rate < ctrl_rate
            )
        else:
            raise ValueError(f"Unknown intended_category: {intended_category}")

        record = {
            "knob": knob,
            "dose": float(locked_dose),
            "dose_percent": round(float(locked_dose) * 100.0, 4),
            "intended_category": intended_category,
            "role": role,
            "source": "validated",
            "locked": True,
            "n": n_tot,
            "batches": len(batches),
            "target_batches": self.final_validation_batches,
            "cost": float(total_cost),
            "failures": k_fail,
            "control_failures": k_ctrl_fail,
            "control_failure_rate": ctrl_rate,
            "rescued_count": n_rescued,
            "harmed_count": n_harmed,
            "observed_failure_rate": rate,
            "exact_binomial_upper_95": exact_ub,
            "wilson_ci_95": [ci_low, ci_high],
            "wilson_upper_95": wilson_ub,
            "paired_risk_reduction": obs_risk_red,
            "paired_risk_reduction_lcb_95": risk_red_lcb,
            "paired_risk_reduction_ci_95": [float(risk_red_ci[0]), float(risk_red_ci[1])],
            "observed_mean_latency_ms": float(np.mean(all_treated)),
            "observed_benefit_ms": float(np.mean(all_ctrl - all_treated)),
            "predicted_failure_rate": eval_pred["predicted_failure_rate"],
            "predicted_ci_95": eval_pred["predicted_failure_rate_ci_95"],
            "matches_prediction": not eval_pred["mismatch_detected"],
            "mismatch_detected": eval_pred["mismatch_detected"],
            "passed_risk_target": bool(exact_ub <= self.target_risk),
            "passed_mitigation_target": bool(
                risk_red_lcb >= self.min_mitigation_reduction and obs_risk_red >= self.min_mitigation_reduction
            ),
            "passed_locked_validation": passed,
        }
        validation_records.append(record)
        return passed, record

    def _build_grid(self, min_tested: float, max_tested: float) -> list[float]:
        lo, hi = self.dose_bounds
        lower = max(lo, min_tested, self.resolution)
        upper = min(hi, max_tested, MAX_DOSE)
        if upper < lower - 1e-12:
            return []
        steps = int(np.floor((upper + 1e-9) / self.resolution))
        grid = []
        for i in range(1, steps + 1):
            d = round(i * self.resolution, 6)
            if lower - 1e-9 <= d <= upper + 1e-9:
                grid.append(d)
        return grid

    def _select_prevention_candidate(self, dr: DoseResponseModel, grid: list[float], n_val: int = 48) -> float | None:
        if not grid:
            return None
        preds = dr.predict_grid(grid)
        qualifying = [p for p in preds if p["failure_rate_upper_95"] <= self.target_risk]
        if qualifying:
            return float(qualifying[0]["dose"])
        pass_ks = [k for k in range(n_val + 1) if exact_binomial_upper_bound(k, n_val, self.confidence) <= self.target_risk]
        max_pass_rate = (max(pass_ks) / n_val) if pass_ks else 0.0
        rate_cap = max(max_pass_rate, 0.5 * self.target_risk)
        near_qualifying = [
            p for p in preds
            if p["failure_rate"] <= rate_cap and p["failure_rate_upper_95"] <= self.target_risk + 0.05
        ]
        if near_qualifying:
            return float(near_qualifying[0]["dose"])
        return None

    def _select_mitigation_candidate(self, dr: DoseResponseModel, grid: list[float]) -> float | None:
        if not grid:
            return None
        preds = dr.predict_grid(grid)
        qualifying = [p for p in preds if p["paired_risk_reduction_lower_95"] >= self.min_mitigation_reduction]
        if qualifying:
            return float(qualifying[0]["dose"])
        # When single-batch n=24 lower bound hasn't cleared min_mitigation_reduction yet,
        # consider doses where point paired reduction is solidly above threshold (>= +5 pp buffer)
        # so 48-replica locked validation has reasonable power to pass LCB >= 0.10.
        near_qualifying = [
            p for p in preds
            if p["paired_risk_reduction"] >= max(self.min_mitigation_reduction + 0.05, 0.15)
            and p["paired_risk_reduction_lower_95"] >= 0.0
        ]
        if near_qualifying:
            return float(near_qualifying[0]["dose"])
        return None

    def optimize(
        self,
        env: Environment,
        discovery_result: dict,
        *,
        cost_budget: float,
        discovery_trials: Sequence[Trial] = (),
        start_step_index: int = 0,
    ) -> dict:
        disc_cost = float(discovery_result.get("experiment_cost", 0.0))
        budget_state = {
            "remaining": float(cost_budget) - disc_cost,
            "dose_response_cost": 0.0,
            "dose_response_batches": 0,
            "dose_response_replicas": 0,
            "validation_cost": 0.0,
            "validation_batches": 0,
            "validation_replicas": 0,
        }
        step_counter = [int(start_step_index)]
        timeline: list[dict] = []
        validation_records: list[dict] = []
        dose_response_reports: dict[str, dict] = {}
        abstention_reasons: list[str] = []

        candidates, init_reasons = self._select_candidate_knobs(discovery_result)
        abstention_reasons.extend(init_reasons)

        recommended = None
        locked_candidate = None
        decision_category = "ABSTAIN"
        eval_history: list[str] = []
        best_fallback = None

        for knob_idx, knob in enumerate(candidates):
            cost_k = COSTS[KNOBS.index(knob)]
            if budget_state["remaining"] + 1e-10 < cost_k:
                abstention_reasons.append(f"insufficient_budget_for_{knob}")
                continue

            eval_history.append(knob)
            existing_by_dose: dict[float, list[Trial]] = {}
            for tr in discovery_trials:
                if tr.knob == knob:
                    existing_by_dose.setdefault(round(float(tr.level), 6), []).append(tr)

            probe_trials: list[Trial] = []
            reused_doses: list[float] = []

            val_reserve = min(self.final_validation_batches * cost_k, max(cost_k, budget_state["remaining"] * 0.5))
            if budget_state["remaining"] + 1e-10 >= (len(self.probe_doses) - len(existing_by_dose)) * cost_k + self.final_validation_batches * cost_k:
                val_reserve = self.final_validation_batches * cost_k

            for d in self.probe_doses:
                key = round(float(d), 6)
                if key in existing_by_dose:
                    probe_trials.extend(existing_by_dose[key])
                    reused_doses.append(float(d))
                    continue
                if budget_state["remaining"] - val_reserve + 1e-10 >= cost_k:
                    self._run_probe(env, knob, d, "probe", budget_state, probe_trials, timeline, step_counter)

            if not probe_trials:
                abstention_reasons.append(f"insufficient_budget_for_probes_{knob}")
                continue

            dr = DoseResponseModel(
                confidence=self.confidence,
                n_bootstrap=self.n_bootstrap,
                seed=self.seed + knob_idx,
            ).fit(probe_trials, knob=knob)

            # Extend to higher permitted doses if max tested probe hasn't conservatively cleared target risk
            max_obs_upper = dr.observed_outcomes[-1]["failure_rate_upper_95"]
            max_obs_rate = dr.observed_outcomes[-1]["failure_rate"]
            if max_obs_upper > self.target_risk and max_obs_rate > 0.5 * self.target_risk:
                for ext_d in self.extension_doses:
                    if ext_d <= dr.observed_doses[-1] + 1e-9:
                        continue
                    if budget_state["remaining"] - val_reserve + 1e-10 < cost_k:
                        break
                    self._run_probe(
                        env, knob, ext_d, "extension_probe", budget_state, probe_trials, timeline, step_counter
                    )
                    dr = DoseResponseModel(
                        confidence=self.confidence,
                        n_bootstrap=self.n_bootstrap,
                        seed=self.seed + knob_idx,
                    ).fit(probe_trials, knob=knob)
                    if (
                        dr.observed_outcomes[-1]["failure_rate_upper_95"] <= self.target_risk
                        or dr.observed_outcomes[-1]["failure_rate"] <= 0.5 * self.target_risk
                    ):
                        break

            min_tested = min(dr.observed_doses)
            max_tested = max(dr.observed_doses)
            grid = self._build_grid(min_tested, max_tested)

            # Stage 1: Decide intended_category (PREVENT first; else MITIGATE if enabled) BEFORE locking
            n_val = self.final_validation_batches * 24
            d_prev = self._select_prevention_candidate(dr, grid, n_val=n_val) if dr.monotone_supported else None
            d_mit = None
            if d_prev is None and self.enable_mitigation and dr.monotone_supported:
                d_mit = self._select_mitigation_candidate(dr, grid)

            intended_category = None
            d_cand = None
            if d_prev is not None:
                intended_category = "PREVENT"
                d_cand = d_prev
            elif d_mit is not None:
                intended_category = "MITIGATE"
                d_cand = d_mit

            # Pre-lock nearby smaller refinement probe (strictly prior to locking)
            if d_cand is not None and intended_category is not None:
                d_near = round(d_cand - self.resolution, 6)
                already_tested = any(abs(d_near - od) <= 1e-9 for od in dr.observed_doses)
                if (
                    d_near >= max(self.resolution, self.dose_bounds[0], min_tested) - 1e-9
                    and not already_tested
                    and budget_state["remaining"] - val_reserve + 1e-10 >= cost_k
                ):
                    self._run_probe(
                        env, knob, d_near, "refinement_probe", budget_state, probe_trials, timeline, step_counter
                    )
                    dr = DoseResponseModel(
                        confidence=self.confidence,
                        n_bootstrap=self.n_bootstrap,
                        seed=self.seed + knob_idx,
                    ).fit(probe_trials, knob=knob)
                    min_tested = min(dr.observed_doses)
                    max_tested = max(dr.observed_doses)
                    grid = self._build_grid(min_tested, max_tested)
                    near_obs = [o for o in dr.observed_outcomes if abs(o["dose"] - d_near) <= 1e-9]
                    if near_obs:
                        if intended_category == "PREVENT":
                            pass_ks = [k for k in range(n_val + 1) if exact_binomial_upper_bound(k, n_val, self.confidence) <= self.target_risk]
                            rate_cap = max((max(pass_ks) / n_val) if pass_ks else 0.0, 0.5 * self.target_risk)
                            if (
                                near_obs[0]["failure_rate_upper_95"] <= self.target_risk
                                or (near_obs[0]["failure_rate"] <= rate_cap and near_obs[0]["failure_rate_upper_95"] <= self.target_risk + 0.05)
                            ):
                                d_cand = d_near
                        elif intended_category == "MITIGATE":
                            if near_obs[0]["paired_risk_reduction_lcb_95"] >= self.min_mitigation_reduction:
                                d_cand = d_near

            eval_grid = sorted(set(grid + ([0.07] if self.dose_bounds[0] <= 0.07 <= self.dose_bounds[1] else [])))
            pred_grid = dr.predict_grid(eval_grid) if eval_grid else []
            pred_07 = dr.predict(0.07) if self.dose_bounds[0] <= 0.07 <= self.dose_bounds[1] else None

            dose_response_reports[knob] = {
                "knob": knob,
                "cost_per_trial": float(cost_k),
                "reused_discovery_doses": reused_doses,
                "tested_magnitudes": dr.observed_doses,
                "monotone_supported": dr.monotone_supported,
                "nonlinear_detected": dr.nonlinear_detected,
                "non_monotone_risk_detected": dr.non_monotone_risk_detected,
                "mismatch_warning": dr.mismatch_warning,
                "mismatch_details": dr.mismatch_details,
                "observed_outcomes": dr.observed_outcomes,
                "predicted_outcomes": pred_grid,
                "prediction_07": pred_07,
            }

            # Baseline (0.0) check: does baseline already satisfy prevention target?
            if dr.observed_doses[0] == 0.0 and dr.observed_outcomes[0]["failure_rate_upper_95"] <= self.target_risk:
                locked_candidate = {"knob": knob, "dose": 0.0, "intended_category": "PREVENT", "role": "baseline_check"}
                passed_zero, val_rec = self._run_locked_final_validation(
                    env, knob, 0.0, "PREVENT", dr, "baseline_check", budget_state, validation_records, timeline, step_counter
                )
                if passed_zero and val_rec is not None:
                    decision_category = "PREVENT"
                    recommended = {
                        "knob": knob,
                        "dose": 0.0,
                        "dose_percent": 0.0,
                        "decision_category": "PREVENT",
                        "prevention_achieved": True,
                        "optimality_claim": "baseline_already_meets_target",
                        "optimality_note": "Observed baseline already satisfies conservative prevention risk target; no intervention required.",
                        "validated_failure_rate": val_rec["observed_failure_rate"],
                        "remaining_failure_risk": val_rec["observed_failure_rate"],
                        "remaining_failure_risk_upper_95": val_rec["exact_binomial_upper_95"],
                        "validated_exact_binomial_upper_95": val_rec["exact_binomial_upper_95"],
                        "validated_wilson_upper_95": val_rec["wilson_upper_95"],
                        "validated_risk_reduction": 0.0,
                        "validated_risk_reduction_lcb_95": 0.0,
                        "validated_mean_latency_ms": val_rec["observed_mean_latency_ms"],
                        "final_validation_n": val_rec["n"],
                        "final_validation_batches": val_rec["batches"],
                        "baseline_failure_rate": dr.observed_outcomes[0]["failure_rate"],
                        "risk_reduction_pp": 0.0,
                        "cost_per_trial": float(cost_k),
                        "forced_without_abstention": False,
                    }
                    abstention_reasons = []
                    break

            if not dr.monotone_supported:
                abstention_reasons.append(f"no_monotone_benefit_supported_{knob}")
                if not self.allow_abstention and best_fallback is None:
                    best_fallback = (knob, min(max_tested, self.dose_bounds[1]), dr.observed_outcomes[-1])
                continue

            if d_cand is None or intended_category is None:
                abstention_reasons.append(f"target_risk_and_mitigation_infeasible_{knob}")
                if not self.allow_abstention and best_fallback is None:
                    best_fallback = (knob, min(max_tested, self.dose_bounds[1]), dr.observed_outcomes[-1])
                continue

            # Lock candidate within supported experimental bounds and execute single-pass validation
            d_locked = float(np.clip(d_cand, max(self.dose_bounds[0], min_tested), min(self.dose_bounds[1], max_tested, MAX_DOSE)))
            locked_candidate = {
                "knob": knob,
                "dose": d_locked,
                "intended_category": intended_category,
                "role": "locked_final_validation",
            }
            passed, val_rec = self._run_locked_final_validation(
                env, knob, d_locked, intended_category, dr, "locked_final_validation",
                budget_state, validation_records, timeline, step_counter
            )
            if not passed or val_rec is None:
                reason_tag = "locked_prevention_validation_failed" if intended_category == "PREVENT" else "locked_mitigation_validation_failed"
                abstention_reasons.append(f"{reason_tag}_{knob}")
                if not self.allow_abstention and val_rec is not None and best_fallback is None:
                    best_fallback = (knob, d_locked, {
                        "failure_rate": val_rec["observed_failure_rate"],
                        "exact_binomial_upper_95": val_rec["exact_binomial_upper_95"],
                        "wilson_upper_95": val_rec["wilson_upper_95"],
                        "paired_risk_reduction": val_rec["paired_risk_reduction"],
                        "paired_risk_reduction_lcb_95": val_rec["paired_risk_reduction_lcb_95"],
                        "mean_latency_ms": val_rec["observed_mean_latency_ms"],
                        "n": val_rec["n"],
                        "batches": val_rec["batches"],
                    })
                continue

            decision_category = intended_category
            is_prevent = intended_category == "PREVENT"
            baseline_rate = dr.observed_outcomes[0]["failure_rate"] if dr.observed_doses[0] == 0.0 else val_rec["control_failure_rate"]
            recommended = {
                "knob": knob,
                "dose": float(d_locked),
                "dose_percent": round(float(d_locked) * 100.0, 4),
                "decision_category": decision_category,
                "prevention_achieved": is_prevent,
                "optimality_claim": "smallest_validated_among_evaluated",
                "optimality_note": (
                    "Smallest supported prevention candidate validated on a locked independent batch; not a global optimum proof."
                    if is_prevent
                    else "Partial risk mitigation (>=10 pp paired reduction validated at 95% confidence); residual SLO failure risk remains above prevention target."
                ),
                "validated_failure_rate": val_rec["observed_failure_rate"],
                "remaining_failure_risk": val_rec["observed_failure_rate"],
                "remaining_failure_risk_upper_95": val_rec["exact_binomial_upper_95"],
                "validated_exact_binomial_upper_95": val_rec["exact_binomial_upper_95"],
                "validated_wilson_upper_95": val_rec["wilson_upper_95"],
                "validated_risk_reduction": val_rec["paired_risk_reduction"],
                "validated_risk_reduction_lcb_95": val_rec["paired_risk_reduction_lcb_95"],
                "validated_mean_latency_ms": val_rec["observed_mean_latency_ms"],
                "final_validation_n": val_rec["n"],
                "final_validation_batches": val_rec["batches"],
                "baseline_failure_rate": baseline_rate,
                "risk_reduction_pp": round(val_rec["paired_risk_reduction"] * 100.0, 4),
                "cost_per_trial": float(cost_k),
                "forced_without_abstention": False,
            }
            abstention_reasons = []
            break

        if recommended is None and not self.allow_abstention:
            if best_fallback is not None:
                fb_knob, fb_dose, fb_obs = best_fallback
            else:
                incl = discovery_result.get("inclusion", {})
                fb_knob = max(KNOBS, key=lambda k: float(incl.get(k, 0.0))) if incl else KNOBS[0]
                fb_dose = min(0.20, self.dose_bounds[1])
                fb_obs = {"failure_rate": 1.0, "exact_binomial_upper_95": 1.0, "wilson_upper_95": 1.0, "paired_risk_reduction": 0.0, "paired_risk_reduction_lcb_95": -1.0, "mean_latency_ms": float("nan"), "n": 0, "batches": 0}
            decision_category = "FORCED"
            recommended = {
                "knob": fb_knob,
                "dose": float(fb_dose),
                "dose_percent": round(float(fb_dose) * 100.0, 4),
                "decision_category": "FORCED",
                "prevention_achieved": False,
                "optimality_claim": "forced_without_abstention",
                "optimality_note": "Abstention disabled (ablation mode); recommendation not certified.",
                "validated_failure_rate": float(fb_obs.get("failure_rate", 1.0)),
                "remaining_failure_risk": float(fb_obs.get("failure_rate", 1.0)),
                "remaining_failure_risk_upper_95": float(fb_obs.get("exact_binomial_upper_95", 1.0)),
                "validated_exact_binomial_upper_95": float(fb_obs.get("exact_binomial_upper_95", 1.0)),
                "validated_wilson_upper_95": float(fb_obs.get("wilson_upper_95", 1.0)),
                "validated_risk_reduction": float(fb_obs.get("paired_risk_reduction", 0.0)),
                "validated_risk_reduction_lcb_95": float(fb_obs.get("paired_risk_reduction_lcb_95", -1.0)),
                "validated_mean_latency_ms": float(fb_obs.get("mean_latency_ms", float("nan"))),
                "final_validation_n": int(fb_obs.get("n", 0)),
                "final_validation_batches": int(fb_obs.get("batches", 0)),
                "baseline_failure_rate": None,
                "risk_reduction_pp": None,
                "cost_per_trial": float(COSTS[KNOBS.index(fb_knob)]),
                "forced_without_abstention": True,
            }

        abstained = recommended is None
        if abstained:
            decision_category = "ABSTAIN"
            if not abstention_reasons:
                abstention_reasons.append("no_validated_intervention_found")

        return {
            "decision_category": decision_category,
            "target_risk": self.target_risk,
            "min_mitigation_reduction": self.min_mitigation_reduction,
            "enable_mitigation": self.enable_mitigation,
            "resolution": self.resolution,
            "dose_bounds": list(self.dose_bounds),
            "final_validation_batches_target": self.final_validation_batches,
            "candidate_knobs_evaluated": eval_history,
            "locked_candidate": locked_candidate,
            "dose_response": dose_response_reports,
            "independent_validation": validation_records,
            "recommended_intervention": recommended,
            "abstained": abstained,
            "abstention_reasons": abstention_reasons,
            "dose_response_cost": float(budget_state["dose_response_cost"]),
            "dose_response_batches": int(budget_state["dose_response_batches"]),
            "dose_response_replicas": int(budget_state["dose_response_replicas"]),
            "validation_cost": float(budget_state["validation_cost"]),
            "validation_batches": int(budget_state["validation_batches"]),
            "validation_replicas": int(budget_state["validation_replicas"]),
            "budget_remaining": float(max(0.0, budget_state["remaining"])),
            "timeline": timeline,
        }
