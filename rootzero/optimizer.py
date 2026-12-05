"""Constrained minimum intervention optimizer with fresh independent validation.

Finds the smallest validated control magnitude within permitted bounds,
search resolution, and remaining cost budget that meets a predeclared SLO
risk threshold using conservative uncertainty bounds. Never claims an exact
global optimum unless exhaustively established, and abstains cleanly when no
action is sufficiently justified.

Imports only public contracts and numerical/dose-response modules.
"""
from typing import Sequence
import numpy as np
from .contracts import KNOBS, COSTS, MAX_DOSE, Environment, Trial
from .dose_response import (
    DEFAULT_PROBE_DOSES,
    DoseResponseModel,
    wilson_interval,
    wilson_upper_bound,
)


class MinimumInterventionOptimizer:
    def __init__(
        self,
        *,
        target_risk: float = 0.15,
        resolution: float = 0.01,
        dose_bounds: tuple[float, float] = (0.0, MAX_DOSE),
        probe_doses: tuple[float, ...] = DEFAULT_PROBE_DOSES,
        extension_doses: tuple[float, ...] = (0.25, 0.30),
        confidence: float = 0.95,
        min_inclusion_for_candidate: float = 0.70,
        require_supported_discovery: bool = False,
        n_bootstrap: int = 400,
        seed: int = 0,
    ):
        if not 0.0 < target_risk < 1.0:
            raise ValueError("target_risk must lie in (0, 1)")
        if resolution <= 0.0 or resolution > MAX_DOSE:
            raise ValueError("resolution must lie in (0, MAX_DOSE]")
        lo, hi = dose_bounds
        if not (0.0 <= lo < hi <= MAX_DOSE + 1e-12):
            raise ValueError(f"Invalid dose_bounds {dose_bounds} for MAX_DOSE={MAX_DOSE}")

        self.target_risk = float(target_risk)
        self.resolution = float(resolution)
        self.dose_bounds = (float(lo), float(min(hi, MAX_DOSE)))
        self.probe_doses = tuple(float(d) for d in probe_doses if lo - 1e-12 <= d <= hi + 1e-12)
        self.extension_doses = tuple(float(d) for d in extension_doses if lo - 1e-12 <= d <= hi + 1e-12)
        self.confidence = float(confidence)
        self.min_inclusion_for_candidate = float(min_inclusion_for_candidate)
        self.require_supported_discovery = bool(require_supported_discovery)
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
            return [], reasons

        # Order by public trial cost ascending (prefer lower-cost interventions first)
        cost_map = dict(zip(KNOBS, COSTS))
        candidates.sort(key=lambda k: (cost_map[k], -float(inclusion.get(k, 0.0))))
        return candidates, reasons

    def _validate_dose_fresh(
        self,
        env: Environment,
        knob: str,
        dose: float,
        dr: DoseResponseModel,
        role: str,
        budget_state: dict,
        validation_records: list[dict],
        timeline: list[dict],
        step_counter: list[int],
    ) -> tuple[bool, dict | None]:
        cost_k = COSTS[KNOBS.index(knob)]
        if budget_state["remaining"] + 1e-10 < cost_k:
            return False, None

        batches: list[Trial] = []
        total_cost = 0.0

        def _run_one(sub_role: str) -> Trial:
            nonlocal total_cost
            tr = env.do(knob, float(dose))
            budget_state["remaining"] -= tr.cost
            budget_state["validation_cost"] += tr.cost
            total_cost += tr.cost
            batches.append(tr)
            step_counter[0] += 1
            timeline.append({
                "step_index": step_counter[0],
                "stage": "validation",
                "role": sub_role,
                "knob": knob,
                "dose": float(dose),
                "cost": float(tr.cost),
                "n": int(len(tr.treated_latency)),
                "observed_failure_rate": float(np.mean(tr.treated_failures)),
                "observed_mean_latency_ms": float(np.mean(tr.treated_latency)),
                "mean_benefit_ms": float(np.mean(tr.benefit)),
            })
            return tr

        first_tr = _run_one(role)
        all_treated = np.concatenate([b.treated_latency for b in batches])
        all_ctrl = np.concatenate([b.control_latency for b in batches])
        k_fail = int(np.sum(all_treated > 150.0))
        n_tot = int(len(all_treated))
        ub = wilson_upper_bound(k_fail, n_tot, self.confidence)
        rate = float(k_fail / n_tot)

        # If empirical rate meets target but single-batch n=24 Wilson UB is marginally above
        # target (e.g. 0/24 -> 0.1014 vs 0.10), confirm on a second fresh batch if budget permits.
        if ub > self.target_risk and rate <= self.target_risk and budget_state["remaining"] + 1e-10 >= cost_k:
            _run_one(f"{role}_confirmation")
            all_treated = np.concatenate([b.treated_latency for b in batches])
            all_ctrl = np.concatenate([b.control_latency for b in batches])
            k_fail = int(np.sum(all_treated > 150.0))
            n_tot = int(len(all_treated))
            ub = wilson_upper_bound(k_fail, n_tot, self.confidence)
            rate = float(k_fail / n_tot)

        eval_pred = dr.evaluate_against_trial(first_tr)
        ci_low, ci_high = wilson_interval(k_fail, n_tot, self.confidence)
        passed = bool(ub <= self.target_risk)
        record = {
            "knob": knob,
            "dose": float(dose),
            "dose_percent": round(float(dose) * 100.0, 4),
            "role": role,
            "source": "validated",
            "n": n_tot,
            "batches": len(batches),
            "cost": float(total_cost),
            "failures": k_fail,
            "observed_failure_rate": rate,
            "wilson_ci_95": [ci_low, ci_high],
            "wilson_upper_95": ub,
            "observed_mean_latency_ms": float(np.mean(all_treated)),
            "observed_benefit_ms": float(np.mean(all_ctrl - all_treated)),
            "predicted_failure_rate": eval_pred["predicted_failure_rate"],
            "predicted_ci_95": eval_pred["predicted_failure_rate_ci_95"],
            "matches_prediction": not eval_pred["mismatch_detected"],
            "mismatch_detected": eval_pred["mismatch_detected"],
            "passed_risk_target": passed,
        }
        validation_records.append(record)
        return passed, record

    def _build_grid(self, max_tested: float) -> list[float]:
        lo, hi = self.dose_bounds
        upper = min(hi, max_tested)
        if upper < max(lo, self.resolution) - 1e-12:
            return []
        steps = int(np.floor((upper + 1e-9) / self.resolution))
        grid = []
        for i in range(1, steps + 1):
            d = round(i * self.resolution, 6)
            if lo - 1e-9 <= d <= upper + 1e-9:
                grid.append(d)
        return grid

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
            "validation_cost": 0.0,
        }
        step_counter = [int(start_step_index)]
        timeline: list[dict] = []
        validation_records: list[dict] = []
        dose_response_reports: dict[str, dict] = {}
        abstention_reasons: list[str] = []

        candidates, init_reasons = self._select_candidate_knobs(discovery_result)
        abstention_reasons.extend(init_reasons)

        recommended = None
        eval_history: list[str] = []

        for knob_idx, knob in enumerate(candidates):
            cost_k = COSTS[KNOBS.index(knob)]
            # Need at least minimal probes + 1 fresh validation trial
            if budget_state["remaining"] + 1e-10 < 2.0 * cost_k:
                abstention_reasons.append(f"insufficient_budget_for_{knob}")
                continue

            eval_history.append(knob)
            # Reuse exact matching discovery trials for probes if available, never for validation
            existing_by_dose: dict[float, list[Trial]] = {}
            for tr in discovery_trials:
                if tr.knob == knob:
                    existing_by_dose.setdefault(round(float(tr.level), 6), []).append(tr)

            probe_trials: list[Trial] = []
            reused_doses: list[float] = []
            # Reserve at least 2 * cost_k for fresh validation (candidate + nearby smaller/confirm)
            val_reserve = 2.0 * cost_k

            for d in self.probe_doses:
                key = round(float(d), 6)
                if key in existing_by_dose:
                    probe_trials.extend(existing_by_dose[key])
                    reused_doses.append(float(d))
                    continue
                if budget_state["remaining"] - val_reserve + 1e-10 >= cost_k:
                    tr = env.do(knob, float(d))
                    budget_state["remaining"] -= tr.cost
                    budget_state["dose_response_cost"] += tr.cost
                    probe_trials.append(tr)
                    step_counter[0] += 1
                    timeline.append({
                        "step_index": step_counter[0],
                        "stage": "dose_response",
                        "role": "probe",
                        "knob": knob,
                        "dose": float(d),
                        "cost": float(tr.cost),
                        "n": int(len(tr.treated_latency)),
                        "observed_failure_rate": float(np.mean(tr.treated_failures)),
                        "observed_mean_latency_ms": float(np.mean(tr.treated_latency)),
                        "mean_benefit_ms": float(np.mean(tr.benefit)),
                    })

            if not probe_trials:
                abstention_reasons.append(f"insufficient_budget_for_probes_{knob}")
                continue

            dr = DoseResponseModel(
                confidence=self.confidence,
                n_bootstrap=self.n_bootstrap,
                seed=self.seed + knob_idx,
            ).fit(probe_trials, knob=knob)

            # If max tested probe hasn't met target risk, extend to higher permitted doses if affordable
            max_obs_risk = dr.observed_outcomes[-1]["failure_rate"]
            if max_obs_risk > self.target_risk:
                for ext_d in self.extension_doses:
                    if ext_d <= dr.observed_doses[-1] + 1e-9:
                        continue
                    if budget_state["remaining"] - val_reserve + 1e-10 < cost_k:
                        break
                    tr = env.do(knob, float(ext_d))
                    budget_state["remaining"] -= tr.cost
                    budget_state["dose_response_cost"] += tr.cost
                    probe_trials.append(tr)
                    step_counter[0] += 1
                    timeline.append({
                        "step_index": step_counter[0],
                        "stage": "dose_response",
                        "role": "extension_probe",
                        "knob": knob,
                        "dose": float(ext_d),
                        "cost": float(tr.cost),
                        "n": int(len(tr.treated_latency)),
                        "observed_failure_rate": float(np.mean(tr.treated_failures)),
                        "observed_mean_latency_ms": float(np.mean(tr.treated_latency)),
                        "mean_benefit_ms": float(np.mean(tr.benefit)),
                    })
                    dr = DoseResponseModel(
                        confidence=self.confidence,
                        n_bootstrap=self.n_bootstrap,
                        seed=self.seed + knob_idx,
                    ).fit(probe_trials, knob=knob)
                    if dr.observed_outcomes[-1]["failure_rate"] <= self.target_risk:
                        break

            # Build full prediction grid + explicit 0.07 prediction
            max_tested = max(dr.observed_doses)
            grid = self._build_grid(max_tested)
            eval_grid = sorted(set(grid + ([0.07] if self.dose_bounds[0] <= 0.07 <= self.dose_bounds[1] else [])))
            pred_grid = dr.predict_grid(eval_grid)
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

            # Baseline (0.0) check: does baseline already satisfy target risk?
            if dr.observed_doses[0] == 0.0 and dr.observed_outcomes[0]["failure_rate_upper_95"] <= self.target_risk:
                passed_zero, val_rec = self._validate_dose_fresh(
                    env, knob, 0.0, dr, "baseline_check", budget_state, validation_records, timeline, step_counter
                )
                if passed_zero and val_rec is not None:
                    recommended = {
                        "knob": knob,
                        "dose": 0.0,
                        "dose_percent": 0.0,
                        "optimality_claim": "baseline_already_meets_target",
                        "optimality_note": "Observed baseline already satisfies conservative risk target; no intervention required.",
                        "validated_failure_rate": val_rec["observed_failure_rate"],
                        "validated_wilson_upper_95": val_rec["wilson_upper_95"],
                        "validated_mean_latency_ms": val_rec["observed_mean_latency_ms"],
                        "baseline_failure_rate": dr.observed_outcomes[0]["failure_rate"],
                        "risk_reduction_pp": 0.0,
                        "cost_per_trial": float(cost_k),
                    }
                    break

            if not dr.monotone_supported:
                abstention_reasons.append(f"no_monotone_benefit_supported_{knob}")
                continue

            # Candidate selection: smallest grid dose meeting conservative upper bound
            grid_preds = [p for p in pred_grid if p["dose"] in grid]
            qualifying = [p for p in grid_preds if p["failure_rate_upper_95"] <= self.target_risk]
            if not qualifying:
                # Fallback when n=24 Wilson UB cannot clear tight target_risk (e.g. 0.10) in 1 batch:
                # look for doses where point estimate <= target_risk so 2-batch validation can verify.
                qualifying = [p for p in grid_preds if p["failure_rate"] <= self.target_risk]

            if not qualifying:
                abstention_reasons.append(f"target_risk_infeasible_within_bounds_{knob}")
                continue

            d_cand = float(qualifying[0]["dose"])
            failed_fresh_doses: set[float] = set()
            passed, val_rec = self._validate_dose_fresh(
                env, knob, d_cand, dr, "candidate", budget_state, validation_records, timeline, step_counter
            )
            if not passed:
                failed_fresh_doses.add(d_cand)

            # If initial candidate fails fresh validation, step up within tested range if possible
            if not passed:
                step_up_candidates = sorted({
                    round(0.5 * (d_cand + max_tested) / self.resolution) * self.resolution,
                    max_tested,
                })
                step_up_candidates = [
                    round(float(d), 6)
                    for d in step_up_candidates
                    if d_cand + 1e-9 < d <= min(max_tested, self.dose_bounds[1]) + 1e-9
                ]
                for d_up in step_up_candidates:
                    passed, val_rec = self._validate_dose_fresh(
                        env, knob, d_up, dr, "fallback_larger", budget_state, validation_records, timeline, step_counter
                    )
                    if passed:
                        d_cand = d_up
                        break
                    failed_fresh_doses.add(d_up)

            if not passed or val_rec is None:
                abstention_reasons.append(f"fresh_validation_failed_risk_target_{knob}")
                continue

            # Check nearby smaller candidate doses (strictly fresh replicas)
            d_best = d_cand
            best_rec = val_rec
            checked_smaller = 0
            tested_fresh = {d_cand} | failed_fresh_doses
            while checked_smaller < 2:
                d_small = round(d_best - self.resolution, 6)
                if d_small < max(self.resolution, self.dose_bounds[0]) - 1e-9 or d_small in tested_fresh:
                    break
                if budget_state["remaining"] + 1e-10 < cost_k:
                    break
                tested_fresh.add(d_small)
                checked_smaller += 1
                s_passed, s_rec = self._validate_dose_fresh(
                    env, knob, d_small, dr, "smaller_nearby", budget_state, validation_records, timeline, step_counter
                )
                if s_passed and s_rec is not None:
                    d_best = d_small
                    best_rec = s_rec
                else:
                    # Adjacent smaller dose failed validation: supports d_best among evaluated doses
                    break

            baseline_rate = dr.observed_outcomes[0]["failure_rate"] if dr.observed_doses[0] == 0.0 else None
            risk_red_pp = (
                round((baseline_rate - best_rec["observed_failure_rate"]) * 100.0, 4)
                if baseline_rate is not None
                else None
            )
            recommended = {
                "knob": knob,
                "dose": float(d_best),
                "dose_percent": round(float(d_best) * 100.0, 4),
                "optimality_claim": "smallest_validated_among_evaluated",
                "optimality_note": (
                    "Smallest validated dose among evaluated candidates; not an exhaustive proof of global optimality."
                ),
                "validated_failure_rate": best_rec["observed_failure_rate"],
                "validated_wilson_upper_95": best_rec["wilson_upper_95"],
                "validated_mean_latency_ms": best_rec["observed_mean_latency_ms"],
                "baseline_failure_rate": baseline_rate,
                "risk_reduction_pp": risk_red_pp,
                "cost_per_trial": float(cost_k),
            }
            abstention_reasons = []
            break

        abstained = recommended is None
        if abstained and not abstention_reasons:
            abstention_reasons.append("no_validated_intervention_found")

        return {
            "target_risk": self.target_risk,
            "resolution": self.resolution,
            "dose_bounds": list(self.dose_bounds),
            "candidate_knobs_evaluated": eval_history,
            "dose_response": dose_response_reports,
            "independent_validation": validation_records,
            "recommended_intervention": recommended,
            "abstained": abstained,
            "abstention_reasons": abstention_reasons,
            "dose_response_cost": float(budget_state["dose_response_cost"]),
            "validation_cost": float(budget_state["validation_cost"]),
            "budget_remaining": float(max(0.0, budget_state["remaining"])),
            "timeline": timeline,
        }
