"""Constrained minimum intervention optimizer with locked final validation.

Finds the smallest candidate control magnitude within supported experimental
bounds, search resolution, and remaining cost budget, refines candidate
selection prior to locking, and validates the locked candidate once using a
predetermined independent batch of 48 replicas (where budget supports) with
a one-sided 95% exact binomial upper confidence bound. Never re-selects
alternative candidates from final validation outcomes, never claims a global
optimum, and abstains cleanly when no action is sufficiently justified.

Imports only public contracts and numerical/dose-response modules.
"""
from typing import Sequence
import numpy as np
from .contracts import KNOBS, COSTS, SLO_MS, MAX_DOSE, Environment, Trial
from .dose_response import (
    DEFAULT_PROBE_DOSES,
    DoseResponseModel,
    exact_binomial_upper_bound,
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
        final_validation_batches: int = 2,
        allow_abstention: bool = True,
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
                # Forced fallback for no-abstention ablation only
                best_k = max(KNOBS, key=lambda k: (float(inclusion.get(k, 0.0)), float(effects.get(k, 0.0))))
                candidates = [best_k]
            else:
                return [], reasons

        # Order by public trial cost ascending (prefer lower-cost interventions first)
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
        k_fail = int(np.sum(all_treated > SLO_MS))
        n_tot = int(len(all_treated))
        rate = float(k_fail / n_tot)
        exact_ub = exact_binomial_upper_bound(k_fail, n_tot, self.confidence)
        wilson_ub = wilson_upper_bound(k_fail, n_tot, self.confidence)
        ci_low, ci_high = wilson_interval(k_fail, n_tot, self.confidence)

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
        passed = bool(exact_ub <= self.target_risk)
        record = {
            "knob": knob,
            "dose": float(locked_dose),
            "dose_percent": round(float(locked_dose) * 100.0, 4),
            "role": role,
            "source": "validated",
            "locked": True,
            "n": n_tot,
            "batches": len(batches),
            "target_batches": self.final_validation_batches,
            "cost": float(total_cost),
            "failures": k_fail,
            "observed_failure_rate": rate,
            "exact_binomial_upper_95": exact_ub,
            "wilson_ci_95": [ci_low, ci_high],
            "wilson_upper_95": wilson_ub,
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

    def _select_candidate_from_model(self, dr: DoseResponseModel, grid: list[float], n_val: int = 48) -> float | None:
        if not grid:
            return None
        preds = dr.predict_grid(grid)
        qualifying = [p for p in preds if p["failure_rate_upper_95"] <= self.target_risk]
        if qualifying:
            return float(qualifying[0]["dose"])
        # When conservative n=24 probe upper bound hasn't cleared target_risk, only consider
        # doses whose point estimate is near or below the n_val exact binomial passing rate.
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
        eval_history: list[str] = []
        best_fallback = None  # Used only when allow_abstention=False (ablation)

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

            # Reserve budget for locked final validation (48 replicas = 2 batches where supported)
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

            # Pre-lock refinement: check nearby smaller candidate dose before locking final validation
            min_tested = min(dr.observed_doses)
            max_tested = max(dr.observed_doses)
            grid = self._build_grid(min_tested, max_tested)
            d_cand = self._select_candidate_from_model(dr, grid) if dr.monotone_supported else None
            if d_cand is not None:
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
                    # Only step down from d_cand to d_near if d_near itself satisfies conservative probe criteria;
                    # never jump further down to an untested dose after refinement.
                    near_obs = [o for o in dr.observed_outcomes if abs(o["dose"] - d_near) <= 1e-9]
                    if near_obs:
                        n_val = self.final_validation_batches * 24
                        pass_ks = [k for k in range(n_val + 1) if exact_binomial_upper_bound(k, n_val, self.confidence) <= self.target_risk]
                        rate_cap = max((max(pass_ks) / n_val) if pass_ks else 0.0, 0.5 * self.target_risk)
                        if (
                            near_obs[0]["failure_rate_upper_95"] <= self.target_risk
                            or (near_obs[0]["failure_rate"] <= rate_cap and near_obs[0]["failure_rate_upper_95"] <= self.target_risk + 0.05)
                        ):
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

            # Baseline (0.0) check: does baseline already satisfy target risk?
            if dr.observed_doses[0] == 0.0 and dr.observed_outcomes[0]["failure_rate_upper_95"] <= self.target_risk:
                locked_candidate = {"knob": knob, "dose": 0.0, "role": "baseline_check"}
                passed_zero, val_rec = self._run_locked_final_validation(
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
                        "validated_exact_binomial_upper_95": val_rec["exact_binomial_upper_95"],
                        "validated_wilson_upper_95": val_rec["wilson_upper_95"],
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

            if d_cand is None:
                abstention_reasons.append(f"target_risk_infeasible_within_bounds_{knob}")
                if not self.allow_abstention and best_fallback is None:
                    best_fallback = (knob, min(max_tested, self.dose_bounds[1]), dr.observed_outcomes[-1])
                continue

            # Ensure locked candidate strictly lies within supported experimental bounds
            d_locked = float(np.clip(d_cand, max(self.dose_bounds[0], min_tested), min(self.dose_bounds[1], max_tested, MAX_DOSE)))
            locked_candidate = {"knob": knob, "dose": d_locked, "role": "locked_final_validation"}

            # Locked single-pass final validation (no alternative candidate re-selection afterward)
            passed, val_rec = self._run_locked_final_validation(
                env, knob, d_locked, dr, "locked_final_validation", budget_state, validation_records, timeline, step_counter
            )
            if not passed or val_rec is None:
                abstention_reasons.append(f"locked_final_validation_failed_risk_target_{knob}")
                if not self.allow_abstention and val_rec is not None and best_fallback is None:
                    best_fallback = (knob, d_locked, {
                        "failure_rate": val_rec["observed_failure_rate"],
                        "exact_binomial_upper_95": val_rec["exact_binomial_upper_95"],
                        "wilson_upper_95": val_rec["wilson_upper_95"],
                        "mean_latency_ms": val_rec["observed_mean_latency_ms"],
                        "n": val_rec["n"],
                        "batches": val_rec["batches"],
                    })
                continue

            baseline_rate = dr.observed_outcomes[0]["failure_rate"] if dr.observed_doses[0] == 0.0 else None
            risk_red_pp = (
                round((baseline_rate - val_rec["observed_failure_rate"]) * 100.0, 4)
                if baseline_rate is not None
                else None
            )
            recommended = {
                "knob": knob,
                "dose": float(d_locked),
                "dose_percent": round(float(d_locked) * 100.0, 4),
                "optimality_claim": "smallest_validated_among_evaluated",
                "optimality_note": (
                    "Smallest supported grid candidate validated on a locked independent batch; "
                    "not an exhaustive proof of global optimality."
                ),
                "validated_failure_rate": val_rec["observed_failure_rate"],
                "validated_exact_binomial_upper_95": val_rec["exact_binomial_upper_95"],
                "validated_wilson_upper_95": val_rec["wilson_upper_95"],
                "validated_mean_latency_ms": val_rec["observed_mean_latency_ms"],
                "final_validation_n": val_rec["n"],
                "final_validation_batches": val_rec["batches"],
                "baseline_failure_rate": baseline_rate,
                "risk_reduction_pp": risk_red_pp,
                "cost_per_trial": float(cost_k),
                "forced_without_abstention": False,
            }
            abstention_reasons = []
            break

        if recommended is None and not self.allow_abstention:
            if best_fallback is not None:
                fb_knob, fb_dose, fb_obs = best_fallback
            else:
                # Pick highest-inclusion knob at 0.20 (bounded) if no probes ran
                incl = discovery_result.get("inclusion", {})
                fb_knob = max(KNOBS, key=lambda k: float(incl.get(k, 0.0))) if incl else KNOBS[0]
                fb_dose = min(0.20, self.dose_bounds[1])
                fb_obs = {"failure_rate": 1.0, "wilson_upper_95": 1.0, "mean_latency_ms": float("nan"), "n": 0, "batches": 0}
            recommended = {
                "knob": fb_knob,
                "dose": float(fb_dose),
                "dose_percent": round(float(fb_dose) * 100.0, 4),
                "optimality_claim": "forced_without_abstention",
                "optimality_note": "Abstention disabled (ablation mode); recommendation not certified.",
                "validated_failure_rate": float(fb_obs.get("failure_rate", 1.0)),
                "validated_exact_binomial_upper_95": float(fb_obs.get("exact_binomial_upper_95", 1.0)),
                "validated_wilson_upper_95": float(fb_obs.get("wilson_upper_95", 1.0)),
                "validated_mean_latency_ms": float(fb_obs.get("mean_latency_ms", float("nan"))),
                "final_validation_n": int(fb_obs.get("n", 0)),
                "final_validation_batches": int(fb_obs.get("batches", 0)),
                "baseline_failure_rate": None,
                "risk_reduction_pp": None,
                "cost_per_trial": float(COSTS[KNOBS.index(fb_knob)]),
                "forced_without_abstention": True,
            }

        abstained = recommended is None
        if abstained and not abstention_reasons:
            abstention_reasons.append("no_validated_intervention_found")

        return {
            "target_risk": self.target_risk,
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
