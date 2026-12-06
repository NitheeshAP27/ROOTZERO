"""Structured, JSON-serializable Evidence Ledger for ROOTZERO investigations.

Aggregates prior/posterior probabilities, experiment selection scores,
tested magnitudes, observed vs. predicted outcomes, confidence intervals,
experiment costs, independent validation results, and recommendation or
abstention decisions. Contains no hidden simulator truth.
"""
import json
from pathlib import Path
from .bayes import MASKS
from .contracts import KNOBS, COSTS, SLO_MS, MAX_DOSE


SUBSET_LABELS = [
    tuple(k for k, on in zip(KNOBS, mask) if on)
    for mask in MASKS
]


def build_evidence_ledger(
    discovery_result: dict,
    optimization_result: dict,
    *,
    total_cost_budget: float,
    discovery_budget: float,
    max_experiments: int,
    posterior_threshold: float,
    metadata: dict | None = None,
) -> dict:
    """Assemble a complete, JSON-serializable Evidence Ledger dict."""
    disc_cost = float(discovery_result.get("experiment_cost", 0.0))
    dr_cost = float(optimization_result.get("dose_response_cost", 0.0))
    val_cost = float(optimization_result.get("validation_cost", 0.0))
    total_cost = disc_cost + dr_cost + val_cost

    disc_steps = list(discovery_result.get("steps", []))
    opt_timeline = list(optimization_result.get("timeline", []))
    timeline = disc_steps + opt_timeline

    disc_batches = len(disc_steps)
    disc_replicas = int(sum(int(e.get("n", 0)) for e in disc_steps))
    dr_batches = int(optimization_result.get("dose_response_batches", 0))
    dr_replicas = int(optimization_result.get("dose_response_replicas", 0))
    val_batches = int(optimization_result.get("validation_batches", 0))
    val_replicas = int(optimization_result.get("validation_replicas", 0))
    total_batches = disc_batches + dr_batches + val_batches
    total_replicas = disc_replicas + dr_replicas + val_replicas

    rec = optimization_result.get("recommended_intervention")
    val_records = optimization_result.get("independent_validation", [])
    last_val = val_records[-1] if val_records else None

    # Collect all tested intervention magnitudes across all stages per knob
    tested_magnitudes_all: dict[str, list[float]] = {k: [] for k in KNOBS}
    for ev in timeline:
        if isinstance(ev.get("doses"), dict):
            for k, d in ev["doses"].items():
                if k in tested_magnitudes_all and d is not None:
                    val = float(d)
                    if not any(abs(val - x) <= 1e-9 for x in tested_magnitudes_all[k]):
                        tested_magnitudes_all[k].append(val)
        else:
            k = ev.get("knob")
            d = ev.get("dose")
            if k in tested_magnitudes_all and d is not None:
                val = float(d)
                if not any(abs(val - x) <= 1e-9 for x in tested_magnitudes_all[k]):
                    tested_magnitudes_all[k].append(val)
    for k in tested_magnitudes_all:
        tested_magnitudes_all[k].sort()

    return {
        "schema_version": "1.0",
        "metadata": {
            "knobs": list(KNOBS),
            "costs": dict(zip(KNOBS, COSTS)),
            "slo_ms": float(SLO_MS),
            "max_dose": float(MAX_DOSE),
            "total_cost_budget": float(total_cost_budget),
            "discovery_budget": float(discovery_budget),
            "max_discovery_experiments": int(max_experiments),
            "posterior_threshold": float(posterior_threshold),
            "target_risk": float(optimization_result["target_risk"]),
            "min_mitigation_reduction": float(optimization_result.get("min_mitigation_reduction", 0.10)),
            "enable_mitigation": bool(optimization_result.get("enable_mitigation", True)),
            "search_resolution": float(optimization_result["resolution"]),
            "dose_bounds": list(optimization_result["dose_bounds"]),
            **(metadata or {}),
        },
        "observation_summary": discovery_result.get("observation_summary", {}),
        "priors_and_posteriors": {
            "subset_labels": [list(s) for s in SUBSET_LABELS],
            "prior_probabilities": discovery_result.get("prior_probabilities", []),
            "posterior_probabilities": discovery_result.get("posterior_probabilities", []),
            "prior_inclusion": discovery_result.get("prior_inclusion", {}),
            "posterior_inclusion": discovery_result.get("inclusion", {}),
            "expected_effects_ms": discovery_result.get("expected_effects_ms", {}),
            "active_hypothesis": discovery_result.get("active_hypothesis", []),
            "posterior_probability": float(discovery_result.get("posterior_probability", 0.0)),
            "entropy_final": float(discovery_result.get("entropy_final", 0.0)),
        },
        "discovery_confidence": {
            "status": discovery_result.get("status", "uncertain"),
            "joint_posterior_probability": float(discovery_result.get("posterior_probability", 0.0)),
            "posterior_threshold": float(posterior_threshold),
            "active_hypothesis": discovery_result.get("active_hypothesis", []),
            "marginal_inclusion": discovery_result.get("inclusion", {}),
            "model_mismatch_warning": bool(discovery_result.get("model_mismatch_warning", False)),
        },
        "intervention_effectiveness": {
            "decision_category": optimization_result.get("decision_category", "ABSTAIN"),
            "validated": bool(rec is not None and not rec.get("forced_without_abstention", False)),
            "prevention_achieved": bool(rec.get("prevention_achieved", False)) if rec else False,
            "abstained": bool(optimization_result.get("abstained", True)),
            "abstention_reasons": optimization_result.get("abstention_reasons", []),
            "locked_candidate": optimization_result.get("locked_candidate"),
            "recommended_intervention": rec,
            "remaining_failure_risk": float(rec["remaining_failure_risk"]) if rec and "remaining_failure_risk" in rec else None,
            "remaining_failure_risk_upper_95": float(rec["remaining_failure_risk_upper_95"]) if rec and "remaining_failure_risk_upper_95" in rec else None,
            "validated_risk_reduction": float(rec["validated_risk_reduction"]) if rec and rec.get("validated_risk_reduction") is not None else None,
            "validated_risk_reduction_lcb_95": float(rec["validated_risk_reduction_lcb_95"]) if rec and rec.get("validated_risk_reduction_lcb_95") is not None else None,
            "final_validation_n": int(last_val["n"]) if last_val else 0,
            "final_validation_batches": int(last_val["batches"]) if last_val else 0,
            "final_validation_failures": int(last_val["failures"]) if last_val else 0,
            "exact_binomial_upper_95": float(last_val["exact_binomial_upper_95"]) if last_val else None,
            "wilson_upper_95": float(last_val["wilson_upper_95"]) if last_val else None,
            "paired_risk_reduction_lcb_95": float(last_val["paired_risk_reduction_lcb_95"]) if last_val and "paired_risk_reduction_lcb_95" in last_val else None,
            "target_risk": float(optimization_result["target_risk"]),
            "min_mitigation_reduction": float(optimization_result.get("min_mitigation_reduction", 0.10)),
        },
        "discovery": {
            "status": discovery_result.get("status", "uncertain"),
            "stopping_reason": discovery_result.get("stopping_reason", ""),
            "model_mismatch_warning": bool(discovery_result.get("model_mismatch_warning", False)),
            "experiment_count": int(discovery_result.get("experiment_count", 0)),
            "experiment_cost": disc_cost,
            "replicas": disc_replicas,
            "steps": disc_steps,
        },
        "memory_reuse": _assemble_memory_accounting(
            discovery_result=discovery_result,
            optimization_result=optimization_result,
            total_batches=total_batches,
            total_cost=total_cost,
        ),
        "dose_response": optimization_result.get("dose_response", {}),
        "tested_magnitudes": tested_magnitudes_all,
        "optimization": {
            "decision_category": optimization_result.get("decision_category", "ABSTAIN"),
            "candidate_knobs_evaluated": optimization_result.get("candidate_knobs_evaluated", []),
            "locked_candidate": optimization_result.get("locked_candidate"),
            "independent_validation": val_records,
            "recommended_intervention": rec,
            "joint_optimization": optimization_result.get("joint_optimization"),
            "abstained": bool(optimization_result.get("abstained", True)),
            "abstention_reasons": optimization_result.get("abstention_reasons", []),
        },
        "budget_accounting": {
            "discovery_cost": disc_cost,
            "discovery_batches": disc_batches,
            "discovery_replicas": disc_replicas,
            "dose_response_cost": dr_cost,
            "dose_response_batches": dr_batches,
            "dose_response_replicas": dr_replicas,
            "validation_cost": val_cost,
            "validation_batches": val_batches,
            "validation_replicas": val_replicas,
            "total_cost": total_cost,
            "total_batches": total_batches,
            "total_replicas": total_replicas,
            "total_experiments": len(timeline),
            "budget_remaining": float(max(0.0, float(total_cost_budget) - total_cost)),
        },
        "timeline": timeline,
    }


def _assemble_memory_accounting(
    *,
    discovery_result: dict,
    optimization_result: dict,
    total_batches: int,
    total_cost: float,
) -> dict:
    """Assemble auditable persistent causal memory reuse accounting (zero fabricated savings)."""
    mem = dict(discovery_result.get("memory_reuse") or {})
    mem.setdefault("enabled", False)
    mem.setdefault("prior_applied", False)
    mem.setdefault("prior_reverted_on_conflict", False)
    mem.setdefault("retrieved_count", 0)
    mem.setdefault("accepted_count", 0)
    mem.setdefault("rejected_count", 0)
    mem.setdefault("rejected_reasons", {})
    mem.setdefault("accepted_evidence_ids", [])
    mem.setdefault("accepted_records_summary", [])
    mem.setdefault("rejected_records_summary", [])
    mem.setdefault("conflicts_detected", [])
    mem.setdefault("fresh_confirmed_knobs", [])
    mem["dose_hints_applied"] = list(optimization_result.get("dose_hints_applied", []))
    mem["fresh_experiments_executed"] = int(total_batches)
    mem["fresh_discovery_experiments"] = int(discovery_result.get("experiment_count", 0))
    mem["actual_experimental_cost"] = round(float(total_cost), 6)
    mem["matched_baseline_comparison"] = None
    mem["savings_note"] = (
        "Experiment and cost savings are reported only when compared against a matched no-memory run; never fabricated."
    )
    return mem


def save_ledger(ledger: dict, path: str | Path) -> Path:
    """Persist Evidence Ledger as formatted JSON."""
    out = Path(path)
    out.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return out
