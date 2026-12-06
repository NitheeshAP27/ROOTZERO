"""Read-only benchmark and artifact loaders, label formatters, and outcome accounting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_V1_DIR = RESULTS_DIR / "v1"
MEMORY_BENCHMARK_DIR = RESULTS_DIR / "advanced" / "causal_memory"

METHOD_DISPLAY_NAMES = {
    "rootzero_active": "ROOTZERO V2 (Active EIG + Mitigate)",
    "rootzero_v2": "ROOTZERO V2 (Active EIG + Mitigate)",
    "rootzero_v1": "ROOTZERO V1 (Frozen Prevent-Only)",
    "random_selection": "Random Experiment Selection",
    "greedy_selection": "Greedy Benefit Selection",
    "observational_regression": "Observational OLS Regression",
    "random_forest_importance": "Observational Random Forest",
    "exhaustive_reference": "Exhaustive Search V2 (Reference)",
    "exhaustive_v1": "Exhaustive Search V1 (Prevent-Only)",
    "ablation_no_obs_prior": "Ablation: No Observational Prior",
    "ablation_no_abstention": "Ablation: No Abstention (Forced)",
}

FAMILY_DISPLAY_NAMES = {
    "ALL": "All Environments",
    "ordinary": "Ordinary Linear",
    "twins": "Exact Twins",
    "nonlinear": "Held-Out Nonlinear",
    "null_control": "Null Control (No Fault)",
}

ABSTENTION_EXPLANATIONS = {
    "discovery_not_supported_at_threshold": "Causal discovery joint posterior stayed below the required 90% confidence threshold.",
    "discovery_model_mismatch": "Predictive residuals indicated structural or nonlinear mismatch during discovery.",
    "no_causal_control_identified": "No permitted operational control showed sufficient causal effect to justify an intervention (consistent with no active cause or insufficient evidence under budget).",
    "no_validated_intervention_found": "No candidate control satisfied locked 48-replica statistical validation within the available budget.",
}


def display_method_name(method_id: str) -> str:
    return METHOD_DISPLAY_NAMES.get(str(method_id), str(method_id))


def display_family_name(family_id: str) -> str:
    return FAMILY_DISPLAY_NAMES.get(str(family_id), str(family_id))


def format_abstention_reason(code: str) -> str:
    """Translate technical abstention reason tags into plain-language explanations."""
    raw = str(code or "").strip()
    if not raw:
        return "Abstained because statistical certification requirements were not met."
    if raw in ABSTENTION_EXPLANATIONS:
        return ABSTENTION_EXPLANATIONS[raw]

    knobs = ("cache", "database", "workers", "logging")
    matched_knob = next((k for k in knobs if raw.endswith(f"_{k}")), None)
    prefix = raw[: -(len(matched_knob) + 1)] if matched_knob else raw
    knob_txt = f"control '{matched_knob}'" if matched_knob else "candidate control"

    if prefix == "insufficient_budget_for":
        return f"Remaining budget was insufficient to test {knob_txt} while reserving capacity for locked validation."
    if prefix == "insufficient_budget_for_probes":
        return f"Remaining budget was insufficient to run dose-response probes for {knob_txt}."
    if prefix == "no_monotone_benefit_supported":
        return f"Dose-response probing for {knob_txt} did not support a monotone failure-risk reduction."
    if prefix == "target_risk_and_mitigation_infeasible":
        return (
            f"Neither failure prevention (<= 15% risk upper bound) nor meaningful mitigation "
            f"(>= 10 pp reduction lower bound) was supported for {knob_txt} within permitted bounds (<= 30%)."
        )
    if prefix == "locked_prevention_validation_failed":
        return (
            f"Pre-lock candidate for {knob_txt} appeared promising on small probes but failed locked 48-replica "
            f"prevention certification (one-sided 95% exact binomial upper bound exceeded 15%)."
        )
    if prefix == "locked_mitigation_validation_failed":
        return (
            f"Pre-lock candidate for {knob_txt} failed locked 48-replica mitigation certification "
            f"(one-sided 95% paired risk-reduction lower bound was below 10 pp)."
        )
    return f"Statistical safeguard triggered ({raw})."


def format_abstention_reasons(reasons: list[str] | None) -> list[str]:
    if not reasons:
        return []
    seen = set()
    out = []
    for r in reasons:
        msg = format_abstention_reason(r)
        if msg not in seen:
            seen.add(msg)
            out.append(msg)
    return out


def safe_read_csv(path: Path) -> pd.DataFrame | None:
    """Return DataFrame from CSV or None if missing, empty, or malformed."""
    if not path.exists():
        return None
    try:
        if path.stat().st_size == 0:
            return pd.DataFrame()
        return pd.read_csv(path)
    except Exception:
        return None


def safe_read_json(path: Path) -> dict | list | None:
    """Return parsed JSON or None if missing or invalid."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_benchmark_bundle(results_dir: Path | str = RESULTS_DIR) -> dict:
    """Load all benchmark artifacts from `results_dir` without ever modifying files."""
    base = Path(results_dir)
    return {
        "dir": base,
        "manifest": safe_read_json(base / "benchmark_manifest.json"),
        "summary": safe_read_csv(base / "benchmark_summary.csv"),
        "raw": safe_read_csv(base / "benchmark_raw.csv"),
        "budget_curves": safe_read_csv(base / "budget_curves.csv"),
        "dose07": safe_read_csv(base / "dose_prediction_results.csv"),
        "drift": safe_read_csv(base / "drift_results.csv"),
        "drift_traj": safe_read_csv(base / "drift_trajectory_sample.csv"),
    }


def fmt_metric(val, fmt: str = "{:.3f}", suffix: str = "") -> str:
    """Format numeric metric safely when val is None or NaN."""
    if val is None or pd.isna(val):
        return "N/A"
    return fmt.format(float(val)) + suffix


def fmt_pct(val, decimals: int = 1) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val) * 100.0:.{decimals}f}%"


def compute_complete_outcome_accounting(
    df_summary: pd.DataFrame | None,
    df_raw: pd.DataFrame | None = None,
    *,
    family: str = "ALL",
) -> pd.DataFrame:
    """Compute mutually exclusive outcome proportions accounting for every environment.

    Uses `df_raw` when matching rows are available so FORCED uncertified outcomes are
    never omitted or artificially rescaled to 100%. Falls back to `df_summary` cleanly
    and surfaces any remaining discrepancy explicitly as `unclassified`.
    """
    if df_summary is None or df_summary.empty:
        return pd.DataFrame()
    sub_sum = df_summary[df_summary["family"] == family].copy()
    if sub_sum.empty:
        return pd.DataFrame()

    raw_usable = (
        df_raw is not None
        and not df_raw.empty
        and {"method", "family", "abstained", "incorrect_rec"}.issubset(df_raw.columns)
    )

    records: list[dict] = []
    for _, srow in sub_sum.iterrows():
        method = str(srow["method"])
        raw_m = pd.DataFrame()
        if raw_usable:
            raw_m = df_raw[df_raw["method"] == method]
            if family != "ALL":
                raw_m = raw_m[raw_m["family"] == family]

        if not raw_m.empty:
            n_envs = len(raw_m)
            has_v2_cols = {"prevent_success", "mitigate_success"}.issubset(raw_m.columns)
            if has_v2_cols:
                is_prev = (raw_m["prevent_success"].fillna(0) == 1) & (raw_m["incorrect_rec"].fillna(0) == 0)
                is_mit = (raw_m["mitigate_success"].fillna(0) == 1) & (raw_m["incorrect_rec"].fillna(0) == 0) & (~is_prev)
            else:
                succ = raw_m["success_all"].fillna(0) == 1 if "success_all" in raw_m.columns else pd.Series(False, index=raw_m.index)
                is_prev = succ & (raw_m["incorrect_rec"].fillna(0) == 0)
                is_mit = pd.Series(False, index=raw_m.index)

            is_incorr = (raw_m["incorrect_rec"].fillna(0) == 1) & (~is_prev) & (~is_mit)
            is_abst = (raw_m["abstained"].fillna(0) == 1) & (~is_prev) & (~is_mit) & (~is_incorr)
            is_forced_uncert = (raw_m["abstained"].fillna(0) == 0) & (~is_prev) & (~is_mit) & (~is_incorr)
            assigned = is_prev | is_mit | is_forced_uncert | is_incorr | is_abst
            is_unclass = ~assigned

            prev_rate = float(is_prev.mean())
            mit_rate = float(is_mit.mean())
            forced_rate = float(is_forced_uncert.mean())
            incorr_rate = float(is_incorr.mean())
            abst_rate = float(is_abst.mean())
            unclass_rate = float(is_unclass.mean())
            issued_rate = float((raw_m["abstained"].fillna(0) == 0).mean())
        else:
            n_envs = int(srow.get("n_envs", 0)) if not pd.isna(srow.get("n_envs")) else 0
            has_v2 = "prevent_success_mean" in srow.index
            prev_raw = srow.get("prevent_success_mean") if has_v2 else srow.get("success_all_mean")
            mit_raw = srow.get("mitigate_success_mean") if has_v2 else 0.0
            abst_raw = srow.get("abstained_mean")
            incorr_raw = srow.get("incorrect_rec_mean")
            cov_raw = srow.get("coverage_mean")

            has_nan = any(pd.isna(x) for x in (prev_raw, mit_raw, abst_raw, incorr_raw))
            prev_rate = 0.0 if pd.isna(prev_raw) else float(prev_raw)
            mit_rate = 0.0 if pd.isna(mit_raw) else float(mit_raw)
            abst_rate = 0.0 if pd.isna(abst_raw) else float(abst_raw)
            incorr_rate = 0.0 if pd.isna(incorr_raw) else float(incorr_raw)
            issued_rate = float(cov_raw) if not pd.isna(cov_raw) else (1.0 - abst_rate if not pd.isna(abst_raw) else float("nan"))

            known_sum = prev_rate + mit_rate + abst_rate + incorr_rate
            residual = max(0.0, 1.0 - known_sum)
            if not has_nan and not pd.isna(cov_raw) and residual > 1e-6 and float(cov_raw) > prev_rate + mit_rate + 1e-6:
                forced_rate = min(residual, max(0.0, float(cov_raw) - prev_rate - mit_rate))
                unclass_rate = max(0.0, residual - forced_rate)
            else:
                forced_rate = 0.0
                unclass_rate = residual if residual > 1e-6 else 0.0

        total_accounted = prev_rate + mit_rate + forced_rate + incorr_rate + abst_rate + unclass_rate
        records.append({
            "method": method,
            "method_label": display_method_name(method),
            "family": family,
            "n_envs": n_envs,
            "validated_prevent": prev_rate,
            "validated_mitigate": mit_rate,
            "validated_total": prev_rate + mit_rate,
            "uncertified_forced": forced_rate,
            "incorrect_rec": incorr_rate,
            "abstained": abst_rate,
            "unclassified": unclass_rate,
            "issued_recommendations": issued_rate,
            "total_accounted": total_accounted,
        })

    return pd.DataFrame(records)


def compute_dose07_coverage_stats(df_dose07: pd.DataFrame | None) -> pd.DataFrame:
    """Compute MAE, RMSE, and empirical vs nominal 95% PI coverage per method."""
    if df_dose07 is None or df_dose07.empty:
        return pd.DataFrame()
    req = {"method", "abs_error_07", "covered_95"}
    if not req.issubset(df_dose07.columns):
        return pd.DataFrame()

    rows = []
    for method, grp in df_dose07.groupby("method", sort=False):
        emp_cov = float(grp["covered_95"].mean()) if len(grp) else float("nan")
        mae = float(grp["abs_error_07"].mean()) if len(grp) else float("nan")
        rmse = float(np.sqrt(grp["sq_error_07"].mean())) if "sq_error_07" in grp.columns and len(grp) else float("nan")
        rows.append({
            "method": str(method),
            "method_label": display_method_name(str(method)),
            "n_predictions": int(len(grp)),
            "mae_pp": mae * 100.0 if not pd.isna(mae) else float("nan"),
            "rmse_pp": rmse * 100.0 if not pd.isna(rmse) else float("nan"),
            "empirical_ci95_coverage": emp_cov,
            "nominal_ci95_target": 0.95,
            "undercoverage_pp": (0.95 - emp_cov) * 100.0 if not pd.isna(emp_cov) else float("nan"),
        })
    return pd.DataFrame(rows)


def load_causal_memory_benchmark_bundle(base_dir: Path | None = None) -> dict:
    """Load Phase 8.2 causal memory benchmark artifacts cleanly if present."""
    d = base_dir or MEMORY_BENCHMARK_DIR
    return {
        "dir": str(d),
        "summary": safe_read_csv(d / "memory_benchmark_summary.csv"),
        "raw": safe_read_csv(d / "memory_benchmark_raw.csv"),
        "manifest": safe_read_json(d / "memory_benchmark_manifest.json"),
    }
