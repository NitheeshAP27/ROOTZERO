"""Zero-dependency publication-grade SVG chart generator from benchmark CSV outputs.

Generates the 6 required Phase 2 charts in `results/charts/`:
1. 01_accuracy_vs_budget.svg
2. 02_intervention_success_by_family.svg
3. 03_experimental_cost_comparison.svg
4. 04_minimum_dose_gap.svg
5. 05_predicted_vs_observed_risk_07.svg
6. 06_drift_detection_and_recovery.svg
"""
import csv
from html import escape
from pathlib import Path
import numpy as np

PALETTE = {
    "rootzero_active": "#1f77b4",
    "greedy_selection": "#ff7f0e",
    "random_selection": "#7f7f7f",
    "observational_regression": "#9467bd",
    "random_forest_importance": "#8c564b",
    "exhaustive_reference": "#2ca02c",
    "ablation_no_obs_prior": "#17becf",
    "ablation_no_abstention": "#d62728",
    "ordinary": "#1f77b4",
    "twins": "#2ca02c",
    "nonlinear": "#d62728",
    "null_control": "#7f7f7f",
}

DISPLAY_NAMES = {
    "rootzero_active": "ROOTZERO (Active EIG)",
    "greedy_selection": "Greedy Benefit",
    "random_selection": "Random Selection",
    "observational_regression": "Obs. Regression",
    "random_forest_importance": "Random Forest",
    "exhaustive_reference": "Exhaustive Ref.",
    "ablation_no_obs_prior": "No Obs. Prior",
    "ablation_no_abstention": "No Abstention",
}


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#1e293b} .title{font-size:16px;font-weight:700} '
        '.subtitle{font-size:11px;fill:#475569} .axis{font-size:11px;fill:#334155} .legend{font-size:11px}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="24" y="28" class="title">{escape(title)}</text>',
    ]


def _plot_axes(lines: list[str], x0: float, y0: float, x1: float, y1: float, y_ticks: list[float], y_fmt: str = "{:.2f}", y_min: float = 0.0, y_max: float = 1.0) -> None:
    lines.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#334155" stroke-width="1.2"/>')
    lines.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#334155" stroke-width="1.2"/>')
    for yt in y_ticks:
        py = y1 - (yt - y_min) / max(y_max - y_min, 1e-12) * (y1 - y0)
        lines.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{x0 - 8}" y="{py + 4:.1f}" text-anchor="end" class="axis">{y_fmt.format(yt)}</text>')


def generate_all_charts(results_dir: str | Path = "results") -> list[Path]:
    res = Path(results_dir)
    charts_dir = res / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    summary = _read_csv(res / "benchmark_summary.csv")
    raw = _read_csv(res / "benchmark_raw.csv")
    budget = _read_csv(res / "budget_curves.csv")
    dose07 = _read_csv(res / "dose_prediction_results.csv")
    drift_traj = _read_csv(res / "drift_trajectory_sample.csv")
    drift_res = _read_csv(res / "drift_results.csv")

    generated: list[Path] = []
    if budget and summary:
        generated.append(_chart_accuracy_vs_budget(charts_dir / "01_accuracy_vs_budget.svg", budget, summary))
    if summary:
        generated.append(_chart_success_by_family(charts_dir / "02_intervention_success_by_family.svg", summary))
        generated.append(_chart_cost_comparison(charts_dir / "03_experimental_cost_comparison.svg", raw, summary))
        generated.append(_chart_minimum_dose_gap(charts_dir / "04_minimum_dose_gap.svg", summary))
    if dose07:
        generated.append(_chart_predicted_vs_observed_07(charts_dir / "05_predicted_vs_observed_risk_07.svg", dose07))
    if drift_traj:
        generated.append(_chart_drift_recovery(charts_dir / "06_drift_detection_and_recovery.svg", drift_traj, drift_res))
    return generated


def _chart_accuracy_vs_budget(path: Path, budget: list[dict], summary: list[dict]) -> Path:
    W, H = 820, 460
    x0, y0, x1, y1 = 75, 65, 610, 395
    lines = _svg_header(W, H, "Causal Subset Accuracy vs. Experiment Budget")
    lines.append('<text x="24" y="46" class="subtitle">Mean exact subset accuracy across held-out environments (step 0 = prior)</text>')
    _plot_axes(lines, x0, y0, x1, y1, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    steps = sorted({int(r["step"]) for r in budget})
    max_s = max(steps) if steps else 8
    for s in steps:
        px = x0 + (s / max(max_s, 1)) * (x1 - x0)
        lines.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="#f1f5f9" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{y1 + 18}" text-anchor="middle" class="axis">{s}</text>')
    lines.append(f'<text x="{(x0 + x1)/2:.1f}" y="{y1 + 38}" text-anchor="middle" class="axis">Discovery Experiments (Batches)</text>')
    lines.append(f'<text x="22" y="{(y0 + y1)/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {(y0 + y1)/2:.1f})" class="axis">Exact Subset Accuracy</text>')

    seq_methods = ["rootzero_active", "greedy_selection", "random_selection", "ablation_no_obs_prior"]
    ly = 85
    for m in seq_methods:
        pts = []
        for s in steps:
            vals = [float(r["exact_accuracy"]) for r in budget if r["method"] == m and int(r["step"]) == s]
            if vals:
                mean_v = float(np.mean(vals))
                px = x0 + (s / max(max_s, 1)) * (x1 - x0)
                py = y1 - mean_v * (y1 - y0)
                pts.append((px, py, mean_v))
        if pts:
            col = PALETTE.get(m, "#333333")
            d_str = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py, _) in enumerate(pts))
            lines.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.4"/>')
            for px, py, _ in pts:
                lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{col}"/>')
            lines.append(f'<line x1="630" y1="{ly}" x2="652" y2="{ly}" stroke="{col}" stroke-width="2.5"/>')
            lines.append(f'<text x="658" y="{ly + 4}" class="legend">{escape(DISPLAY_NAMES.get(m, m))}</text>')
            ly += 22

    # Reference horizontal lines for zero-experiment observational baselines & exhaustive ref
    for m, dash in [("observational_regression", "5,4"), ("random_forest_importance", "2,3"), ("exhaustive_reference", "8,4")]:
        match = [r for r in summary if r["method"] == m and r["family"] == "ALL"]
        if match:
            acc = float(match[0]["exact_subset_acc_mean"])
            py = y1 - acc * (y1 - y0)
            col = PALETTE.get(m, "#555")
            lines.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{col}" stroke-width="1.6" stroke-dasharray="{dash}"/>')
            lines.append(f'<line x1="630" y1="{ly}" x2="652" y2="{ly}" stroke="{col}" stroke-width="1.8" stroke-dasharray="{dash}"/>')
            lines.append(f'<text x="658" y="{ly + 4}" class="legend">{escape(DISPLAY_NAMES.get(m, m))} ({acc:.2f})</text>')
            ly += 22

    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _chart_success_by_family(path: Path, summary: list[dict]) -> Path:
    W, H = 860, 460
    x0, y0, x1, y1 = 75, 65, 650, 390
    lines = _svg_header(W, H, "Prevention & Mitigation Rates by Generator Family (V2 vs V1)")
    lines.append('<text x="24" y="46" class="subtitle">Stacked validated PREVENT (solid) + MITIGATE (lighter) vs. V1 PREVENT-only baseline (never merged into one number)</text>')
    _plot_axes(lines, x0, y0, x1, y1, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    families = [f for f in ("ordinary", "twins", "nonlinear", "null_control", "ALL") if any(r["family"] == f for r in summary)]
    methods = [m for m in ("observational_regression", "random_forest_importance", "random_selection", "greedy_selection", "rootzero_v1", "rootzero_active", "exhaustive_reference") if any(r["method"] == m for r in summary)]
    n_f = len(families)
    n_m = len(methods)
    grp_w = (x1 - x0) / max(n_f, 1)
    bar_w = grp_w * 0.78 / max(n_m, 1)

    for fi, fam in enumerate(families):
        gx = x0 + fi * grp_w + grp_w * 0.11
        lines.append(f'<text x="{x0 + (fi + 0.5) * grp_w:.1f}" y="{y1 + 20}" text-anchor="middle" class="axis">{escape(fam)}</text>')
        for mi, m in enumerate(methods):
            match = [r for r in summary if r["method"] == m and r["family"] == fam]
            if not match:
                continue
            prev_v = float(match[0].get("prevent_success_mean", match[0].get("success_all_mean", 0.0)))
            mit_v = float(match[0].get("mitigate_success_mean", 0.0))
            if np.isnan(prev_v):
                prev_v = 0.0
            if np.isnan(mit_v):
                mit_v = 0.0
            bx = gx + mi * bar_w
            col = PALETTE.get(m, "#1f77b4")
            bh_p = prev_v * (y1 - y0)
            by_p = y1 - bh_p
            if bh_p > 0:
                lines.append(f'<rect x="{bx:.1f}" y="{by_p:.1f}" width="{bar_w - 2:.1f}" height="{bh_p:.1f}" fill="{col}" opacity="0.95"/>')
            bh_m = mit_v * (y1 - y0)
            by_m = by_p - bh_m
            if bh_m > 0:
                lines.append(f'<rect x="{bx:.1f}" y="{by_m:.1f}" width="{bar_w - 2:.1f}" height="{bh_m:.1f}" fill="{col}" opacity="0.45" stroke="{col}" stroke-width="0.8"/>')

    ly = 85
    for m in methods:
        col = PALETTE.get(m, "#1f77b4")
        lbl = "ROOTZERO V1 (Prevent only)" if m == "rootzero_v1" else DISPLAY_NAMES.get(m, m)
        lines.append(f'<rect x="665" y="{ly - 9}" width="12" height="12" fill="{col}" opacity="0.92"/>')
        lines.append(f'<text x="683" y="{ly + 1}" class="legend">{escape(lbl)}</text>')
        ly += 22
    lines.append('<text x="665" y="270" class="subtitle">Solid bottom = PREVENT</text>')
    lines.append('<text x="665" y="288" class="subtitle">Shaded top = MITIGATE</text>')
    lines.append(f'<text x="22" y="{(y0 + y1)/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {(y0 + y1)/2:.1f})" class="axis">Validated Rate</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _chart_cost_comparison(path: Path, raw: list[dict], summary: list[dict]) -> Path:
    W, H = 820, 440
    x0, y0, x1, y1 = 185, 65, 650, 385
    lines = _svg_header(W, H, "Mean Experimental Cost Breakdown by Method")
    lines.append('<text x="24" y="46" class="subtitle">Stacked mean cost across discovery, dose-response probing, and locked final validation (95% total CI)</text>')

    methods = [m for m in ["observational_regression", "random_forest_importance", "random_selection", "greedy_selection", "rootzero_active", "ablation_no_obs_prior", "exhaustive_reference"] if any(r["method"] == m for r in summary)]
    max_c = max((float(r["total_cost_ci_high"]) for r in summary if r["family"] == "ALL" and r["method"] in methods), default=30.0)
    x_max = float(np.ceil(max_c / 10.0) * 10.0)

    lines.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#334155" stroke-width="1.2"/>')
    lines.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#334155" stroke-width="1.2"/>')
    for xt in np.linspace(0.0, x_max, 6):
        px = x0 + (xt / max(x_max, 1e-9)) * (x1 - x0)
        lines.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{y1 + 18}" text-anchor="middle" class="axis">{xt:.0f}</text>')
    lines.append(f'<text x="{(x0 + x1)/2:.1f}" y="{y1 + 38}" text-anchor="middle" class="axis">Mean Total Experimental Cost</text>')

    row_h = (y1 - y0) / max(len(methods), 1)
    bh = row_h * 0.62
    for idx, m in enumerate(methods):
        sub = [r for r in raw if r["method"] == m]
        d_c = float(np.mean([float(r["discovery_cost"]) for r in sub])) if sub else 0.0
        dr_c = float(np.mean([float(r["dose_response_cost"]) for r in sub])) if sub else 0.0
        v_c = float(np.mean([float(r["validation_cost"]) for r in sub])) if sub else 0.0
        match = [r for r in summary if r["method"] == m and r["family"] == "ALL"][0]
        lo = float(match["total_cost_ci_low"])
        hi = float(match["total_cost_ci_high"])
        tot = d_c + dr_c + v_c
        by = y0 + idx * row_h + (row_h - bh) / 2.0
        lines.append(f'<text x="{x0 - 8}" y="{by + bh/2 + 4:.1f}" text-anchor="end" class="axis">{escape(DISPLAY_NAMES.get(m, m))}</text>')

        cur_x = x0
        for part, col in [(d_c, "#3b82f6"), (dr_c, "#f59e0b"), (v_c, "#10b981")]:
            pw = (part / max(x_max, 1e-9)) * (x1 - x0)
            if pw > 0:
                lines.append(f'<rect x="{cur_x:.1f}" y="{by:.1f}" width="{pw:.1f}" height="{bh:.1f}" fill="{col}"/>')
                cur_x += pw
        px_lo = x0 + (lo / max(x_max, 1e-9)) * (x1 - x0)
        px_hi = x0 + (hi / max(x_max, 1e-9)) * (x1 - x0)
        cy = by + bh / 2.0
        lines.append(f'<line x1="{px_lo:.1f}" y1="{cy:.1f}" x2="{px_hi:.1f}" y2="{cy:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
        lines.append(f'<text x="{px_hi + 6:.1f}" y="{cy + 4:.1f}" class="axis">{tot:.1f}</text>')

    for idx, (lbl, col) in enumerate([("Discovery", "#3b82f6"), ("Dose-Response", "#f59e0b"), ("Locked Validation", "#10b981")]):
        ly = 90 + idx * 24
        lines.append(f'<rect x="680" y="{ly - 9}" width="12" height="12" fill="{col}"/>')
        lines.append(f'<text x="698" y="{ly + 1}" class="legend">{lbl}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _chart_minimum_dose_gap(path: Path, summary: list[dict]) -> Path:
    W, H = 780, 420
    x0, y0, x1, y1 = 80, 65, 740, 345
    lines = _svg_header(W, H, "Absolute Minimum-Dose Gap vs. Exhaustive Reference (pp)")
    lines.append('<text x="24" y="46" class="subtitle">Mean absolute dose difference (in percentage points) when recommending on the same active knob</text>')

    methods = [m for m in ["observational_regression", "random_forest_importance", "random_selection", "greedy_selection", "rootzero_active", "ablation_no_obs_prior"] if any(r["method"] == m for r in summary)]
    vals, los, his = [], [], []
    for m in methods:
        match = [r for r in summary if r["method"] == m and r["family"] == "ALL"][0]
        v = float(match["abs_dose_gap_vs_exhaustive_mean"])
        lo = float(match["abs_dose_gap_vs_exhaustive_ci_low"])
        hi = float(match["abs_dose_gap_vs_exhaustive_ci_high"])
        vals.append(0.0 if np.isnan(v) else v * 100.0)
        los.append(0.0 if np.isnan(lo) else lo * 100.0)
        his.append(0.0 if np.isnan(hi) else hi * 100.0)

    y_max = max(5.0, float(np.ceil(max(his + [1.0]) / 2.0) * 2.0))
    _plot_axes(lines, x0, y0, x1, y1, list(np.linspace(0.0, y_max, 6)), y_fmt="{:.1f}", y_min=0.0, y_max=y_max)

    slot = (x1 - x0) / max(len(methods), 1)
    bw = slot * 0.55
    for idx, m in enumerate(methods):
        bx = x0 + idx * slot + (slot - bw) / 2.0
        bh = vals[idx] / y_max * (y1 - y0)
        by = y1 - bh
        col = PALETTE.get(m, "#1f77b4")
        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(bh, 1.0):.1f}" fill="{col}" opacity="0.88"/>')
        cx = bx + bw / 2.0
        py_lo = y1 - los[idx] / y_max * (y1 - y0)
        py_hi = y1 - his[idx] / y_max * (y1 - y0)
        lines.append(f'<line x1="{cx:.1f}" y1="{py_lo:.1f}" x2="{cx:.1f}" y2="{py_hi:.1f}" stroke="#0f172a" stroke-width="1.3"/>')
        lines.append(f'<text x="{cx:.1f}" y="{py_hi - 6:.1f}" text-anchor="middle" class="axis">{vals[idx]:.2f} pp</text>')
        lines.append(f'<text x="{cx:.1f}" y="{y1 + 18}" text-anchor="middle" class="axis">{escape(DISPLAY_NAMES.get(m, m))}</text>')
    lines.append(f'<text x="24" y="{(y0 + y1)/2:.1f}" text-anchor="middle" transform="rotate(-90 24 {(y0 + y1)/2:.1f})" class="axis">Abs Dose Gap (percentage points)</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _chart_predicted_vs_observed_07(path: Path, dose07: list[dict]) -> Path:
    W, H = 760, 480
    x0, y0, x1, y1 = 75, 65, 555, 415
    lines = _svg_header(W, H, "Predicted vs. Observed Failure Risk at Untested 7% Dose")
    sub_rows = [r for r in dose07 if r["method"] == "rootzero_active"] or dose07
    mae = float(np.mean([float(r["abs_error_07"]) for r in sub_rows]))
    rmse = float(np.sqrt(np.mean([float(r["sq_error_07"]) for r in sub_rows])))
    cov = float(np.mean([int(r["covered_95"]) for r in sub_rows]))
    lines.append(f'<text x="24" y="46" class="subtitle">ROOTZERO 7% predictions vs. 200-replica ground truth (n={len(sub_rows)}): MAE={mae:.3f}, RMSE={rmse:.3f}, 95% CI cov={cov:.3f}</text>')
    _plot_axes(lines, x0, y0, x1, y1, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for xt in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        px = x0 + xt * (x1 - x0)
        lines.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{y1 + 18}" text-anchor="middle" class="axis">{xt:.1f}</text>')
    lines.append(f'<text x="{(x0 + x1)/2:.1f}" y="{y1 + 38}" text-anchor="middle" class="axis">True Observed Risk at 7% Dose</text>')
    lines.append(f'<text x="22" y="{(y0 + y1)/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {(y0 + y1)/2:.1f})" class="axis">Predicted Risk at 7% Dose</text>')

    # Diagonal y = x
    lines.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y0}" stroke="#0f172a" stroke-width="1.5" stroke-dasharray="6,4"/>')

    seen_fams = []
    for r in sub_rows:
        tx = float(r["true_risk_07"])
        py_val = float(r["predicted_risk_07"])
        fam = r["family"]
        if fam not in seen_fams:
            seen_fams.append(fam)
        px = x0 + tx * (x1 - x0)
        py = y1 - py_val * (y1 - y0)
        col = PALETTE.get(fam, "#1f77b4")
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.0" fill="{col}" opacity="0.78" stroke="#ffffff" stroke-width="0.7"/>')

    ly = 90
    for fam in seen_fams:
        col = PALETTE.get(fam, "#1f77b4")
        lines.append(f'<circle cx="585" cy="{ly}" r="5" fill="{col}"/>')
        lines.append(f'<text x="598" y="{ly + 4}" class="legend">{escape(fam)}</text>')
        ly += 22
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _chart_drift_recovery(path: Path, traj: list[dict], drift_res: list[dict]) -> Path:
    W, H = 820, 520
    x0, x1 = 75, 770
    y0_top, y1_top = 65, 240
    y0_bot, y1_bot = 290, 465
    lines = _svg_header(W, H, "Continuous Adaptation: CUSUM Drift Detection & Posterior Recovery")
    det_rate = float(np.mean([int(r["detected"]) for r in drift_res])) if drift_res else 1.0
    delay = float(np.nanmean([float(r["detection_delay"]) for r in drift_res])) if drift_res else 1.0
    fa = float(np.mean([int(r["false_alarm"]) for r in drift_res])) if drift_res else 0.0
    lines.append(f'<text x="24" y="46" class="subtitle">Sample trace (seed {traj[0]["seed"]}) | Benchmark (n={len(drift_res)}): detect={det_rate:.2f}, delay={delay:.2f} steps, false_alarm={fa:.2f}</text>')

    steps = [int(r["step"]) for r in traj]
    max_s = max(steps)
    cusums = [float(r["cusum"]) for r in traj]
    c_max = max(6.0, float(np.ceil(max(cusums) + 1.0)))

    _plot_axes(lines, x0, y0_top, x1, y1_top, list(np.linspace(0.0, c_max, 5)), y_fmt="{:.1f}", y_min=0.0, y_max=c_max)
    _plot_axes(lines, x0, y0_bot, x1, y1_bot, [0.0, 0.25, 0.5, 0.75, 1.0])

    # Mark regime shift start
    shift_rows = [r for r in traj if r["phase"] == "monitor_post_shift"]
    if shift_rows:
        s_shift = int(shift_rows[0]["step"]) - 0.5
        sx = x0 + (s_shift / max_s) * (x1 - x0)
        lines.append(f'<line x1="{sx:.1f}" y1="{y0_top}" x2="{sx:.1f}" y2="{y1_bot}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>')
        lines.append(f'<text x="{sx + 5:.1f}" y="{y0_top + 14}" class="legend" style="fill:#dc2626">Regime Shift</text>')

    # CUSUM threshold line at 4.5
    ty = y1_top - (4.5 / c_max) * (y1_top - y0_top)
    lines.append(f'<line x1="{x0}" y1="{ty:.1f}" x2="{x1}" y2="{ty:.1f}" stroke="#ea580c" stroke-width="1.2" stroke-dasharray="4,3"/>')
    lines.append(f'<text x="{x1 - 5}" y="{ty - 4:.1f}" text-anchor="end" class="legend" style="fill:#ea580c">Alarm Threshold (4.5)</text>')

    c_pts = [(x0 + (int(r["step"]) / max_s) * (x1 - x0), y1_top - (float(r["cusum"]) / c_max) * (y1_top - y0_top)) for r in traj]
    lines.append('<path d="' + " ".join(f"{'M' if i==0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(c_pts)) + '" fill="none" stroke="#ea580c" stroke-width="2.2"/>')

    pre_pts = [(x0 + (int(r["step"]) / max_s) * (x1 - x0), y1_bot - float(r["p_true_pre"]) * (y1_bot - y0_bot)) for r in traj]
    post_pts = [(x0 + (int(r["step"]) / max_s) * (x1 - x0), y1_bot - float(r["p_true_post"]) * (y1_bot - y0_bot)) for r in traj]
    lines.append('<path d="' + " ".join(f"{'M' if i==0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pre_pts)) + '" fill="none" stroke="#64748b" stroke-width="2.2"/>')
    lines.append('<path d="' + " ".join(f"{'M' if i==0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(post_pts)) + '" fill="none" stroke="#16a34a" stroke-width="2.4"/>')

    for s in range(1, max_s + 1, max(1, max_s // 10)):
        px = x0 + (s / max_s) * (x1 - x0)
        lines.append(f'<text x="{px:.1f}" y="{y1_bot + 18}" text-anchor="middle" class="axis">{s}</text>')
    lines.append(f'<text x="{(x0 + x1)/2:.1f}" y="{y1_bot + 38}" text-anchor="middle" class="axis">Sequential Experiment Step</text>')
    lines.append(f'<text x="22" y="{(y0_top + y1_top)/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {(y0_top + y1_top)/2:.1f})" class="axis">CUSUM Stat</text>')
    lines.append(f'<text x="22" y="{(y0_bot + y1_bot)/2:.1f}" text-anchor="middle" transform="rotate(-90 22 {(y0_bot + y1_bot)/2:.1f})" class="axis">Posterior Prob.</text>')

    lines.append(f'<line x1="590" y1="305" x2="612" y2="305" stroke="#64748b" stroke-width="2.4"/><text x="618" y="309" class="legend">Pre-Drift Truth</text>')
    lines.append(f'<line x1="590" y1="327" x2="612" y2="327" stroke="#16a34a" stroke-width="2.4"/><text x="618" y="331" class="legend">Post-Drift Truth</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
