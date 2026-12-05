"""Read-only benchmark and artifact loaders with graceful missing/NaN/null handling."""
import json
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_V1_DIR = RESULTS_DIR / "v1"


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
