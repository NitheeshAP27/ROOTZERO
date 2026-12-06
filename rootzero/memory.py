"""Persistent local causal knowledge store, compatibility retrieval, and reuse math.

Stores only publicly observable system context, intervention descriptors,
experimentally measured effects, sufficient statistics, uncertainty, provenance,
cost, and validation status in a local SQLite database. Never stores or reads
hidden simulator truth, weights, generator families, or evaluator-only seeds.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import numpy as np
from scipy.special import logsumexp

from .contracts import COSTS, KNOBS, KNOB_COST_MAP, MAX_DOSE, SLO_MS, Observation

MEMORY_SCHEMA_VERSION = "8.2.0"
CAUSAL_MODEL_VERSION = "rootzero_bayes_conjugate_v1"
DEFAULT_MEMORY_DB_PATH = Path(".rootzero_memory.sqlite")

_FORBIDDEN_TRUTH_KEYS = frozenset({
    "_weights",
    "weights",
    "active_truth",
    "truth",
    "family",
    "sim_family",
    "simulator_seed",
    "evaluation_only",
    "_active",
    "_regime",
})


def _assert_no_hidden_truth(obj: object, path: str = "root") -> None:
    """Recursively reject forbidden evaluator/simulator ground-truth keys."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if ks in _FORBIDDEN_TRUTH_KEYS:
                raise ValueError(f"Refusing to persist hidden ground-truth key '{ks}' at {path}.{ks}")
            _assert_no_hidden_truth(v, f"{path}.{ks}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_hidden_truth(item, f"{path}[{idx}]")


def extract_telemetry_context(
    observation: Observation,
    *,
    system_profile: str | None = None,
) -> dict:
    """Extract strictly public, non-truth telemetry descriptors from an Observation."""
    data = np.asarray(observation.telemetry, dtype=float)
    demand = data[:, 1]
    pressures = data[:, 2:6]
    latency = data[:, 6]
    mean_p = np.mean(pressures, axis=0)
    p_sum = float(np.sum(mean_p))
    p_ratios = (mean_p / p_sum).tolist() if p_sum > 1e-9 else [0.25, 0.25, 0.25, 0.25]
    pressures_identical = bool(np.allclose(pressures, pressures[:, :1], atol=1e-12, rtol=1e-12))
    ctx = {
        "ticks": int(len(data)),
        "mean_demand": float(np.mean(demand)),
        "std_demand": float(np.std(demand, ddof=1)) if len(demand) > 1 else 0.0,
        "mean_latency_ms": float(np.mean(latency)),
        "std_latency_ms": float(np.std(latency, ddof=1)) if len(latency) > 1 else 0.0,
        "tick_failure_rate": float(np.mean(latency > SLO_MS)),
        "pressures_identical": pressures_identical,
        "mean_pressures": dict(zip(KNOBS, mean_p.tolist())),
        "pressure_ratios": dict(zip(KNOBS, p_ratios)),
        "event_count": int(len(observation.events)),
    }
    if system_profile is not None:
        ctx["system_profile"] = str(system_profile)
    return ctx


def compute_context_similarity(ctx_a: Mapping, ctx_b: Mapping) -> tuple[float, dict]:
    """Compare two public telemetry contexts; returns similarity in [0, 1] and diagnostics."""
    d_scale = max(float(ctx_a.get("std_demand", 15.0)), float(ctx_b.get("std_demand", 15.0)), 18.0)
    # Within-episode latency SD plus inter-episode intercept variation (~13 ms)
    l_scale = max(float(ctx_a.get("std_latency_ms", 20.0)), float(ctx_b.get("std_latency_ms", 20.0)), 28.0)
    d_diff = abs(float(ctx_a.get("mean_demand", 0.0)) - float(ctx_b.get("mean_demand", 0.0))) / d_scale
    l_diff = abs(float(ctx_a.get("mean_latency_ms", 0.0)) - float(ctx_b.get("mean_latency_ms", 0.0))) / l_scale
    f_diff = abs(float(ctx_a.get("tick_failure_rate", 0.0)) - float(ctx_b.get("tick_failure_rate", 0.0)))

    r_a = ctx_a.get("pressure_ratios", {})
    r_b = ctx_b.get("pressure_ratios", {})
    p_diff = 0.5 * sum(abs(float(r_a.get(k, 0.25)) - float(r_b.get(k, 0.25))) for k in KNOBS)

    ident_mismatch = bool(ctx_a.get("pressures_identical", False)) != bool(ctx_b.get("pressures_identical", False))
    ident_pen = 0.50 if ident_mismatch else 0.0

    # Notice: identical twin pairs yield exact same ctx -> similarity == 1.0 for both Twin A and Twin B.
    dist = 0.40 * d_diff + 0.30 * l_diff + 0.25 * f_diff + 1.6 * p_diff + ident_pen
    similarity = float(np.clip(np.exp(-dist), 0.0, 1.0))
    return similarity, {
        "demand_z_diff": round(float(d_diff), 4),
        "latency_z_diff": round(float(l_diff), 4),
        "failure_rate_diff": round(float(f_diff), 4),
        "pressure_ratio_l1": round(float(p_diff), 4),
        "pressures_identical_mismatch": ident_mismatch,
    }


def make_evidence_id(
    *,
    episode_id: str,
    record_kind: str,
    step_index: int,
    control_id: str,
    doses: Mapping[str, float],
    n_replicas: int,
    mean_benefit_ms: float,
    standard_error_ms: float,
    observed_failure_rate: float,
    validation_status: str,
) -> str:
    """Deterministic fingerprint for deduplicating historical experimental evidence."""
    payload = {
        "episode_id": str(episode_id),
        "record_kind": str(record_kind),
        "step_index": int(step_index),
        "control_id": str(control_id),
        "doses": {k: round(float(v), 6) for k, v in sorted(doses.items())},
        "n_replicas": int(n_replicas),
        "mean_benefit_ms": round(float(mean_benefit_ms), 8),
        "standard_error_ms": round(float(standard_error_ms), 8),
        "observed_failure_rate": round(float(observed_failure_rate), 8),
        "validation_status": str(validation_status),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]
    return f"ev_{digest}"


@dataclass(frozen=True)
class RetrievalPolicy:
    min_similarity: float = 0.42
    min_trust_weight: float = 0.15
    max_age_sec: float = 30.0 * 86400.0
    age_half_life_sec: float = 7.0 * 86400.0
    base_discount: float = 0.65
    max_effective_weight_per_knob: float = 1.15
    max_prior_probability: float = 0.76


class CausalMemoryStore:
    """SQLite-backed local persistent causal memory store (CPU-only, zero external deps)."""

    def __init__(self, db_path: str | Path = DEFAULT_MEMORY_DB_PATH):
        self.db_path = str(db_path)
        self._mem_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._mem_conn = sqlite3.connect(":memory:")
            self._mem_conn.row_factory = sqlite3.Row
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self):
        if self._mem_conn is not None:
            with self._mem_conn:
                yield self._mem_conn
        else:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evidence_records (
                    evidence_id TEXT PRIMARY KEY,
                    episode_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    schema_version TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    knobs_signature TEXT NOT NULL,
                    costs_signature TEXT NOT NULL,
                    units_signature TEXT NOT NULL,
                    telemetry_context_json TEXT NOT NULL,
                    record_kind TEXT NOT NULL,
                    control_id TEXT NOT NULL,
                    doses_json TEXT NOT NULL,
                    dose REAL NOT NULL,
                    n_replicas INTEGER NOT NULL,
                    mean_benefit_ms REAL NOT NULL,
                    standard_error_ms REAL NOT NULL,
                    control_mean_latency_ms REAL NOT NULL,
                    treated_mean_latency_ms REAL NOT NULL,
                    observed_failure_rate REAL NOT NULL,
                    paired_risk_reduction REAL,
                    paired_risk_reduction_lcb_95 REAL,
                    experimental_cost REAL NOT NULL,
                    validation_status TEXT NOT NULL,
                    precision_contrib REAL NOT NULL,
                    suff_stat_info_json TEXT NOT NULL,
                    trust_weight REAL NOT NULL DEFAULT 1.0,
                    status TEXT NOT NULL DEFAULT 'active',
                    conflict_count INTEGER NOT NULL DEFAULT 0,
                    last_status_reason TEXT DEFAULT '',
                    provenance_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_evidence_control_status ON evidence_records(control_id, status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_evidence_episode ON evidence_records(episode_id)"
            )

    def count_records(self, *, status: str | None = None) -> int:
        with self._connect() as conn:
            if status is None:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM evidence_records").fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM evidence_records WHERE status = ?",
                    (str(status),),
                ).fetchone()
            return int(row["cnt"]) if row else 0

    def clear(self) -> int:
        """Delete all stored experimental knowledge records from the local store."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM evidence_records")
            return int(cur.rowcount or 0)

    def _row_to_dict(self, row: sqlite3.Row) -> dict:
        d = dict(row)
        d["knobs_signature"] = json.loads(d.pop("knobs_signature"))
        d["costs_signature"] = json.loads(d.pop("costs_signature"))
        d["units_signature"] = json.loads(d.pop("units_signature"))
        d["telemetry_context"] = json.loads(d.pop("telemetry_context_json"))
        d["doses"] = json.loads(d.pop("doses_json"))
        d["suff_stat_info"] = json.loads(d.pop("suff_stat_info_json"))
        d["provenance"] = json.loads(d.pop("provenance_json"))
        return d

    def list_records(self, *, limit: int = 200, status: str | None = None) -> list[dict]:
        with self._connect() as conn:
            if status is None:
                rows = conn.execute(
                    "SELECT * FROM evidence_records ORDER BY created_at DESC, rowid DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM evidence_records WHERE status = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                    (str(status), int(limit)),
                ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def store_record(
        self,
        *,
        episode_id: str,
        telemetry_context: Mapping,
        record_kind: str,
        control_id: str,
        doses: Mapping[str, float],
        n_replicas: int,
        mean_benefit_ms: float,
        standard_error_ms: float,
        control_mean_latency_ms: float,
        treated_mean_latency_ms: float,
        observed_failure_rate: float,
        experimental_cost: float,
        validation_status: str,
        paired_risk_reduction: float | None = None,
        paired_risk_reduction_lcb_95: float | None = None,
        step_index: int = 0,
        knobs: tuple[str, ...] = KNOBS,
        costs: tuple[float, ...] = COSTS,
        units_signature: Mapping | None = None,
        schema_version: str = MEMORY_SCHEMA_VERSION,
        model_version: str = CAUSAL_MODEL_VERSION,
        created_at: float | None = None,
        trust_weight: float = 1.0,
        status: str = "active",
        provenance: Mapping | None = None,
        evidence_id: str | None = None,
    ) -> tuple[str, bool]:
        """Insert one public evidence record idempotently. Returns (evidence_id, inserted)."""
        ctx_dict = dict(telemetry_context)
        prov_dict = dict(provenance or {})
        _assert_no_hidden_truth(ctx_dict, "telemetry_context")
        _assert_no_hidden_truth(prov_dict, "provenance")
        prov_dict.setdefault("schema_version", str(schema_version))
        prov_dict.setdefault("model_version", str(model_version))
        prov_dict.setdefault("episode_id", str(episode_id))

        clean_doses = {str(k): float(v) for k, v in doses.items()}
        total_dose = float(sum(clean_doses.values()))
        units = dict(units_signature or {"slo_ms": float(SLO_MS), "max_dose": float(MAX_DOSE), "dose_scale": 0.20})

        ev_id = evidence_id or make_evidence_id(
            episode_id=episode_id,
            record_kind=record_kind,
            step_index=step_index,
            control_id=control_id,
            doses=clean_doses,
            n_replicas=n_replicas,
            mean_benefit_ms=mean_benefit_ms,
            standard_error_ms=standard_error_ms,
            observed_failure_rate=observed_failure_rate,
            validation_status=validation_status,
        )

        # Sufficient statistics contribution in the canonical single-knob conjugate model
        info_vec = [0.0] * len(KNOBS)
        prec_scalar = 0.0
        se_eff = max(float(standard_error_ms), 1.0)
        if len(clean_doses) == 1:
            k_single, d_single = next(iter(clean_doses.items()))
            if k_single in KNOBS and d_single > 0.0:
                x_val = float(d_single) / 0.20
                prec_scalar = float((x_val * x_val) / (se_eff * se_eff))
                info_vec[KNOBS.index(k_single)] = float((x_val * float(mean_benefit_ms)) / (se_eff * se_eff))

        ts = float(time.time() if created_at is None else created_at)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO evidence_records (
                    evidence_id, episode_id, created_at, schema_version, model_version,
                    knobs_signature, costs_signature, units_signature, telemetry_context_json,
                    record_kind, control_id, doses_json, dose, n_replicas,
                    mean_benefit_ms, standard_error_ms, control_mean_latency_ms,
                    treated_mean_latency_ms, observed_failure_rate,
                    paired_risk_reduction, paired_risk_reduction_lcb_95,
                    experimental_cost, validation_status, precision_contrib,
                    suff_stat_info_json, trust_weight, status, conflict_count,
                    last_status_reason, provenance_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '', ?)
                """,
                (
                    ev_id,
                    str(episode_id),
                    ts,
                    str(schema_version),
                    str(model_version),
                    json.dumps(list(knobs)),
                    json.dumps([float(c) for c in costs]),
                    json.dumps(units, sort_keys=True),
                    json.dumps(ctx_dict, sort_keys=True),
                    str(record_kind),
                    str(control_id),
                    json.dumps(clean_doses, sort_keys=True),
                    total_dose,
                    int(n_replicas),
                    float(mean_benefit_ms),
                    float(standard_error_ms),
                    float(control_mean_latency_ms),
                    float(treated_mean_latency_ms),
                    float(observed_failure_rate),
                    None if paired_risk_reduction is None else float(paired_risk_reduction),
                    None if paired_risk_reduction_lcb_95 is None else float(paired_risk_reduction_lcb_95),
                    float(experimental_cost),
                    str(validation_status),
                    float(prec_scalar),
                    json.dumps(info_vec),
                    float(np.clip(trust_weight, 0.0, 1.0)),
                    str(status),
                    json.dumps(prov_dict, sort_keys=True),
                ),
            )
            inserted = bool(cur.rowcount and cur.rowcount > 0)
        return ev_id, inserted

    def store_ledger(
        self,
        ledger: Mapping,
        observation: Observation,
        *,
        episode_id: str,
        system_profile: str | None = None,
        created_at: float | None = None,
        provenance: Mapping | None = None,
    ) -> dict:
        """Persist fresh experimental discovery/dose/validation outcomes from an Evidence Ledger.

        Historical reused pseudo-counts are never stored as fresh observations.
        """
        ctx = extract_telemetry_context(observation, system_profile=system_profile)
        meta = ledger.get("metadata", {})
        opt = ledger.get("optimization", {})
        eff = ledger.get("intervention_effectiveness", {})
        disc = ledger.get("discovery", {})
        dr_map = ledger.get("dose_response", {})
        reused_ids = list((ledger.get("memory_reuse") or {}).get("accepted_evidence_ids", []))
        ts = float(time.time() if created_at is None else created_at)

        inserted_ids: list[str] = []
        deduplicated_count = 0

        # Build lookup for per-(knob, dose) paired reduction from observed dose_response outcomes
        obs_prr_lookup: dict[tuple[str, float], float] = {}
        for k, dr in dr_map.items():
            for o in dr.get("observed_outcomes", []):
                if o.get("dose") is not None and o.get("paired_risk_reduction") is not None:
                    obs_prr_lookup[(str(k), round(float(o["dose"]), 4))] = float(o["paired_risk_reduction"])

        disc_status_tag = (
            "discovery_supported" if disc.get("status") == "hypothesis_supported" else "exploration_trial"
        )

        for ev in ledger.get("timeline", []):
            if "mean_benefit_ms" not in ev or ev.get("cost") is None:
                continue
            stage = str(ev.get("stage", "exploration"))
            if isinstance(ev.get("doses"), dict):
                doses_map = {str(k): float(v) for k, v in ev["doses"].items()}
                ctrl_id = "+".join(sorted(k for k, v in doses_map.items() if v > 0) or list(doses_map.keys()))
                rec_kind = "joint_trial"
            else:
                k_name = str(ev.get("knob"))
                dose_val = float(ev.get("dose", 0.0))
                doses_map = {k_name: dose_val}
                ctrl_id = k_name
                rec_kind = "discovery_trial" if stage == "discovery" else "dose_trial"

            n_rep = int(ev.get("n", 24))
            se_ms = float(ev.get("standard_error_ms") or max(float(ev.get("std_latency_ms", 6.0)), 3.0))
            prr = None
            if len(doses_map) == 1:
                k_s, d_s = next(iter(doses_map.items()))
                prr = obs_prr_lookup.get((k_s, round(d_s, 4)))

            val_tag = disc_status_tag if stage == "discovery" else "exploration_probe"
            if stage == "final_validation":
                val_tag = "validation_trial"

            ev_prov = {
                "source_stage": stage,
                "discovery_status": str(disc.get("status", "uncertain")),
                "parent_reused_ids": reused_ids,
                **dict(provenance or {}),
            }
            ev_id, ins = self.store_record(
                episode_id=episode_id,
                telemetry_context=ctx,
                record_kind=rec_kind,
                control_id=ctrl_id,
                doses=doses_map,
                n_replicas=n_rep,
                mean_benefit_ms=float(ev["mean_benefit_ms"]),
                standard_error_ms=se_ms,
                control_mean_latency_ms=float(ev.get("control_mean_latency_ms", ctx["mean_latency_ms"])),
                treated_mean_latency_ms=float(ev.get("treated_mean_latency_ms", ctx["mean_latency_ms"])),
                observed_failure_rate=float(ev.get("observed_failure_rate", 0.0)),
                paired_risk_reduction=prr,
                experimental_cost=float(ev["cost"]),
                validation_status=val_tag,
                step_index=int(ev.get("step_index", 0)),
                knobs=tuple(meta.get("knobs", KNOBS)),
                costs=tuple(float((meta.get("costs") or {}).get(k, KNOB_COST_MAP[k])) for k in meta.get("knobs", KNOBS)),
                created_at=ts,
                trust_weight=1.0,
                status="active",
                provenance=ev_prov,
            )
            if ins:
                inserted_ids.append(ev_id)
            else:
                deduplicated_count += 1

        # Store locked independent validation summary record when executed
        val_records = opt.get("independent_validation", [])
        if val_records:
            lv = val_records[-1]
            doses_map = (
                {str(k): float(v) for k, v in lv["doses"].items()}
                if isinstance(lv.get("doses"), dict)
                else {str(lv["knob"]): float(lv["dose"])}
            )
            ctrl_id = "+".join(sorted(k for k, v in doses_map.items() if v > 0) or list(doses_map.keys()))
            passed = bool(lv.get("passed_locked_validation", False))
            intended = str(lv.get("intended_category", "ABSTAIN")).lower()
            v_status = f"validated_{intended}" if passed else f"failed_validation_{intended}"
            n_val = int(lv.get("n", 48))
            p_obs = float(lv.get("observed_failure_rate", 0.0))
            se_est = max(2.0, float(np.sqrt(max(p_obs * (1.0 - p_obs), 1e-4) / max(n_val, 1)) * 30.0))
            ev_id, ins = self.store_record(
                episode_id=episode_id,
                telemetry_context=ctx,
                record_kind="validation_outcome",
                control_id=ctrl_id,
                doses=doses_map,
                n_replicas=n_val,
                mean_benefit_ms=float(lv.get("observed_benefit_ms", lv.get("observed_mean_benefit_ms", 0.0))),
                standard_error_ms=se_est,
                control_mean_latency_ms=float(lv.get("observed_control_mean_latency_ms", ctx["mean_latency_ms"])),
                treated_mean_latency_ms=float(lv.get("observed_treated_mean_latency_ms", ctx["mean_latency_ms"])),
                observed_failure_rate=p_obs,
                paired_risk_reduction=float(lv.get("paired_risk_reduction", 0.0)),
                paired_risk_reduction_lcb_95=float(lv.get("paired_risk_reduction_lcb_95", 0.0)),
                experimental_cost=float(lv.get("cost", 0.0)),
                validation_status=v_status,
                step_index=len(ledger.get("timeline", [])) + 1,
                knobs=tuple(meta.get("knobs", KNOBS)),
                costs=tuple(float((meta.get("costs") or {}).get(k, KNOB_COST_MAP[k])) for k in meta.get("knobs", KNOBS)),
                created_at=ts,
                trust_weight=1.0 if passed else 0.75,
                status="active",
                provenance={
                    "source_stage": "final_validation",
                    "decision_category": str(eff.get("decision_category", "ABSTAIN")),
                    "passed_locked_validation": passed,
                    "parent_reused_ids": reused_ids,
                    **dict(provenance or {}),
                },
            )
            if ins:
                inserted_ids.append(ev_id)
            else:
                deduplicated_count += 1

        return {
            "episode_id": str(episode_id),
            "inserted_count": len(inserted_ids),
            "inserted_ids": inserted_ids,
            "deduplicated_count": deduplicated_count,
        }

    def mark_evidence_status(
        self,
        evidence_ids: list[str] | set[str] | tuple[str, ...],
        *,
        new_status: str,
        trust_multiplier: float = 0.25,
        reason: str = "",
        increment_conflict: bool = True,
    ) -> int:
        """Discount trust and update status without deleting/overwriting raw historical effects."""
        ids = [str(eid) for eid in evidence_ids if eid]
        if not ids:
            return 0
        mult = float(np.clip(trust_multiplier, 0.0, 1.0))
        inc = 1 if increment_conflict else 0
        updated = 0
        with self._connect() as conn:
            for eid in ids:
                cur = conn.execute(
                    """
                    UPDATE evidence_records
                    SET trust_weight = MAX(0.0, MIN(1.0, trust_weight * ?)),
                        status = ?,
                        conflict_count = conflict_count + ?,
                        last_status_reason = ?
                    WHERE evidence_id = ?
                    """,
                    (mult, str(new_status), inc, str(reason), eid),
                )
                updated += int(cur.rowcount or 0)
        return updated

    def retrieve(
        self,
        observation: Observation,
        *,
        current_episode_id: str | None = None,
        system_profile: str | None = None,
        exclude_evidence_ids: set[str] | frozenset[str] | None = None,
        policy: RetrievalPolicy | None = None,
        now_ts: float | None = None,
    ) -> dict:
        """Retrieve and filter compatible public evidence records for `observation`."""
        pol = policy or RetrievalPolicy()
        now = float(time.time() if now_ts is None else now_ts)
        cur_ctx = extract_telemetry_context(observation, system_profile=system_profile)
        cur_knobs = list(observation.knobs)
        cur_costs = [float(c) for c in observation.costs]
        cur_units = {"slo_ms": float(SLO_MS), "max_dose": float(MAX_DOSE), "dose_scale": 0.20}
        excluded = set(exclude_evidence_ids or ())

        all_rows = self.list_records(limit=500, status=None)
        accepted: list[dict] = []
        rejected: list[dict] = []
        rejected_counts: dict[str, int] = {}

        def _reject(rec: dict, reason: str, similarity: float | None = None, age_sec: float | None = None) -> None:
            rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
            rejected.append({
                "evidence_id": rec["evidence_id"],
                "episode_id": rec["episode_id"],
                "control_id": rec["control_id"],
                "dose": rec["dose"],
                "record_kind": rec["record_kind"],
                "reason": reason,
                "status": rec["status"],
                "trust_weight": rec["trust_weight"],
                "similarity": similarity,
                "age_sec": age_sec,
            })

        for rec in all_rows:
            age_sec = max(0.0, now - float(rec["created_at"]))
            if rec["evidence_id"] in excluded:
                _reject(rec, "already_consumed_anti_double_count", age_sec=age_sec)
                continue
            if current_episode_id is not None and str(rec["episode_id"]) == str(current_episode_id):
                _reject(rec, "same_episode_excluded", age_sec=age_sec)
                continue
            if rec["schema_version"] != MEMORY_SCHEMA_VERSION:
                _reject(rec, "incompatible_schema_version", age_sec=age_sec)
                continue
            if rec["model_version"] != CAUSAL_MODEL_VERSION:
                _reject(rec, "incompatible_model_version", age_sec=age_sec)
                continue
            if list(rec["knobs_signature"]) != cur_knobs or not np.allclose(rec["costs_signature"], cur_costs, atol=1e-6):
                _reject(rec, "incompatible_controls_or_costs", age_sec=age_sec)
                continue
            rec_u = rec["units_signature"]
            if (
                abs(float(rec_u.get("slo_ms", -1.0)) - cur_units["slo_ms"]) > 1e-6
                or abs(float(rec_u.get("max_dose", -1.0)) - cur_units["max_dose"]) > 1e-6
            ):
                _reject(rec, "incompatible_measurement_units", age_sec=age_sec)
                continue

            rec_prof = rec["telemetry_context"].get("system_profile")
            cur_prof = cur_ctx.get("system_profile")
            if rec_prof is not None and cur_prof is not None and str(rec_prof) != str(cur_prof):
                _reject(rec, "incompatible_system_profile", age_sec=age_sec)
                continue

            sim, sim_diag = compute_context_similarity(cur_ctx, rec["telemetry_context"])
            if sim < pol.min_similarity:
                _reject(rec, "telemetry_context_mismatch", similarity=sim, age_sec=age_sec)
                continue
            if rec["status"] == "stale":
                _reject(rec, "rejected_stale_evidence", similarity=sim, age_sec=age_sec)
                continue
            if float(rec["trust_weight"]) < pol.min_trust_weight:
                _reject(rec, "rejected_low_trust", similarity=sim, age_sec=age_sec)
                continue
            if age_sec > pol.max_age_sec:
                _reject(rec, "expired_age_stale", similarity=sim, age_sec=age_sec)
                continue

            age_decay = float(np.exp(-age_sec / max(pol.age_half_life_sec, 1.0)))
            status_factor = 0.35 if rec["status"] == "context_dependent" else 1.0
            val_bonus = 1.15 if str(rec["validation_status"]).startswith("validated_") else 1.0
            alpha = float(
                pol.base_discount
                * float(rec["trust_weight"])
                * sim
                * age_decay
                * status_factor
                * val_bonus
            )
            if alpha < 0.02:
                _reject(rec, "discounted_below_threshold", similarity=sim, age_sec=age_sec)
                continue

            rec_out = dict(rec)
            rec_out.update({
                "similarity": round(sim, 4),
                "similarity_diagnostics": sim_diag,
                "age_sec": round(age_sec, 2),
                "age_decay": round(age_decay, 4),
                "discount_alpha": round(alpha, 4),
            })
            accepted.append(rec_out)

        return {
            "total_records_in_store": len(all_rows),
            "retrieved_count": len(all_rows),
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
            "rejected_reasons": rejected_counts,
            "current_telemetry_context": cur_ctx,
            "accepted_records": accepted,
            "rejected_records": rejected,
        }


def build_memory_prior(
    *,
    retrieval_report: dict,
    base_prior_logw: np.ndarray,
    masks: np.ndarray,
    prior_sd: float,
    policy: RetrievalPolicy | None = None,
) -> dict:
    """Construct a conservative, normalized, anti-double-counted Bayesian initialization from retrieved evidence."""
    pol = policy or RetrievalPolicy()
    accepted = list(retrieval_report.get("accepted_records", []))
    base_lw = np.asarray(base_prior_logw, dtype=float)
    base_lw = base_lw - logsumexp(base_lw)

    prior_prec_scalar = 1.0 / (float(prior_sd) ** 2)
    zero_prec = np.repeat((np.eye(len(KNOBS)) * prior_prec_scalar)[None, :, :], len(masks), axis=0)
    zero_info = np.zeros((len(masks), len(KNOBS)), dtype=float)

    # Filter single-control trial/discovery evidence (joint evidence forms optimization hints separately)
    single_records = [
        r for r in accepted
        if r.get("record_kind") in ("discovery_trial", "dose_trial")
        and len(r.get("doses", {})) == 1
        and float(r.get("dose", 0.0)) > 0.0
        and r.get("control_id") in KNOBS
    ]

    if not single_records:
        # Still extract any validated single or joint dose hints if available
        dose_hints = _extract_dose_hints(accepted)
        return {
            "applied": False,
            "prior_logw": base_lw.copy(),
            "delta_precision": np.zeros_like(zero_prec),
            "delta_information": zero_info.copy(),
            "used_evidence_ids": [],
            "knob_expectations": {},
            "dose_hints": dose_hints,
            "max_prior_probability": float(np.max(np.exp(base_lw))),
        }

    # Cap total effective historical weight per knob to prevent runaway confidence from repeated logs
    by_knob: dict[str, list[dict]] = {k: [] for k in KNOBS}
    for r in single_records:
        by_knob[str(r["control_id"])].append(r)

    scaled_records: list[tuple[dict, float]] = []
    knob_expectations: dict[str, dict] = {}
    used_ids: list[str] = []

    for k, recs in by_knob.items():
        if not recs:
            continue
        raw_alphas = [float(r["discount_alpha"]) for r in recs]
        total_alpha = float(sum(raw_alphas))
        cap_scale = min(1.0, pol.max_effective_weight_per_knob / max(total_alpha, 1e-12))
        w_sum = 0.0
        ben_num = 0.0
        se_num = 0.0
        for r, a in zip(recs, raw_alphas):
            eff_w = a * cap_scale
            if eff_w <= 1e-6:
                continue
            scaled_records.append((r, eff_w))
            used_ids.append(r["evidence_id"])
            x_k = float(r["dose"]) / 0.20
            norm_ben = float(r["mean_benefit_ms"]) / max(x_k, 0.25)
            norm_se = float(r["standard_error_ms"]) / max(x_k, 0.25)
            w_sum += eff_w
            ben_num += eff_w * norm_ben
            se_num += eff_w * (norm_se ** 2)
        if w_sum > 0.0:
            knob_expectations[k] = {
                "expected_benefit_20pct_ms": round(float(ben_num / w_sum), 3),
                "effective_weight": round(float(w_sum), 4),
                "pooled_se_ms": round(float(np.sqrt(se_num / w_sum)), 3),
                "n_records": len(recs),
            }

    if not scaled_records:
        return {
            "applied": False,
            "prior_logw": base_lw.copy(),
            "delta_precision": np.zeros_like(zero_prec),
            "delta_information": zero_info.copy(),
            "used_evidence_ids": [],
            "knob_expectations": {},
            "dose_hints": _extract_dose_hints(accepted),
            "max_prior_probability": float(np.max(np.exp(base_lw))),
        }

    # Accumulate tempered conjugate regression sufficient statistics
    delta_prec = np.zeros_like(zero_prec)
    delta_info = np.zeros_like(zero_info)
    for r, eff_w in scaled_records:
        k_idx = KNOBS.index(str(r["control_id"]))
        x_val = float(r["dose"]) / 0.20
        se_val = max(float(r["standard_error_ms"]), 3.0)
        y_val = float(r["mean_benefit_ms"])
        x = np.zeros(len(KNOBS), dtype=float)
        x[k_idx] = x_val
        xh = masks * x  # (16, 4)
        delta_prec += eff_w * np.einsum("hi,hj->hij", xh, xh) / (se_val ** 2)
        delta_info += eff_w * xh * y_val / (se_val ** 2)

    # Exact tempered conjugate marginal log-likelihood relative to base_lw
    _, logdet0 = np.linalg.slogdet(np.eye(len(KNOBS)) * prior_prec_scalar)
    prec_tot = zero_prec + delta_prec
    v_tot = np.linalg.inv(prec_tot)
    m_tot = np.einsum("hij,hj->hi", v_tot, delta_info)
    lw_raw = np.empty(len(masks), dtype=float)
    for h in range(len(masks)):
        _, logdet_h = np.linalg.slogdet(prec_tot[h])
        quad = float(delta_info[h] @ m_tot[h])
        lw_raw[h] = base_lw[h] + 0.5 * (logdet0 - logdet_h + quad)
    lw_raw = lw_raw - logsumexp(lw_raw)

    # Enforce strict probability ceiling (< posterior_threshold = 0.90) so fresh confirmation is ALWAYS required
    max_p_cap = float(min(pol.max_prior_probability, 0.80))
    diff_lw = lw_raw - base_lw
    if float(np.max(np.exp(lw_raw))) <= max_p_cap:
        gamma = 1.0
        lw_capped = lw_raw
    else:
        lo, hi = 0.0, 1.0
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            cand = base_lw + mid * diff_lw
            cand = cand - logsumexp(cand)
            if float(np.max(np.exp(cand))) <= max_p_cap:
                lo = mid
            else:
                hi = mid
        gamma = float(lo)
        lw_capped = base_lw + gamma * diff_lw
        lw_capped = lw_capped - logsumexp(lw_capped)

    # Add a small safety floor onto non-active alternatives & empty so fresh confirmation stays informative
    p_empty_anchor = np.zeros_like(base_lw)
    p_empty_anchor[0] = 1.0  # index 0 is empty mask (False, False, False, False)
    p_mix = 0.91 * np.exp(lw_capped) + 0.05 * np.exp(base_lw) + 0.04 * p_empty_anchor
    p_mix = p_mix / np.sum(p_mix)
    lw_final = np.log(np.maximum(p_mix, 1e-12))
    lw_final = lw_final - logsumexp(lw_final)

    # Scale parameter sufficient statistics mildly (0.20x) so parameter covariance stays broad enough
    # for strong Occam discrimination on fresh confirmatory tests while guiding predictive EIG.
    return {
        "applied": True,
        "prior_logw": lw_final,
        "delta_precision": 0.20 * delta_prec,
        "delta_information": 0.20 * delta_info,
        "temperature_gamma": round(float(gamma), 4),
        "used_evidence_ids": sorted(set(used_ids)),
        "knob_expectations": knob_expectations,
        "dose_hints": _extract_dose_hints(accepted),
        "max_prior_probability": float(np.max(np.exp(lw_final))),
    }


def _extract_dose_hints(accepted_records: list[dict]) -> dict[str, dict]:
    """Summarize validated or compatible dose-response outcomes per control knob as advisory hints."""
    hints: dict[str, dict] = {}
    for r in accepted_records:
        doses = r.get("doses", {})
        if len(doses) != 1:
            continue
        k = str(next(iter(doses.keys())))
        d = float(next(iter(doses.values())))
        vs = str(r.get("validation_status", ""))
        is_validated = vs.startswith("validated_")
        if not is_validated and r.get("record_kind") != "dose_trial":
            continue
        cur = hints.get(k)
        cand = {
            "evidence_id": r["evidence_id"],
            "dose": d,
            "validation_status": vs,
            "is_validated": is_validated,
            "observed_failure_rate": float(r.get("observed_failure_rate", 1.0)),
            "paired_risk_reduction": r.get("paired_risk_reduction"),
            "mean_benefit_ms": float(r.get("mean_benefit_ms", 0.0)),
            "trust_weight": float(r.get("trust_weight", 1.0)),
            "similarity": float(r.get("similarity", 1.0)),
        }
        # Prefer validated PREVENT > validated MITIGATE > exploratory probe
        rank_new = (2 if vs == "validated_prevent" else (1 if is_validated else 0), cand["trust_weight"] * cand["similarity"])
        rank_cur = (-1, -1.0) if cur is None else (
            2 if cur["validation_status"] == "validated_prevent" else (1 if cur["is_validated"] else 0),
            cur["trust_weight"] * cur["similarity"],
        )
        if rank_new > rank_cur:
            hints[k] = cand
    return hints
