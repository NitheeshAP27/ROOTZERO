"""Public data contract; contains no simulator implementation or hidden truth."""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol
import numpy as np

KNOBS = ("cache", "database", "workers", "logging")
COSTS = (1.0, 1.8, 1.4, 0.7)
KNOB_COST_MAP = dict(zip(KNOBS, COSTS))
COLUMNS = ("tick", "demand", "cache_pressure", "db_pressure", "worker_pressure", "log_pressure", "latency_ms")
SLO_MS = 150.0
MAX_DOSE = 0.30


def validate_joint_doses(doses: Mapping[str, float]) -> dict[str, float]:
    """Validate and canonicalize a multi-control dose mapping within [0, MAX_DOSE]."""
    if not isinstance(doses, Mapping) or len(doses) == 0:
        raise ValueError("Joint intervention requires a non-empty {knob: dose} mapping.")
    clean: dict[str, float] = {}
    for knob, level in doses.items():
        if knob not in KNOB_COST_MAP:
            raise ValueError(f"Unknown control knob '{knob}'; permitted: {KNOBS}")
        val = float(level)
        if not np.isfinite(val) or not (0.0 <= val <= MAX_DOSE + 1e-12):
            raise ValueError(f"Dose for '{knob}' ({level}) outside permitted [0.0, {MAX_DOSE}]")
        clean[str(knob)] = float(min(val, MAX_DOSE))
    return {k: clean[k] for k in KNOBS if k in clean}


def joint_experiment_cost(doses: Mapping[str, float]) -> float:
    """Compute public experimental trial cost for a joint do_joint() call."""
    clean = validate_joint_doses(doses)
    nonzero = [k for k, v in clean.items() if v > 0.0]
    if not nonzero:
        # Sham joint trial charges the minimum cost among specified controls
        return float(min(KNOB_COST_MAP[k] for k in clean))
    return float(round(sum(KNOB_COST_MAP[k] for k in nonzero), 6))


def weighted_operational_cost(doses: Mapping[str, float]) -> float:
    """Weighted operational intervention cost: sum_k cost(k) * (100 * dose_k)."""
    clean = validate_joint_doses(doses)
    return float(round(sum(KNOB_COST_MAP[k] * (100.0 * float(v)) for k, v in clean.items()), 6))


@dataclass(frozen=True)
class Observation:
    columns: tuple[str, ...]
    telemetry: np.ndarray
    events: tuple[dict, ...]
    knobs: tuple[str, ...] = KNOBS
    costs: tuple[float, ...] = COSTS


@dataclass(frozen=True)
class Trial:
    knob: str
    level: float
    cost: float
    control_latency: np.ndarray
    treated_latency: np.ndarray
    control_metrics: np.ndarray
    treated_metrics: np.ndarray

    @property
    def benefit(self):
        return self.control_latency - self.treated_latency

    @property
    def treated_failures(self):
        return self.treated_latency > SLO_MS


@dataclass(frozen=True)
class JointTrial:
    doses: dict[str, float]
    cost: float
    control_latency: np.ndarray
    treated_latency: np.ndarray
    control_metrics: np.ndarray
    treated_metrics: np.ndarray

    @property
    def benefit(self):
        return self.control_latency - self.treated_latency

    @property
    def treated_failures(self):
        return self.treated_latency > SLO_MS

    @property
    def total_dose(self) -> float:
        return float(sum(self.doses.values()))

    @property
    def active_knobs(self) -> tuple[str, ...]:
        return tuple(k for k in KNOBS if self.doses.get(k, 0.0) > 0.0)


class Environment(Protocol):
    def observe(self) -> Observation: ...
    def do(self, knob: str, level: float) -> Trial: ...
