"""Public data contract; contains no simulator implementation or hidden truth."""
from dataclasses import dataclass
from typing import Protocol
import numpy as np

KNOBS = ("cache", "database", "workers", "logging")
COSTS = (1.0, 1.8, 1.4, 0.7)
COLUMNS = ("tick", "demand", "cache_pressure", "db_pressure", "worker_pressure", "log_pressure", "latency_ms")
SLO_MS = 150.0
MAX_DOSE = 0.30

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

class Environment(Protocol):
    def observe(self) -> Observation: ...
    def do(self, knob: str, level: float) -> Trial: ...
