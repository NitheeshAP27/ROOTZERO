"""Synthetic cloud mechanisms. Imported only by evaluator / UI adapter."""
from collections.abc import Mapping
from dataclasses import dataclass
import numpy as np
from rootzero.contracts import (
    COSTS,
    COLUMNS,
    KNOBS,
    MAX_DOSE,
    JointTrial,
    Observation,
    Trial,
    joint_experiment_cost,
    validate_joint_doses,
)

@dataclass(frozen=True)
class Truth:
    family: str
    active: tuple[str, ...]
    seed: int

class Sandbox:
    def __init__(self, seed, family, active, weights, *, replicas=24, ticks=40):
        self._seed = int(seed)
        self._family = family
        self._weights = np.asarray(weights, dtype=float)
        self._active = tuple(active)
        self._replicas = replicas
        self._ticks = ticks
        self._rng = np.random.default_rng(np.random.SeedSequence([self._seed, 991]))
        self._regime = 0

    def _episode(self, seed, dose=None, ticks=None):
        rng = np.random.default_rng(int(seed))
        t = ticks or self._ticks
        demand = np.empty(t)
        demand[0] = rng.normal(100, 13)
        for j in range(1, t):
            demand[j] = .72*demand[j-1] + .28*100 + rng.normal(0, 8)
        common = np.maximum(15, demand + rng.normal(0, 4, t))
        # In the twin family all observed proxies are exactly equal.
        if self._family == 'twins':
            pressures = np.repeat(common[:, None], 4, axis=1)
        else:
            pressures = np.maximum(10, common[:,None]*np.array([.9,1.0,1.1,.95]) + rng.normal(0,15,(t,4)))
        action = np.zeros(4) if dose is None else np.asarray(dose)
        effective = pressures*(1-action)
        noise = rng.normal(0, 5, t) + rng.normal(0, 13)
        if self._family == 'nonlinear':
            # Held-out mechanism: threshold crossing changes response abruptly.
            latency = 66 + np.sum(self._weights * (0.35*effective + 0.65*np.maximum(effective-78,0)*2.5),axis=1) + noise
        elif self._family == 'twins':
            # Canonical baseline arithmetic guarantees bitwise equality even for multi-active twins.
            latency = 46 + common*1.2 - common*float(np.dot(self._weights, action)) + noise
        else:
            latency = 46 + effective @ self._weights + noise
        if not np.any(self._weights):
            latency = 170 + .2*(demand-100) + noise  # unavailable external cause
        # Stochastic treatment-side measurement/implementation variation; sham is exact.
        # Zero expectation for inactive controls, but nonzero finite-sample effects.
        latency = latency + rng.normal(0, 12) * np.sqrt(float(action.sum())/.20)
        return np.column_stack((np.arange(t), demand, effective, np.maximum(1,latency)))

    def observe(self):
        data = self._episode(self._seed+100003+self._regime*1009, ticks=180)
        events = tuple({"tick":int(i),"type":"workload_sample"} for i in range(0,len(data),30))
        return Observation(COLUMNS, data, events)

    def do(self, knob, level):
        if knob not in KNOBS or not np.isfinite(level) or not 0 <= level <= MAX_DOSE:
            raise ValueError('Invalid public intervention')
        idx = KNOBS.index(knob)
        dose = np.zeros(4); dose[idx] = level
        seeds = self._rng.integers(0,2**32-1,size=self._replicas)
        a = np.stack([self._episode(s)[:,1:] for s in seeds]).mean(axis=1)
        b = np.stack([self._episode(s,dose)[:,1:] for s in seeds]).mean(axis=1)
        return Trial(knob,float(level),COSTS[idx],a[:,-1],b[:,-1],a,b)

    def do_joint(self, doses: Mapping[str, float]) -> JointTrial:
        clean = validate_joint_doses(doses)
        dose = np.zeros(4, dtype=float)
        for k, v in clean.items():
            dose[KNOBS.index(k)] = float(v)
        seeds = self._rng.integers(0, 2**32 - 1, size=self._replicas)
        a = np.stack([self._episode(s)[:, 1:] for s in seeds]).mean(axis=1)
        b = np.stack([self._episode(s, dose)[:, 1:] for s in seeds]).mean(axis=1)
        cost = joint_experiment_cost(clean)
        return JointTrial(dict(clean), cost, a[:, -1], b[:, -1], a, b)

    def _change_regime(self):
        """Evaluator-only fault change, never called by intelligence engine."""
        if self._family != 'drift': raise ValueError('not a drift family')
        self._weights = np.roll(self._weights,1)
        self._active = tuple(KNOBS[i] for i,w in enumerate(self._weights) if w>0)
        self._regime += 1

class PublicAdapter:
    """Minimal forwarding surface, not a security sandbox against malicious Python."""
    __slots__ = ('__observe','__do','__do_joint')
    def __init__(self, sandbox):
        self.__observe = sandbox.observe
        self.__do = sandbox.do
        self.__do_joint = sandbox.do_joint
    def observe(self): return self.__observe()
    def do(self, knob, level): return self.__do(knob,level)
    def do_joint(self, doses: Mapping[str, float]) -> JointTrial: return self.__do_joint(doses)

def make_environment(seed, family='ordinary', *, active=None, replicas=24):
    if family not in ('ordinary','twins','nonlinear','drift'): raise ValueError('unknown family')
    rng = np.random.default_rng(np.random.SeedSequence([int(seed),23]))
    if active is None:
        active = tuple(KNOBS[i] for i in sorted(rng.choice(4, size=int(rng.choice([0,1,2,3],p=[.1,.5,.3,.1])), replace=False)))
    active = tuple(active)
    if len(set(active)) != len(active) or any(k not in KNOBS for k in active): raise ValueError('invalid active set')
    w = np.zeros(4)
    if active:
        raw = rng.uniform(.8,1.2,len(active)); raw *= 1.2/raw.sum()
        for k,v in zip(active,raw): w[KNOBS.index(k)] = v
    s = Sandbox(seed,family,active,w,replicas=replicas)
    return PublicAdapter(s), Truth(family,active,int(seed)), s

def make_twin_pair(seed, *, replicas=24):
    rng = np.random.default_rng(np.random.SeedSequence([int(seed),77]))
    order = rng.permutation(4)
    # Balanced paired mechanisms, different active sets, some multi-active pairs.
    n = 1 if seed % 2 else 2
    a = tuple(KNOBS[i] for i in order[:n]); b = tuple(KNOBS[i] for i in order[n:2*n])
    return (make_environment(seed,'twins',active=a,replicas=replicas), make_environment(seed,'twins',active=b,replicas=replicas))
