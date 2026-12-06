"""Conjugate Bayesian subset regression and cost-aware experiment selection.

Only public observations/interventions enter this module. The model uses a zero
intercept: dose zero implies no average intervention effect. A Gaussian
noise approximation with finite-sample adjustment and dose-scaled floor is
checked against within-batch variability. Multi-control subsets mean active
individual effects, not a complete causal graph.
"""
from itertools import product
import numpy as np
from scipy.special import logsumexp, xlogy
from .contracts import KNOBS, COSTS, SLO_MS, Environment, Observation, Trial
from .memory import (
    CausalMemoryStore,
    RetrievalPolicy,
    build_memory_prior,
    extract_telemetry_context,
)

MASKS = np.array(list(product([False, True], repeat=len(KNOBS))), dtype=bool)
_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(31)
_GH_NORM_WEIGHTS = _GH_WEIGHTS / np.sqrt(np.pi)


def entropy(p, axis=-1):
    return -np.sum(xlogy(p, p), axis=axis)


def summarize_observation(observation: Observation) -> dict:
    """Compute public baseline telemetry statistics (never uses hidden truth)."""
    data = np.asarray(observation.telemetry, dtype=float)
    demand = data[:, 1]
    pressures = data[:, 2:6]
    latency = data[:, 6]
    pressures_identical = bool(np.allclose(pressures, pressures[:, :1], atol=1e-12, rtol=1e-12))
    return {
        "ticks": int(len(data)),
        "mean_demand": float(np.mean(demand)),
        "mean_latency_ms": float(np.mean(latency)),
        "std_latency_ms": float(np.std(latency, ddof=1)) if len(latency) > 1 else 0.0,
        "tick_failure_rate": float(np.mean(latency > SLO_MS)),
        "pressures_identical": pressures_identical,
        "mean_pressures": dict(zip(KNOBS, np.mean(pressures, axis=0).tolist())),
    }


class BayesianInvestigator:
    def __init__(self, *, prior_sd=25., noise_floor=3., seed=0):
        self.prior_sd = float(prior_sd)
        self.noise_floor = float(noise_floor)
        self.rng = np.random.default_rng(seed)
        self.prior_logw = np.full(len(MASKS), -np.log(len(MASKS)))
        self._base_prior_logw = self.prior_logw.copy()
        self.logw = self.prior_logw.copy()
        self.precision = np.repeat((np.eye(4) / prior_sd**2)[None, :, :], len(MASKS), axis=0)
        self.information = np.zeros((len(MASKS), 4))
        self.log = []
        self.trials: list[Trial] = []
        self._dose_ses: dict[float, list[float]] = {}
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self._memory_store: CausalMemoryStore | None = None
        self._memory_retrieval: dict | None = None
        self._memory_prior_info: dict | None = None
        self._memory_used_ids: list[str] = []
        self._consumed_evidence_ids: set[str] = set()
        self._memory_conflicts: list[dict] = []
        self._memory_reverted: bool = False
        self._memory_confirmed_knobs: list[str] = []
        self._memory_obs_identical: bool = False
        self._fresh_trial_history: list[tuple[Trial, dict | None, str]] = []

    @property
    def prior(self):
        return np.exp(self.prior_logw)

    @property
    def posterior(self):
        return np.exp(self.logw)

    def fit_observational_prior(self, observation: Observation, *, max_logit_tilt: float = 0.6) -> np.ndarray:
        """Compute a gentle bounded prior from observational telemetry.

        Strictly preserves symmetry: equal pressure columns produce exact
        uniform prior weights. Only applied before experimental updates.
        """
        data = np.asarray(observation.telemetry, dtype=float)
        pressures = data[:, 2:6]
        if len(data) < 10 or np.allclose(pressures, pressures[:, :1], atol=1e-12, rtol=1e-12):
            lw = np.full(len(MASKS), -np.log(len(MASKS)))
        else:
            demand = data[:, 1]
            latency = data[:, 6]
            p_std = (pressures - pressures.mean(axis=0)) / np.maximum(pressures.std(axis=0), 1e-6)
            d_std = (demand - demand.mean()) / max(float(demand.std()), 1e-6)
            X = np.column_stack([np.ones(len(latency)), d_std, p_std])
            beta, _, _, _ = np.linalg.lstsq(X, latency, rcond=None)
            resid = latency - X @ beta
            dof = max(len(latency) - X.shape[1], 1)
            s2 = float(np.sum(resid**2)) / dof
            cov = s2 * np.linalg.pinv(X.T @ X)
            se_p = np.sqrt(np.maximum(np.diag(cov)[2:6], 1e-12))
            t_stats = beta[2:6] / se_p
            tilt = max_logit_tilt * np.tanh(np.maximum(0.0, t_stats - 1.5) / 2.0)
            lw = MASKS @ tilt
            lw = lw - logsumexp(lw)
        if not self.log:
            self._base_prior_logw = lw.copy()
            self.prior_logw = lw.copy()
            self.logw = lw.copy()
        return np.exp(lw)

    def apply_memory_prior(
        self,
        observation: Observation,
        memory_store: CausalMemoryStore,
        *,
        current_episode_id: str | None = None,
        system_profile: str | None = None,
        retrieval_policy: RetrievalPolicy | None = None,
    ) -> dict:
        """Retrieve compatible public knowledge and initialize a conservative tempered prior.

        Never marks historical evidence as fresh observations, never exceeds `max_prior_probability`
        (< 0.90), and tracks consumed evidence IDs to prevent double-counting.
        """
        if self.trials:
            raise RuntimeError("Memory prior must be applied before running fresh experimental updates.")

        self._memory_store = memory_store
        obs_ctx = extract_telemetry_context(observation, system_profile=system_profile)
        self._memory_obs_identical = bool(obs_ctx.get("pressures_identical", False))

        retrieval = memory_store.retrieve(
            observation,
            current_episode_id=current_episode_id,
            system_profile=system_profile,
            exclude_evidence_ids=self._consumed_evidence_ids,
            policy=retrieval_policy,
        )
        mem_prior = build_memory_prior(
            retrieval_report=retrieval,
            base_prior_logw=self._base_prior_logw,
            masks=MASKS,
            prior_sd=self.prior_sd,
            policy=retrieval_policy,
        )
        self._memory_retrieval = retrieval
        self._memory_prior_info = mem_prior
        self._memory_used_ids = list(mem_prior.get("used_evidence_ids", []))
        self._memory_reverted = False

        if mem_prior.get("applied"):
            self._consumed_evidence_ids.update(self._memory_used_ids)
            self.prior_logw = mem_prior["prior_logw"].copy()
            self.logw = mem_prior["prior_logw"].copy()
            self.precision = self.precision + mem_prior["delta_precision"]
            self.information = self.information + mem_prior["delta_information"]

        return {
            "retrieval": retrieval,
            "prior_info": {k: v for k, v in mem_prior.items() if k not in ("prior_logw", "delta_precision", "delta_information")},
        }

    def _apply_conjugate_step(self, trial: Trial) -> tuple[float, float, np.ndarray, np.ndarray, float, float]:
        """Apply single fresh trial likelihood/sufficient-statistic/CUSUM update cleanly."""
        y = float(trial.benefit.mean())
        se = self._estimate_se(trial)
        mu, var = self.predictive(trial.knob, trial.level, se)
        prior = self.posterior.copy()
        map_idx = int(np.argmax(prior))
        map_mu = float(mu[map_idx])
        map_sd = float(np.sqrt(var[map_idx]))
        map_z = (y - map_mu) / map_sd if map_sd > 0 else 0.0

        if trial.level > 0.0:
            lw = self.logw + self._logpdf(y, mu, var)
            self.logw = lw - logsumexp(lw)
            x = self._design(trial.knob, trial.level)
            self.precision += np.einsum('hi,hj->hij', x, x) / se**2
            self.information += x * y / se**2

        mixmean = float(prior @ mu)
        mixvar = float(prior @ (var + (mu - mixmean)**2))
        pred_z = (y - mixmean) / float(np.sqrt(mixvar))

        if len(self._fresh_trial_history) >= 1 and trial.level > 0.0:
            k_cusum = 0.5
            self._cusum_pos = max(0.0, self._cusum_pos + map_z - k_cusum)
            self._cusum_neg = max(0.0, self._cusum_neg - map_z - k_cusum)

        return y, se, prior, self.posterior.copy(), pred_z, map_z

    def revert_memory_prior(
        self,
        *,
        reason: str,
        mark_status: str = "context_dependent",
        trust_multiplier: float = 0.25,
    ) -> dict:
        """Strip historical pseudo-statistics, replay fresh trials only, and downweight stale memory."""
        self.prior_logw = self._base_prior_logw.copy()
        self.logw = self._base_prior_logw.copy()
        self.precision = np.repeat((np.eye(4) / self.prior_sd**2)[None, :, :], len(MASKS), axis=0)
        self.information = np.zeros((len(MASKS), 4))
        self._dose_ses = {}
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0

        # Replay only fresh trials from this episode so uncontaminated fresh evidence stands alone
        prev_fresh = list(self._fresh_trial_history)
        self._fresh_trial_history = []
        for f_tr, f_sc, f_st in prev_fresh:
            self._apply_conjugate_step(f_tr)
            self._fresh_trial_history.append((f_tr, f_sc, f_st))

        updated_rows = 0
        if self._memory_store is not None and self._memory_used_ids:
            updated_rows = self._memory_store.mark_evidence_status(
                self._memory_used_ids,
                new_status=mark_status,
                trust_multiplier=trust_multiplier,
                reason=reason,
                increment_conflict=True,
            )

        self._memory_reverted = True
        audit_event = {
            "event": "memory_conflict_reverted",
            "reason": str(reason),
            "new_status": str(mark_status),
            "trust_multiplier": float(trust_multiplier),
            "affected_evidence_ids": list(self._memory_used_ids),
            "records_updated": int(updated_rows),
            "posterior_after": self.posterior.tolist(),
        }
        self.log.append(audit_event)
        return audit_event

    def _design(self, knob, level):
        x = np.zeros(4)
        x[KNOBS.index(knob)] = level / .20
        return MASKS * x

    def _predictive_se(self, level: float) -> float:
        if level <= 0.0:
            return max(self.noise_floor, 1.0)
        eff_floor = self.noise_floor * max(0.5, float(np.sqrt(level / 0.20)))
        key = round(float(level), 4)
        if key in self._dose_ses and self._dose_ses[key]:
            return max(eff_floor, float(np.mean(self._dose_ses[key])))
        return eff_floor

    def _estimate_se(self, trial: Trial) -> float:
        n = len(trial.benefit)
        if trial.level <= 0.0:
            return max(self.noise_floor, 1.0)
        sample_se = float(trial.benefit.std(ddof=1) / np.sqrt(n)) if n > 1 else self.noise_floor
        t_factor = float(np.sqrt((n - 1) / (n - 3))) if n > 3 else 1.2
        eff_floor = self.noise_floor * max(0.5, float(np.sqrt(trial.level / 0.20)))
        se = max(eff_floor, sample_se * t_factor)
        key = round(float(trial.level), 4)
        self._dose_ses.setdefault(key, []).append(se)
        return se

    def parameter_estimates(self) -> tuple[np.ndarray, np.ndarray]:
        """Return posterior means m (16, 4) and covariance V (16, 4, 4)."""
        V = np.linalg.inv(self.precision)
        m = np.einsum('hij,hj->hi', V, self.information)
        return m, V

    def predictive(self, knob, level, se=None):
        x = self._design(knob, level)
        m, V = self.parameter_estimates()
        mu = np.einsum('hi,hi->h', x, m)
        pred_se = self._predictive_se(level) if se is None else float(se)
        var = np.einsum('hi,hij,hj->h', x, V, x) + pred_se**2
        return mu, var

    def _logpdf(self, y, mu, var):
        return -.5 * (np.log(2 * np.pi * var) + (np.asarray(y)[..., None] - mu)**2 / var)

    def information_gain(self, knob, level, *, draws=None):
        """Deterministic numerical quadrature for expected posterior entropy reduction.

        Uses 31-point Gauss-Hermite quadrature per mixture component to numerically
        approximate the 1D integral of posterior entropy over the Gaussian predictive
        mixture. `draws` is accepted for API compatibility.
        """
        mu, var = self.predictive(knob, level)
        sd = np.sqrt(var)
        y_grid = mu[:, None] + np.sqrt(2.0) * sd[:, None] * _GH_NODES[None, :]
        lw = self.logw[None, None, :] + self._logpdf(y_grid, mu[None, None, :], var[None, None, :])
        p = np.exp(lw - logsumexp(lw, axis=-1, keepdims=True))
        h_after = entropy(p, axis=-1)
        expected_h = float(np.sum(self.posterior[:, None] * _GH_NORM_WEIGHTS[None, :] * h_after))
        return max(0., float(entropy(self.posterior) - expected_h))

    @property
    def cusum_statistic(self) -> float:
        """Current maximum one-sided standardized residual CUSUM statistic."""
        return float(max(self._cusum_pos, self._cusum_neg))

    def check_drift(self, threshold: float = 4.0) -> bool:
        """Return True if rolling standardized residual CUSUM exceeds `threshold`."""
        return self.cusum_statistic >= float(threshold)

    def choose(self, *, policy='active', level=.20, budget_remaining=float('inf')):
        eligible = [(k, c) for k, c in zip(KNOBS, COSTS) if c <= budget_remaining + 1e-10]
        if not eligible:
            return None, {}
        if policy == 'active':
            scores = {k: self.information_gain(k, level) / c for k, c in eligible}
        elif policy == 'random':
            scores = {k: float(self.rng.random()) for k, c in eligible}
        elif policy == 'greedy':
            scores = {k: float(self.posterior @ self.predictive(k, level)[0]) / c for k, c in eligible}
        else:
            raise ValueError('unknown policy')
        return max(scores, key=scores.get), scores

    def update(self, trial, *, scores=None, stage='discovery'):
        # Check for contradiction between historical memory expectation and incoming fresh trial
        if (
            self._memory_prior_info
            and self._memory_prior_info.get("applied")
            and not self._memory_reverted
            and trial.level > 0.0
        ):
            fresh_ben = float(trial.benefit.mean())
            n_f = len(trial.benefit)
            s_se = float(trial.benefit.std(ddof=1) / np.sqrt(n_f)) if n_f > 1 else self.noise_floor
            t_fac = float(np.sqrt((n_f - 1) / (n_f - 3))) if n_f > 3 else 1.2
            eff_fl = self.noise_floor * max(0.5, float(np.sqrt(trial.level / 0.20)))
            fresh_se = max(eff_fl, s_se * t_fac)

            exp_map = self._memory_prior_info.get("knob_expectations", {})
            exp_info = exp_map.get(trial.knob)
            conflict_reason = None
            z_conflict = 0.0
            scale_d = float(trial.level) / 0.20

            if exp_info is not None:
                mu_hist = float(exp_info["expected_benefit_20pct_ms"]) * scale_d
                se_hist = float(exp_info["pooled_se_ms"]) * max(0.5, scale_d)
                comb_se = float(np.sqrt(se_hist**2 + fresh_se**2))
                z_conflict = (fresh_ben - mu_hist) / max(comb_se, 1e-6)
                if mu_hist > 6.5 * scale_d and (fresh_ben < 3.5 or z_conflict < -2.0):
                    conflict_reason = f"expected_active_failed_fresh_check:{trial.knob}:z={z_conflict:+.2f}"
                elif abs(mu_hist) < 3.5 and (fresh_ben > 8.5 * scale_d or z_conflict > 2.2):
                    conflict_reason = f"expected_null_unexpectedly_active:{trial.knob}:z={z_conflict:+.2f}"
                elif abs(z_conflict) > 2.5:
                    conflict_reason = f"effect_magnitude_conflict:{trial.knob}:z={z_conflict:+.2f}"
            else:
                # Historical prior strongly excluded trial.knob, yet fresh trial shows substantial causal effect
                prior_incl_k = float((np.exp(self.prior_logw) @ MASKS)[KNOBS.index(trial.knob)])
                if prior_incl_k < 0.25 and fresh_ben > 8.5 * scale_d:
                    conflict_reason = f"unexpected_active_control:{trial.knob}:benefit={fresh_ben:+.2f}ms"

            if conflict_reason is not None:
                status_tag = "context_dependent" if self._memory_obs_identical else "stale"
                self._memory_conflicts.append({
                    "knob": trial.knob,
                    "dose": float(trial.level),
                    "fresh_benefit_ms": round(fresh_ben, 3),
                    "historical_expected_20pct_ms": None if exp_info is None else exp_info["expected_benefit_20pct_ms"],
                    "z_conflict": round(float(z_conflict), 3),
                    "reason": conflict_reason,
                    "marked_status": status_tag,
                })
                self.revert_memory_prior(reason=conflict_reason, mark_status=status_tag, trust_multiplier=0.25)
            else:
                if trial.knob not in self._memory_confirmed_knobs:
                    self._memory_confirmed_knobs.append(trial.knob)

        h_before = float(entropy(self.posterior))
        y, se, prior, _, pred_z, map_z = self._apply_conjugate_step(trial)
        h_after = float(entropy(self.posterior))

        self._fresh_trial_history.append((trial, dict(scores) if scores else None, stage))
        self.trials.append(trial)
        fresh_step_idx = len(self.trials)
        event = {
            'step_index': fresh_step_idx,
            'stage': stage,
            'knob': trial.knob,
            'dose': float(trial.level),
            'cost': float(trial.cost),
            'n': len(trial.benefit),
            'mean_benefit_ms': y,
            'standard_error_ms': se,
            'control_mean_latency_ms': float(np.mean(trial.control_latency)),
            'treated_mean_latency_ms': float(np.mean(trial.treated_latency)),
            'observed_failure_rate': float(np.mean(trial.treated_failures)),
            'posterior_before': prior.tolist(),
            'posterior_after': self.posterior.tolist(),
            'selection_scores': dict(scores) if scores else {},
            'entropy_before': h_before,
            'entropy_after': h_after,
            'predictive_z': pred_z,
            'map_predictive_z': map_z,
        }
        self.log.append(event)
        return event

    def inclusion(self):
        return dict(zip(KNOBS, (self.posterior @ MASKS).tolist()))

    def expected_effects(self) -> dict[str, float]:
        """Posterior-averaged effect beta_i (expected ms benefit at dose=0.20)."""
        m, _ = self.parameter_estimates()
        eff = np.einsum('h,hi->i', self.posterior, m * MASKS)
        return dict(zip(KNOBS, eff.tolist()))

    def top(self):
        i = int(np.argmax(self.posterior))
        return tuple(k for k, on in zip(KNOBS, MASKS[i]) if on), float(self.posterior[i])

    def temper(self, factor=.25):
        if not 0 < factor <= 1:
            raise ValueError('factor outside (0,1]')
        # Drop any historical memory prior tilt on drift alarm so stale memory never anchors recovery
        self.prior_logw = self._base_prior_logw.copy()
        if self._memory_store is not None and self._memory_used_ids and not self._memory_reverted:
            self._memory_store.mark_evidence_status(
                self._memory_used_ids,
                new_status="stale",
                trust_multiplier=0.20,
                reason="cusum_drift_alarm",
                increment_conflict=True,
            )
            self._memory_conflicts.append({
                "knob": "drift_cusum",
                "reason": "cusum_drift_alarm",
                "marked_status": "stale",
                "affected_evidence_ids": list(self._memory_used_ids),
            })
            self._memory_reverted = True
        prior_precision = np.eye(4) / self.prior_sd**2
        self.precision = prior_precision + factor * (self.precision - prior_precision)
        self.information *= factor
        # Recompute hypothesis log-weights consistently from tempered regression sufficient statistics
        _, logdet0 = np.linalg.slogdet(prior_precision)
        V = np.linalg.inv(self.precision)
        m = np.einsum('hij,hj->hi', V, self.information)
        lw = np.empty(len(MASKS), dtype=float)
        for h in range(len(MASKS)):
            _, logdet_h = np.linalg.slogdet(self.precision[h])
            quad = float(self.information[h] @ m[h])
            lw[h] = self.prior_logw[h] + 0.5 * (logdet0 - logdet_h + quad)
        self.logw = lw - logsumexp(lw)
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self.log.append({
            'event': 'posterior_tempered',
            'factor': float(factor),
            'posterior_after': self.posterior.tolist(),
        })

    def memory_summary(self) -> dict:
        """Return auditable accounting of retrieved/accepted/rejected/conflicting knowledge."""
        ret = self._memory_retrieval or {}
        pinfo = self._memory_prior_info or {}
        return {
            "enabled": bool(self._memory_store is not None),
            "prior_applied": bool(pinfo.get("applied", False)),
            "prior_reverted_on_conflict": bool(self._memory_reverted),
            "retrieved_count": int(ret.get("retrieved_count", 0)),
            "accepted_count": int(ret.get("accepted_count", 0)),
            "rejected_count": int(ret.get("rejected_count", 0)),
            "rejected_reasons": dict(ret.get("rejected_reasons", {})),
            "accepted_evidence_ids": list(self._memory_used_ids),
            "accepted_records_summary": [
                {
                    "evidence_id": r["evidence_id"],
                    "episode_id": r["episode_id"],
                    "control_id": r["control_id"],
                    "dose": r["dose"],
                    "mean_benefit_ms": r["mean_benefit_ms"],
                    "similarity": r.get("similarity"),
                    "trust_weight": r.get("trust_weight"),
                    "age_sec": r.get("age_sec"),
                    "discount_alpha": r.get("discount_alpha"),
                    "status": r.get("status"),
                    "validation_status": r.get("validation_status"),
                    "provenance": r.get("provenance", {}),
                }
                for r in ret.get("accepted_records", [])[:25]
            ],
            "rejected_records_summary": list(ret.get("rejected_records", [])[:25]),
            "temperature_gamma": pinfo.get("temperature_gamma"),
            "max_prior_probability": pinfo.get("max_prior_probability"),
            "knob_expectations": dict(pinfo.get("knob_expectations", {})),
            "dose_hints": dict(pinfo.get("dose_hints", {})),
            "conflicts_detected": list(self._memory_conflicts),
            "fresh_confirmed_knobs": list(self._memory_confirmed_knobs),
        }

    def investigate(
        self,
        env: Environment,
        *,
        policy='active',
        max_experiments=8,
        cost_budget=12.,
        threshold=.90,
        level=.20,
        use_observational_prior=True,
        min_ig_per_cost=1e-4,
        memory_store: CausalMemoryStore | None = None,
        enable_memory: bool = False,
        current_episode_id: str | None = None,
        system_profile: str | None = None,
        retrieval_policy: RetrievalPolicy | None = None,
    ):
        observation = env.observe()
        if tuple(observation.knobs) != KNOBS:
            raise ValueError('unexpected action catalog')
        obs_summary = summarize_observation(observation)
        if use_observational_prior:
            self.fit_observational_prior(observation)
        if enable_memory and memory_store is not None:
            self.apply_memory_prior(
                observation,
                memory_store,
                current_episode_id=current_episode_id,
                system_profile=system_profile,
                retrieval_policy=retrieval_policy,
            )
        prior_probs = self.prior.tolist()
        prior_incl = dict(zip(KNOBS, (self.prior @ MASKS).tolist()))

        spent = 0.
        steps = []
        stopping_reason = 'max_experiments_reached'
        for _ in range(max_experiments):
            if self.top()[1] >= threshold and len(self.trials) > 0:
                stopping_reason = 'posterior_threshold_reached'
                break
            k, scores = self.choose(policy=policy, level=level, budget_remaining=cost_budget - spent)
            if k is None:
                stopping_reason = 'budget_exhausted'
                break
            if policy == 'active' and scores[k] < min_ig_per_cost and len(self.trials) > 0:
                stopping_reason = 'diminishing_information_gain'
                break
            trial = env.do(k, level)
            spent += trial.cost
            steps.append(self.update(trial, scores=scores))
        else:
            if self.top()[1] >= threshold and len(self.trials) > 0:
                stopping_reason = 'posterior_threshold_reached'

        active, confidence = self.top()
        mismatch = any(abs(e.get('predictive_z', 0)) > 4 for e in steps) or any(
            abs(e.get('map_predictive_z', 0)) > 4 for e in steps[1:]
        )
        return {
            'active_hypothesis': list(active),
            'posterior_probability': confidence,
            'inclusion': self.inclusion(),
            'expected_effects_ms': self.expected_effects(),
            'prior_probabilities': prior_probs,
            'prior_inclusion': prior_incl,
            'posterior_probabilities': self.posterior.tolist(),
            'entropy_final': float(entropy(self.posterior)),
            'experiment_count': len(steps),
            'experiment_cost': spent,
            'steps': steps,
            'stopping_reason': stopping_reason,
            'observation_summary': obs_summary,
            'memory_reuse': self.memory_summary(),
            'status': 'hypothesis_supported' if confidence >= threshold and not mismatch else 'uncertain',
            'model_mismatch_warning': mismatch,
            'note': 'Bayesian discovery output is a causal hypothesis; independent dose validation is required before action.',
        }
