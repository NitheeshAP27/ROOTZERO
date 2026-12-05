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
        self.logw = self.prior_logw.copy()
        self.precision = np.repeat((np.eye(4) / prior_sd**2)[None, :, :], len(MASKS), axis=0)
        self.information = np.zeros((len(MASKS), 4))
        self.log = []
        self.trials: list[Trial] = []
        self._dose_ses: dict[float, list[float]] = {}
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0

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
            self.prior_logw = lw.copy()
            self.logw = lw.copy()
        return np.exp(lw)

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
        y = float(trial.benefit.mean())
        se = self._estimate_se(trial)
        mu, var = self.predictive(trial.knob, trial.level, se)
        prior = self.posterior.copy()
        h_before = float(entropy(prior))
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

        h_after = float(entropy(self.posterior))
        mixmean = float(prior @ mu)
        mixvar = float(prior @ (var + (mu - mixmean)**2))
        pred_z = (y - mixmean) / float(np.sqrt(mixvar))

        if len(self.log) >= 1 and trial.level > 0.0:
            k_cusum = 0.5
            self._cusum_pos = max(0.0, self._cusum_pos + map_z - k_cusum)
            self._cusum_neg = max(0.0, self._cusum_neg - map_z - k_cusum)

        self.trials.append(trial)
        event = {
            'step_index': len(self.log) + 1,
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
    ):
        observation = env.observe()
        if tuple(observation.knobs) != KNOBS:
            raise ValueError('unexpected action catalog')
        obs_summary = summarize_observation(observation)
        if use_observational_prior:
            self.fit_observational_prior(observation)
        prior_probs = self.prior.tolist()
        prior_incl = dict(zip(KNOBS, (self.prior @ MASKS).tolist()))

        spent = 0.
        steps = []
        stopping_reason = 'max_experiments_reached'
        for _ in range(max_experiments):
            if self.top()[1] >= threshold and self.log:
                stopping_reason = 'posterior_threshold_reached'
                break
            k, scores = self.choose(policy=policy, level=level, budget_remaining=cost_budget - spent)
            if k is None:
                stopping_reason = 'budget_exhausted'
                break
            if policy == 'active' and scores[k] < min_ig_per_cost and self.log:
                stopping_reason = 'diminishing_information_gain'
                break
            trial = env.do(k, level)
            spent += trial.cost
            steps.append(self.update(trial, scores=scores))
        else:
            if self.top()[1] >= threshold and self.log:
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
            'status': 'hypothesis_supported' if confidence >= threshold and not mismatch else 'uncertain',
            'model_mismatch_warning': mismatch,
            'note': 'Bayesian discovery output is a causal hypothesis; independent dose validation is required before action.',
        }
