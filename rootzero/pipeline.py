"""End-to-end causal discovery, dose-response learning, and validated recommendation pipeline."""
from .bayes import BayesianInvestigator
from .contracts import MAX_DOSE, Environment
from .ledger import build_evidence_ledger
from .optimizer import MinimumInterventionOptimizer


def run_investigation(
    env: Environment,
    *,
    policy: str = "active",
    max_experiments: int = 8,
    discovery_budget: float = 12.0,
    total_cost_budget: float = 25.0,
    posterior_threshold: float = 0.90,
    target_risk: float = 0.15,
    min_mitigation_reduction: float = 0.10,
    enable_mitigation: bool = True,
    resolution: float = 0.01,
    dose_bounds: tuple[float, float] = (0.0, MAX_DOSE),
    use_observational_prior: bool = True,
    require_supported_discovery: bool = False,
    final_validation_batches: int = 2,
    allow_abstention: bool = True,
    enable_joint: bool = False,
    seed: int = 0,
) -> dict:
    """Run causal discovery + dose-response + locked PREVENT/MITIGATE/ABSTAIN optimization.

    Returns a complete Evidence Ledger dict (no hidden simulator truth).
    """
    investigator = BayesianInvestigator(seed=seed)
    discovery = investigator.investigate(
        env,
        policy=policy,
        max_experiments=max_experiments,
        cost_budget=min(discovery_budget, total_cost_budget),
        threshold=posterior_threshold,
        use_observational_prior=use_observational_prior,
    )

    optimizer = MinimumInterventionOptimizer(
        target_risk=target_risk,
        min_mitigation_reduction=min_mitigation_reduction,
        enable_mitigation=enable_mitigation,
        resolution=resolution,
        dose_bounds=dose_bounds,
        require_supported_discovery=require_supported_discovery,
        final_validation_batches=final_validation_batches,
        allow_abstention=allow_abstention,
        enable_joint=enable_joint,
        seed=seed,
    )
    optimization = optimizer.optimize(
        env,
        discovery,
        cost_budget=total_cost_budget,
        discovery_trials=investigator.trials,
        start_step_index=len(discovery["steps"]),
    )

    return build_evidence_ledger(
        discovery,
        optimization,
        total_cost_budget=total_cost_budget,
        discovery_budget=discovery_budget,
        max_experiments=max_experiments,
        posterior_threshold=posterior_threshold,
        metadata={"policy": policy, "enable_joint": bool(enable_joint), "seed": int(seed)},
    )
