"""Developer smoke demo, not an independent benchmark."""
import json
import numpy as np
from causal_arena.simulator import make_twin_pair
from rootzero.pipeline import run_investigation


def main():
    pair = make_twin_pair(7)
    print('Exact observational equality:', np.array_equal(pair[0][0].observe().telemetry, pair[1][0].observe().telemetry))
    results = []
    for idx, (env, truth, _) in enumerate(pair, 1):
        ledger = run_investigation(env, seed=42)
        disc = ledger['discovery']
        priors = ledger['priors_and_posteriors']
        opt = ledger['optimization']
        bud = ledger['budget_accounting']
        rec = opt['recommended_intervention']
        cat = opt.get('decision_category', 'ABSTAIN')
        results.append({
            'system': idx,
            'ledger': ledger,
            'evaluation_only_truth': list(truth.active),
        })
        if rec:
            if cat == 'PREVENT':
                rec_str = (
                    f"[PREVENT] {rec['knob']} @ {rec['dose_percent']:.0f}% "
                    f"(risk={rec['validated_failure_rate']:.3f}, exact_ub={rec['validated_exact_binomial_upper_95']:.3f})"
                )
            else:
                rec_str = (
                    f"[{cat}] {rec['knob']} @ {rec['dose_percent']:.0f}% "
                    f"(risk_red={rec.get('validated_risk_reduction', 0.0)*100:.1f}pp, "
                    f"lcb={rec.get('validated_risk_reduction_lcb_95', 0.0)*100:.1f}pp, "
                    f"remaining_risk={rec['remaining_failure_risk']:.3f})"
                )
        else:
            rec_str = f"[ABSTAIN] ({', '.join(opt['abstention_reasons'])})"
        print(
            f"System {idx}: inferred {priors['active_hypothesis']} (p={priors['posterior_probability']:.3f}); "
            f"truth (revealed after investigation) {truth.active}; "
            f"{disc['experiment_count']} discovery trials ({disc['status']}); "
            f"{rec_str}; total_cost={bud['total_cost']:.2f}"
        )
        for knob, dr in ledger['dose_response'].items():
            p07 = dr.get('prediction_07')
            if p07:
                print(
                    f"  Dose 7% prediction ({knob}): risk={p07['failure_rate']:.3f} "
                    f"CI={p07['failure_rate_ci_95'][0]:.3f}..{p07['failure_rate_ci_95'][1]:.3f}, "
                    f"latency={p07['mean_latency_ms']:.1f}ms"
                )
    with open('smoke_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print('Developer smoke results saved to smoke_results.json; not competition benchmark evidence.')


if __name__ == '__main__':
    main()
