"""Developer smoke demo, not an independent benchmark."""
import json
import numpy as np
from causal_arena.simulator import make_twin_pair
from rootzero.bayes import BayesianInvestigator

def main():
    pair=make_twin_pair(7)
    print('Exact observational equality:',np.array_equal(pair[0][0].observe().telemetry,pair[1][0].observe().telemetry))
    results=[]
    for idx,(env,truth,_) in enumerate(pair,1):
        result=BayesianInvestigator(seed=42).investigate(env)
        results.append({'system':idx,'investigation':result,'evaluation_only_truth':list(truth.active)})
        print(f'System {idx}: inferred {result["active_hypothesis"]}; truth (revealed after investigation) {truth.active}; {result["experiment_count"]} trials; {result["status"]}')
    with open('smoke_results.json','w') as f: json.dump(results,f,indent=2)
    print('Developer smoke results saved; not competition benchmark evidence.')
if __name__=='__main__': main()
