import numpy as np
from causal_arena.simulator import make_environment
from rootzero.bayes import BayesianInvestigator, MASKS
from rootzero.contracts import KNOBS

def test_all_subsets_and_posterior():
    assert MASKS.shape==(16,4) and len({tuple(x) for x in MASKS})==16
    b=BayesianInvestigator(); assert np.isclose(b.posterior.sum(),1)
    a,_,_=make_environment(19,active=('cache','logging'))
    for k in KNOBS:
        for _ in range(3): b.update(a.do(k,.2))
    assert b.top()[0]==('cache','logging')
    assert np.isclose(b.posterior.sum(),1)
    before=b.posterior.max(); b.temper(.25); assert b.posterior.max()<before

def test_reproducible_and_budget():
    def go():
        a,_,_=make_environment(19,active=('cache',))
        return BayesianInvestigator(seed=123).investigate(a,max_experiments=5,cost_budget=4)
    assert go()==go()
    result=go(); assert result['experiment_cost']<=4 and result['experiment_count']<=5

def test_empty_case():
    a,_,_=make_environment(5,active=())
    b=BayesianInvestigator()
    for k in KNOBS:
        for _ in range(3): b.update(a.do(k,.2))
    assert b.top()[0]==()
