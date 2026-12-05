import ast
from pathlib import Path
import numpy as np
import pytest
from causal_arena.simulator import make_environment, make_twin_pair
from rootzero.contracts import KNOBS

@pytest.mark.parametrize('seed',range(30))
def test_twins_exact_public_observations(seed):
    (a,ta,_),(b,tb,_) = make_twin_pair(seed)
    x,y = a.observe(),b.observe()
    np.testing.assert_array_equal(x.telemetry,y.telemetry)
    assert x.events==y.events and x.columns==y.columns and x.costs==y.costs and x.knobs==y.knobs
    assert set(ta.active).isdisjoint(tb.active)
    for knob in ta.active:
        assert a.do(knob,.20).benefit.mean()>4
        assert abs(b.do(knob,.20).benefit.mean())<9

def test_sham_and_fresh_replicas():
    a,_,_=make_environment(19,active=('cache',))
    t=a.do('cache',0); np.testing.assert_array_equal(t.control_latency,t.treated_latency)
    u=a.do('cache',.2); v=a.do('cache',.2)
    assert u.benefit.mean()>5 and not np.array_equal(u.control_latency,v.control_latency)

def test_public_fields_and_validation():
    a,_,_=make_environment(20)
    assert set(vars(a.observe()))=={'columns','telemetry','events','knobs','costs'}
    assert set(vars(a.do('cache',.1)))=={'knob','level','cost','control_latency','treated_latency','control_metrics','treated_metrics'}
    assert not hasattr(a,'_weights') and not hasattr(a,'family')
    for knob,dose in [('bad',.1),('cache',-.1),('cache',.31),('cache',float('nan'))]:
        with pytest.raises(ValueError): a.do(knob,dose)

def test_engine_import_boundary():
    base=Path(__file__).resolve().parents[1]/'rootzero'
    for path in base.glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.Import): names=[x.name for x in node.names]
            elif isinstance(node,ast.ImportFrom): names=[node.module or '']
            else: continue
            assert not any(n.startswith(('causal_arena','evaluation')) for n in names),path

def test_empty_and_drift():
    a,_,_=make_environment(23,active=())
    assert abs(a.do('cache',.2).benefit.mean())<9
    a,_,s=make_environment(23,'drift',active=('cache',))
    assert a.do('cache',.2).benefit.mean()>5
    s._change_regime()
    assert abs(a.do('cache',.2).benefit.mean())<9
    assert a.do('database',.2).benefit.mean()>5
