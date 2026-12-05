"""Conjugate Bayesian subset regression and cost-aware experiment selection.

Only public observations/interventions enter this module. The model uses a zero
intercept: dose zero implies no average intervention effect. A known Gaussian
noise approximation is checked against within-batch variability. Multi-control
subsets mean active individual effects, not a complete causal graph.
"""
from itertools import product
import numpy as np
from scipy.special import logsumexp, xlogy
from .contracts import KNOBS, COSTS, Environment

MASKS = np.array(list(product([False,True], repeat=len(KNOBS))),dtype=bool)

def entropy(p,axis=-1): return -np.sum(xlogy(p,p),axis=axis)

class BayesianInvestigator:
    def __init__(self, *, prior_sd=25., noise_floor=3., seed=0):
        self.prior_sd=float(prior_sd); self.noise_floor=float(noise_floor)
        self.rng=np.random.default_rng(seed)
        self.logw=np.full(len(MASKS),-np.log(len(MASKS)))
        self.precision=np.repeat((np.eye(4)/prior_sd**2)[None,:,:],len(MASKS),axis=0)
        self.information=np.zeros((len(MASKS),4))
        self.log=[]

    @property
    def posterior(self): return np.exp(self.logw)

    def _design(self,knob,level):
        x=np.zeros(4); x[KNOBS.index(knob)]=level/.20
        return MASKS*x

    def predictive(self,knob,level,se=None):
        x=self._design(knob,level)
        V=np.linalg.inv(self.precision)
        m=np.einsum('hij,hj->hi',V,self.information)
        mu=np.einsum('hi,hi->h',x,m)
        var=np.einsum('hi,hij,hj->h',x,V,x)+(self.noise_floor if se is None else se)**2
        return mu,var

    def _logpdf(self,y,mu,var):
        return -.5*(np.log(2*np.pi*var)+(np.asarray(y)[...,None]-mu)**2/var)

    def information_gain(self,knob,level,*,draws=256):
        mu,var=self.predictive(knob,level)
        ids=self.rng.choice(len(MASKS),size=draws,p=self.posterior)
        y=self.rng.normal(mu[ids],np.sqrt(var[ids]))
        lw=self.logw+self._logpdf(y,mu,var)
        p=np.exp(lw-logsumexp(lw,axis=1,keepdims=True))
        return max(0.,float(entropy(self.posterior)-entropy(p).mean()))

    def choose(self, *, policy='active',level=.20, budget_remaining=float('inf')):
        eligible=[(k,c) for k,c in zip(KNOBS,COSTS) if c<=budget_remaining+1e-10]
        if not eligible: return None,{}
        if policy=='active':
            scores={k:self.information_gain(k,level)/c for k,c in eligible}
        elif policy=='random':
            scores={k:float(self.rng.random()) for k,c in eligible}
        elif policy=='greedy':
            scores={k:float(self.posterior@self.predictive(k,level)[0])/c for k,c in eligible}
        else: raise ValueError('unknown policy')
        return max(scores,key=scores.get),scores

    def update(self,trial,*,scores=None):
        y=float(trial.benefit.mean())
        se=max(self.noise_floor,float(trial.benefit.std(ddof=1)/np.sqrt(len(trial.benefit))))
        mu,var=self.predictive(trial.knob,trial.level,se)
        prior=self.posterior.copy()
        lw=self.logw+self._logpdf(y,mu,var); self.logw=lw-logsumexp(lw)
        x=self._design(trial.knob,trial.level)
        self.precision+=np.einsum('hi,hj->hij',x,x)/se**2
        self.information+=x*y/se**2
        mixmean=float(prior@mu); mixvar=float(prior@(var+(mu-mixmean)**2))
        event={'knob':trial.knob,'dose':trial.level,'cost':trial.cost,'n':len(trial.benefit),
               'mean_benefit_ms':y,'standard_error_ms':se,'posterior_before':prior.tolist(),
               'posterior_after':self.posterior.tolist(),'selection_scores':scores or {},
               'predictive_z':(y-mixmean)/np.sqrt(mixvar)}
        self.log.append(event); return event

    def inclusion(self): return dict(zip(KNOBS,(self.posterior@MASKS).tolist()))

    def top(self):
        i=int(np.argmax(self.posterior)); return tuple(k for k,on in zip(KNOBS,MASKS[i]) if on),float(self.posterior[i])

    def temper(self,factor=.25):
        if not 0<factor<=1: raise ValueError('factor outside (0,1]')
        prior_precision=np.eye(4)/self.prior_sd**2
        self.precision=prior_precision+factor*(self.precision-prior_precision)
        self.information*=factor
        lw=factor*self.logw; self.logw=lw-logsumexp(lw)
        self.log.append({'event':'posterior_tempered','factor':factor,'posterior_after':self.posterior.tolist()})

    def investigate(self,env:Environment,*,policy='active',max_experiments=8,cost_budget=12.,threshold=.90):
        # Observe for future baseline initialization; this starter uses a symmetric prior.
        observation=env.observe()
        if tuple(observation.knobs)!=KNOBS: raise ValueError('unexpected action catalog')
        spent=0.; steps=[]
        for _ in range(max_experiments):
            if self.top()[1]>=threshold and self.log: break
            k,scores=self.choose(policy=policy,budget_remaining=cost_budget-spent)
            if k is None: break
            trial=env.do(k,.20); spent+=trial.cost
            steps.append(self.update(trial,scores=scores))
        active,confidence=self.top()
        mismatch=any(abs(e.get('predictive_z',0))>4 for e in steps)
        return {'active_hypothesis':list(active),'posterior_probability':confidence,'inclusion':self.inclusion(),
                'experiment_count':len(steps),'experiment_cost':spent,'steps':steps,
                'status':'hypothesis_supported' if confidence>=threshold and not mismatch else 'uncertain',
                'model_mismatch_warning':mismatch,
                'note':'Hypothesis only; independent minimum-dose validation not implemented in starter.'}
