"""Paired 95% whole-set coverage via reduced models and count resampling."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import chi2

from autobounds.workflows.kl_subsampling import guo_richardson_cutoff
from examples.projection_comparison import (
    plugin, projection, designs, A, C, X0, X1, clopper_pearson)
from examples.kl_projection_comparison import kl_direct, cp_direct
from examples.ci_stress_test import synthetic_iv
from examples.nonlinear_projection import sharp, design

B = 1000
REPS = 1000


def kl_risk(counts, kind):
    """Profile independent outcome risks. Return feasible and outer endpoints.

    After flipping control outcomes, maximize a weighted sum of risks minus
    one. For a fixed multiplier (inverse Lagrange price), each tilted risk
    solves a quadratic. For backdoor adjustment bracket the unknown stratum
    weight on both sides of its MLE. On each segment relax its KL cost to
    the cheaper end and use convexity of the support function in the weights.
    """
    n = counts.sum(axis=1)
    cells = counts.reshape(len(n), -1, 2)
    totals = cells.sum(2)[:, None, :]
    radius = chi2.isf(.05, counts.shape[1]-1)/2
    if kind == 'backdoor':
        w0 = counts[:, 4:].sum(1)[:, None]/n[:, None]
        # Pinsker bounds the possible deviations on either side.
        w = np.clip(w0 + np.sqrt(radius/(2*n[:, None]))*np.linspace(-1, 1, 65), 0, 1)
        avail = radius-n[:, None]*(rel_entr(w0,w)+rel_entr(1-w0,1-w))
        relaxed = np.maximum.reduce([avail, np.roll(avail,1,1), np.roll(avail,-1,1)])
        # No wraparound between the two extreme grid points.
        relaxed[:, 0] = np.max(avail[:, :2],axis=1)
        relaxed[:, -1] = np.max(avail[:, -2:],axis=1)
        budget = np.c_[avail, relaxed]
        weights = np.stack([1-w,1-w,w,w],2)
        weights = np.concatenate([weights,weights],1)
    else:
        weights = np.ones_like(totals,dtype=float)*(2/cells.shape[1])
        budget = np.full((len(n),1), radius)
    output = []
    for side in (-1, 1):
        k = cells[:, :, 1].copy()
        flip = slice(int(side == -1),None,2)
        if kind == "factorial":
            flip = slice(0, 2) if side == 1 else slice(2, 4)
        k[:,flip] = cells[:,flip,0]
        k = k[:,None,:]
        left = np.zeros_like(budget)
        right = np.full_like(budget, 1e6)
        for _ in range(46):
            mid = (left+right)/2
            t = mid[:,:,None]*weights
            diff = totals-t
            disc = np.sqrt(diff*diff+4*t*k)
            with np.errstate(invalid='ignore',divide='ignore'):
                risk = np.where(diff>=0, 2*k/(diff+disc), (disc-diff)/(2*t))
                risk = np.where(k==totals,1.,np.where((k==0)&(diff>=0),0.,risk))
                risk = np.clip(risk,0,1)
                loss = (rel_entr(k, totals*risk)+rel_entr(totals-k, totals*(1-risk))).sum(2)
            ok = loss <= budget
            left = np.where(ok,mid,left)
            right = np.where(ok,right,mid)
        score = np.where(budget>=0,(weights*risk).sum(2)-1,-np.inf)
        if kind == 'backdoor':
            inner, outer = np.split(score,2,1)
            output.append((side*outer.max(1),side*inner.max(1)))
        else:
            output.append((side*score[:,0],)*2)
    return np.column_stack([v[0] for v in output]), np.column_stack([v[1] for v in output])


def factorial(x):
    c=x.reshape(-1,4,2)
    n=c.sum(2)
    p=c[:,:,1]/np.maximum(n,1)
    upper=p+(n==0)
    return np.c_[(p[:,2:]-upper[:,:2]).mean(1),(upper[:,2:]-p[:,:2]).mean(1)]


def evaluate(kind,x):
    if kind=='factorial':
        return factorial(x)
    if kind=='frontdoor':
        return sharp(kind,x)
    return plugin(kind,x)


def cp(kind,x):
    if kind=='factorial':
        c=x.reshape(4,2)
        lo,hi=clopper_pearson(c[:,1],c.sum(1),7)
        return [(lo[2:]-hi[:2]).mean(),(hi[2:]-lo[:2]).mean()]
    if kind=='frontdoor':
        return sharp(kind,x[None],True)[0]
    return projection(kind,x)


def collect(name, method, bounds, truth, seconds, **extra):
    lo,hi=np.asarray(bounds).T
    valid=np.isfinite(lo+hi)&(lo<=hi+1e-7)
    cover=valid&(lo<=truth[0]+1e-7)&(hi>=truth[1]-1e-7)
    return pd.DataFrame(dict(case=name,method=method,draw=np.arange(len(lo)),lo=lo,hi=hi,
                             valid=valid,covered=cover,width=np.where(valid,hi-lo,np.nan),
                             truth_lo=truth[0],truth_hi=truth[1],ms=seconds*1000/len(lo),**extra))


def subsamples(kind, x, rng, repair, estimate):
    n=int(x.sum())
    m=round(n**(2/3)) if repair else int(n**.7)
    if repair and m**3>n*n:
        m-=1
    point, fixed, rejected=estimate(kind,x[None],repair,True)
    if not np.isfinite(point).all():
        return [np.nan,np.nan], fixed,np.nan,np.nan,rejected
    values, rate,_=estimate(kind,rng.multivariate_hypergeometric(x,m,B),repair,False)
    valid=np.isfinite(values).all(1)
    delta=values-point
    scale=np.sqrt(m/(n-m))
    if repair:
        errors=np.where(valid,np.maximum(delta[:,0],-delta[:,1]),np.inf)
        adj=max(0.,np.partition(errors,949)[949])
        ci=np.clip(point[0]+np.array([-1,1])*scale*adj,-1,1)
    elif valid.any():
        ci=point[0]-scale*np.quantile(delta[valid],[.975,.025],axis=0).diagonal()
    else:
        ci=[np.nan,np.nan]
    return ci,fixed,rate,1-valid.mean(),rejected


def ordinary_fit(kind,x,repair,full):
    return evaluate(kind,x),0.,False


def compare(name,kind,p,n,truth,seed,estimate=ordinary_fit,project=cp,kl=None):
    rng=np.random.default_rng(seed)
    counts=rng.multinomial(n,p,size=REPS)
    start=perf_counter()
    bounds=[project(kind,x) for x in counts]
    rows=[collect(name,'CP',bounds,truth,perf_counter()-start)]
    if kind!='frontdoor':
        start=perf_counter()
        if kl is None:
            bounds,inner=kl_risk(counts,kind)
        else:
            bounds=np.asarray([kl(kind,x) for x in counts])
            inner=bounds
        rows.append(collect(name,'KL',bounds,truth,perf_counter()-start,
                            gap=np.max(abs(bounds-inner),axis=1),
                            inner_cover=(inner[:,0]<=truth[0]+1e-7)&(inner[:,1]>=truth[1]-1e-7)))
    for repair in [False,True]:
        start=perf_counter()
        data=[subsamples(kind,x,rng,repair,estimate) for x in counts]
        ci,fixed,rate,fail,rej=zip(*data)
        rows.append(collect(name,'repair' if repair else 'ordinary',ci,truth,
                            perf_counter()-start,anchor_repair=fixed,repair_rate=rate,
                            unresolved=fail,rejected=rej))
    print(name,flush=True)
    return pd.concat(rows,ignore_index=True)


def gradient(job):
    i,case,k=job
    if case=='factorial':
        risks=np.array([.1,.4,.55,.7])
        p=np.c_[1-risks,risks].ravel()/4
        truth=[.375]*2
        kind=case
    elif case=='frontdoor':
        _,_,p,t=design(case)
        kind=case
        truth=[t,t]
    elif case=='balanced':
        _,kind,p,truth=next(designs(1000))
    else:
        # designs() uses 1/n or 2/n. Keep sampling n fixed at 1000.
        _,kind,p,truth=next(d for d in designs(1000/k) if d[0]==case)
    name=f'{case} {k}' if k else case
    return compare(name,kind,p,1000,truth,43000+i)


if __name__=='__main__':
    jobs=[(case,k) for k in (1,2,5,10,20,30,50,100)
          for case in ('rare outcome','rare arm','weak overlap')]
    jobs.extend([(case,0) for case in ('balanced','factorial','frontdoor')])
    with ProcessPoolExecutor(12) as pool:
        results=pool.map(gradient,[(i,*job) for i,job in enumerate(jobs)])
        pd.concat(results).to_csv('reports/ci-gradient.csv',index=False)
