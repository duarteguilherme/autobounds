"""Reduced IV and mediation calculations for the four-way paired study."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import chi2
import clarabel as cb

from autobounds.workflows.kl_subsampling import guo_richardson_cutoff
from examples.ci_paired import compare
from examples.ci_stress_test import synthetic_iv
from examples.projection_comparison import (designs, projection, mediation_bounds, iv_bounds,
                                             A,C,X0,X1,clopper_pearson,PARENT,CHILD)
from examples.kl_projection_comparison import kl_direct,cone_solve


def em_bounds(q):
    """Exclusion and monotonicity. Input is conditional on instrument."""
    d=q[:,1,3]-q[:,0,1]
    return np.c_[d-q[:,0,2:].sum(1),d+q[:,1,:2].sum(1)]


def feasible(q):
    return (((q[:,1]-q[:,0])*[-1,-1,1,1])>=-1e-10).all(1)


def em_fit(c):
    """Enumerate the binding subsets of the four monotonicity inequalities.

    Equal cells pool across arms. Remaining cells share the residual
    probability in proportion to their arm-specific counts.
    """
    best=np.full(len(c),np.inf)
    fit=np.zeros_like(c,dtype=float)
    for mask in range(1,16):
        active=(mask & (1<<np.arange(4)))>0
        pooled=c[:,:,active].sum(1)/c.sum((1,2))[:,None]
        q=np.zeros_like(fit)
        q[:,:,active]=pooled[:,None,:]
        if mask!=15:
            free=c[:,:,~active]
            t=free.sum(2,keepdims=True)
            q[:,:,~active]=(1-pooled.sum(1)[:,None,None])*np.where(
                t>0,free/np.maximum(t,1),1/free.shape[2])
        loss=rel_entr(c,q).sum((1,2))
        improve=feasible(q)&(loss<best)
        fit[improve]=q[improve]
        best[improve]=loss[improve]
    assert np.isfinite(best).all()
    return fit


def iv_fit(c):
    """One exclusion facet can be violated. Pool the complementary shares."""
    n=c.sum(2)
    q=c/n[:,:,None]
    which=np.argmax(q[:,0]+q[:,1,[1,0,3,2]],axis=1)
    idx=np.arange(len(c))
    u=c[idx,0,which]
    v=c[idx,1,which^1]
    pooled=(u+n[:,1]-v)/n.sum(1)
    for z,j,target in [(0,which,pooled),(1,which^1,1-pooled)]:
        rest=c[:,z].copy()
        rest[idx,j]=0
        missing=rest.sum(1)==0
        rest[missing]=1
        rest[idx,j]=0
        q[:,z]=rest*(1-target[:,None])/rest.sum(1)[:,None]
        q[idx,z,j]=target
    return q


screen=lru_cache(None)(guo_richardson_cutoff)


def estimate(kind,x,repair,full):
    if kind=='mediation':
        return mediation_bounds(x),0.,False
    c=x.reshape(-1,2,4)
    totals=c.sum(2,keepdims=True)
    q=c/np.maximum(totals,1)
    if kind=='em':
        bounds=em_bounds(q)
        fail=~feasible(q)
        missing=(totals==0).any((1,2))
        if missing.any():
            bounds[missing]=iv_bounds(x[missing])
            fail[missing]=False
        bounds[fail]=np.nan
    else:
        bounds=iv_bounds(x)
        fail=~np.isfinite(bounds).all(1)
    if not repair or not fail.any():
        return bounds,0.,False
    fitted=em_fit(c[fail]) if kind=='em' else iv_fit(c[fail])
    if full:
        score=(totals[fail]*rel_entr(q[fail],fitted)).sum()
        if score>screen(int(x.sum()),8,.05):
            return bounds,0.,True
    bounds[fail]=em_bounds(fitted) if kind=='em' else iv_bounds(fitted.reshape(-1,8))
    return bounds,fail.mean(),False


def cp(kind,x):
    if kind!='em':
        return projection(kind,x)
    cells=x.reshape(2,2,2)
    rows=np.vstack([cells.sum(2),cells.reshape(4,2)])
    lo,hi=clopper_pearson(rows[:,1],rows.sum(1),7)
    keep=X0<=X1
    d=keep.sum()
    mat=np.vstack([np.ones(d),-np.eye(d),(lo[:,None]*PARENT-CHILD)[:,keep],
                   (CHILD-hi[:,None]*PARENT)[:,keep]])
    return cone_solve(C[keep].astype(float),mat,np.r_[1.,np.zeros(len(mat)-1)],
                      [cb.ZeroConeT(1),cb.NonnegativeConeT(len(mat)-1)])


def kl(kind,x):
    # The free assignment margin takes its empirical value, retaining
    # the joint table's chi-square degrees of freedom.
    if kind=='mediation':
        # Couple (M0,Y0) and (M1,Y1). The cross-world outcome is
        # unrestricted when the mediator changes.
        i,j=np.indices((10,10)).reshape(2,-1)
        maps=[np.eye(10)[v].T for v in (i,j)]
        y=np.where(i//2==j//2,j%2,0)
        lower=y-i%2
        upper=lower+(i//2!=j//2)
        args=(x.reshape(2,10),chi2.isf(.05,19)/2)
        return kl_direct(maps,*args[:1],lower,args[1])[0],kl_direct(maps,args[0],upper,args[1])[1]
    keep=X0<=X1 if kind=='em' else np.ones(16,dtype=bool)
    return kl_direct(list(A.reshape(2,4,16)[:,:,keep]),x.reshape(2,4),C[keep],
                     chi2.isf(.05,7)/2)


def run(job):
    i,name=job
    if name.startswith('EM '):
        p,n,_=synthetic_iv(name.endswith('boundary'))
        truth=em_bounds(p.reshape(1,2,4)*2)[0]
        kind='em'
    else:
        _,kind,p,truth=next(d for d in designs(1000) if d[0]==name)
        n=1000
    return compare(name,kind,p,n,truth,49000+i,estimate,cp,kl)


if __name__=='__main__':
    names=['EM boundary','EM interior','IV face','IV near face','no uptake',
           'strong IV','IV ties','five levels','dominant mediator']
    with ProcessPoolExecutor(9) as pool:
        pd.concat(pool.map(run,enumerate(names))).to_csv('reports/ci-boundary.csv',index=False)
