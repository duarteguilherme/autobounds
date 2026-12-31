"""Paired audit using Tables 7-8 and Appendix E of the Dec 31 KL memo."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import chi2

from examples.ci_boundary import (A, C, CHILD, PARENT, X0, X1, cb, clopper_pearson,
                                  cone_solve, em_bounds, estimate, kl_direct)
from examples.ci_paired import subsamples
from examples.kl_paired_timing import pooled_interval

RADII = {250: 15.31311923, 293: 15.35415974, 1000: 15.53245024,
         2861: 15.58345600, 4000: 15.59138194}
OFFER = [[.56,.24,.06,.14],[.14,.06,.24,.56]]
DESIGNS = [
    ('50% offer', .5, OFFER),
    ('20% offer', .2, OFFER),
    ('High uptake', .5, [[.84,.11,.0125,.0375],[.075,.025,.0975,.8025]]),
    ('Vaccination', .51451, [[.713669,.097216,.167794,.021321],
                            [.609099,.082972,.286608,.021321]]),
    ('Reflux', .48805, [[.673333,.273333,.036847,.016486],
                        [.188811,.076923,.310880,.423386]])]
WILKS = chi2.isf(.05, 7)/2


def match(x):
    return x[..., [0,3,4,7]].sum(axis=-1)


def fit(kind, x, repair, full):
    if kind != 'RA':
        return estimate(kind, x, repair, full)
    p = match(x)/x.sum(axis=1)
    return np.c_[p-1,p], 0., False


def projections(kind, x):
    n = x.sum()
    rows = np.vstack([x.reshape(i,2,-1).sum(2) for i in (1,2,4)])
    lo, hi = clopper_pearson(rows[:,1], rows.sum(1), 7)
    if kind == 'RA':
        # Sharp Manski limits are match probability minus one and itself.
        # Optimize the match probability up the conditional CP tree.
        a = b = np.array([1.,0.,0.,1.]*2)
        for i in (4,2,1):
            def mix(y, op):
                return op(*[y[::2]*(1-w)+y[1::2]*w
                            for w in (lo[i-1:2*i-1],hi[i-1:2*i-1])])
            a, b = mix(a,np.minimum), mix(b,np.maximum)
        cp = np.array([a[0]-1,b[0]])
        def joint(t):
            return np.array(pooled_interval(match(x),n,True,t)) - [1,0]
    else:
        keep = X0<=X1 if kind=='em' else np.ones(16,dtype=bool)
        d = keep.sum()
        mat = np.vstack([np.ones(d),-np.eye(d),(lo[1:,None]*PARENT-CHILD)[:,keep],
                         (CHILD-hi[1:,None]*PARENT)[:,keep]])
        cp = cone_solve(C[keep].astype(float),mat,np.r_[1.,np.zeros(len(mat)-1)],
                        [cb.ZeroConeT(1),cb.NonnegativeConeT(len(mat)-1)])
        def joint(t):
            return kl_direct(list(A.reshape(2,4,16)[:,:,keep]),x.reshape(2,4),C[keep],t)
    return cp, joint(RADII[n]), joint(WILKS)


def study(job):
    i,n = job
    name,w,arms = DESIGNS[i]
    q = np.array(arms)
    q /= q.sum(axis=1,keepdims=True)
    p = (q*np.array([[1-w],[w]])).ravel()
    out = []
    for j in range(1000):
        def rng(stream):
            return np.random.default_rng(np.random.SeedSequence([20261231,i,n,j,stream]))
        x = rng(0).multinomial(n,p)
        for kind in ['em','iv','RA']:
            truth = np.array([match(p)-1,match(p)]) if kind=='RA' else em_bounds(q[None])[0]
            cp,gr,wilks = projections(kind,x)
            ordinary = subsamples(kind,x,rng(31),False,fit)[0]
            repaired = subsamples(kind,x,rng(31),True,fit)[0]
            row = dict(design=name,n=n,model=kind,draw=j,empty=bool((x==0).any()))
            for key,ci in zip(['CP','GR','Wilks','corrected','repaired'],
                              [cp,gr,wilks,ordinary,repaired]):
                a,b = ci
                valid = np.isfinite(a+b) and a<=b+1e-7
                row[key] = b-a if valid else np.nan
                row[key+'_covers'] = bool(valid and a<=truth[0]+1e-7 and b>=truth[1]-1e-7)
                row[key+'_sign'] = bool(valid and (a>1e-7 or b < -1e-7))
            out.append(row)
    print(name,n,flush=True)
    return pd.DataFrame(out)


def summarize(d):
    assert len(d)==51000
    rows = []
    for keys,g in d.groupby(['design','n','model'],sort=False):
        delta = g.GR-g.CP
        paired = g.dropna(subset=['GR','CP'])
        rows.append(dict(zip(['design','n','model'],keys), **g.mean(numeric_only=True)
                         .drop(['n','draw']).to_dict(),
                         paired=len(paired), mean_GR_minus_CP=delta.mean(),
                         paired_se=delta.sem(), CP_narrower=(delta.dropna()>1e-7).mean(),
                         corrected_return=g.corrected.notna().mean(),
                         repaired_return=g.repaired.notna().mean(),
                         Wilks_return=g.Wilks.notna().mean()))
    return pd.DataFrame(rows)


if __name__=='__main__':
    jobs = [(i,n) for i in range(5) for n in sorted({250,1000,4000,{3:2861,4:293}.get(i,250)})]
    with ProcessPoolExecutor(12) as pool:
        data = pd.concat(pool.map(study,jobs),ignore_index=True)
    data.to_csv('reports/ci-memo-draws.csv.gz',index=False)
    summarize(data).to_csv('reports/ci-memo-check.csv',index=False)
