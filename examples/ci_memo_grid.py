"""Independent Appendix G grid, including all 31,000 tables under E and EM."""
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import qmc
from scipy.sparse import csc_matrix

from examples.ci_boundary import (X0,X1,PARENT,CHILD,clopper_pearson,cb,em_fit,
                                  iv_fit,feasible)
from examples.ci_memo_check import RADII


def grid(modern=False):
    points = qmc.Halton(7, scramble=True, seed=np.random.default_rng(20261125) if modern else 20261125).random(31000)
    spacings = np.diff(np.c_[np.zeros(len(points)), np.sort(points,axis=1),
                             np.ones(len(points))], axis=1)
    allocation = 992*spacings
    x = 1+allocation.astype(int)
    ranks = (allocation.astype(int)-allocation).argsort(kind='stable').argsort()
    x += ranks < (1000-x.sum(1))[:,None]
    assert len(np.unique(x,axis=0))==31000 and (x.sum(1)==1000).all()
    return x


def compare(x,kind):
    c = x.reshape(-1,2,4)
    q = c/c.sum(2,keepdims=True)
    if kind=='em':
        keep = X0<=X1
        fail = ~feasible(q)
        fit = em_fit(c[fail])
    else:
        keep = np.ones(16,dtype=bool)
        fail = (q[:,0]+q[:,1,[1,0,3,2]]>1+1e-12).any(1)
        fit = iv_fit(c[fail])
    loss = np.zeros(len(c))
    loss[fail] = (rel_entr(q[fail],fit)*c[fail].sum(2,keepdims=True)).sum((1,2))
    z = x.reshape(-1,2,2,2)
    rows = np.concatenate([z.sum(3),z.reshape(-1,4,2)],axis=1)
    lo,hi = clopper_pearson(rows[:,:,1],rows.sum(2),7)
    d = int(keep.sum())
    settings = cb.DefaultSettings()
    settings.max_threads = 1
    settings.verbose = False
    cones = [cb.ZeroConeT(1),cb.NonnegativeConeT(d+12)]
    b = np.r_[1.,np.zeros(d+12)]
    zero = csc_matrix((d,d))
    status = np.full(len(x),'Solved',dtype='U24')
    for i in np.flatnonzero(fail):
        mat = np.vstack([np.ones(d),-np.eye(d),(lo[i,:,None]*PARENT-CHILD)[:,keep],
                         (CHILD-hi[i,:,None]*PARENT)[:,keep]])
        res = cb.DefaultSolver(zero,np.zeros(d),csc_matrix(mat),b,cones,settings).solve()
        status[i] = str(res.status)
        if status[i] not in ("PrimalInfeasible", "Solved"):
            from scipy.optimize import linprog
            retry = linprog(np.zeros(d),mat[1:],b[1:],mat[:1],b[:1],method="highs")
            if retry.status in (0,2):
                status[i] = 'Solved' if retry.success else 'PrimalInfeasible'
    print(kind,np.unique(status,return_counts=True),flush=True)
    return pd.DataFrame(dict(case=kind,table=np.arange(len(x)),CP=status,
                             loss=loss,GR_reject=loss>RADII[1000]*(1+1e-6)))


if __name__=='__main__':
    d = pd.concat([compare(x,k).assign(modern=modern)
                   for modern in [False,True] for x in [grid(modern)] for k in ['iv','em']])
    print(d.groupby(['modern','case','CP','GR_reject']).size())
    d.to_csv('reports/ci-memo-grid.csv.gz',index=False)
