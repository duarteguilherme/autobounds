"""Serial wall times for public CI workflows on matched raw tables."""
from time import perf_counter
from itertools import product

import numpy as np
import pandas as pd

from examples.projection_timing import problem_for
from examples.ci_stress_test import synthetic_iv, iv_model
from examples.projection_comparison import designs


def run():
    rows=[]
    for name in ('five levels','balanced','EM boundary','IV face'):
        if name=='EM boundary':
            p,n,_=synthetic_iv(True)
            counts=np.random.default_rng(49000).multinomial(n,p)
            raw=pd.DataFrame(np.repeat(list(product(range(2),repeat=3)),counts,axis=0),
                             columns=list('ZDY'))
            problem=iv_model(raw,False)
        else:
            _,kind,p,_=next(d for d in designs(1000) if d[0]==name)
            counts=np.random.default_rng({'five levels':49007,'balanced':43024,'IV face':49002}[name]).multinomial(1000,p)
            problem=problem_for(kind,counts)
        for method in ['CP','KL','repair','ordinary']:
            if method in ['CP','KL']:
                kw=dict(ci_method='projection',projection_method=method.lower())
            elif method=='ordinary':
                kw=dict(nsamples=39,rep_seeds=np.arange(39),theta=-1)
            else:
                kw=dict(ci_method='kl_subsampling',nsamples=39,rep_seeds=np.arange(39))
            start=perf_counter()
            try:
                r=problem.solve(ci=True,verbose_result=False,maxtime=5,**kw)
                elapsed=perf_counter()-start
                if method=='ordinary':
                    lo,hi=r['2.5% lb bounds'],r['97.5% ub bounds']
                    status='returned' if np.isfinite(lo+hi) else 'undefined'
                else:
                    lo,hi=r['outer'] or [np.nan,np.nan]
                    status=r['status']
                row=dict(lo=lo,hi=hi,status=status,repaired=r.get('repaired_draws'),
                         failed=r.get('unresolved_draws'))
            except (ValueError,RuntimeError,KeyError) as e:
                elapsed=perf_counter()-start
                row=dict(status=repr(e))
            print(name,method,elapsed,row,flush=True)
            rows.append(dict(case=name,method=method,seconds=elapsed,**row))
            pd.DataFrame(rows).to_csv('reports/ci-api-runtime.csv',index=False)


if __name__=='__main__':
    run()
