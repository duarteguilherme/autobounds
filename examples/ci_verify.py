"""Compare 1,000 matched repair draws to the compiled public API."""
from itertools import product
from time import perf_counter
import numpy as np
import pandas as pd

from examples.ci_boundary import estimate
from examples.ci_paired import ordinary_fit, subsamples
from examples.ci_stress_test import synthetic_iv,iv_model
from examples.projection_timing import problem_for, designs


def run():
    results=[]
    for name in ['no uptake','IV face','EM boundary','rare arm','weak overlap','five levels']:
        n=1000
        if name=='EM boundary':
            p,n,_=synthetic_iv(True)
            kind='em'
        else:
            _,kind,p,_=next(d for d in designs(100 if name in ('rare arm','weak overlap') else n)
                            if d[0]==name)
        x=np.random.default_rng(135).multinomial(n,p)
        if kind=='em':
            raw=np.repeat(list(product(range(2),repeat=3)),x,axis=0)
            problem=iv_model(pd.DataFrame(raw,columns=list("ZDY")),False)
        else:
            problem=problem_for(kind,x)
        fn=estimate if kind in ('iv','em','mediation') else ordinary_fit
        reference,_,rate,_,_=subsamples(kind,x,np.random.default_rng(7),True,fn)
        start=perf_counter()
        r=problem.solve(ci=True,ci_method='kl_subsampling',seed=7,verbose_result=False,
                        maxtime=2)
        t=perf_counter()-start
        print(name,r['status'],r.get('repaired_draws'),r.get('unresolved_draws'),
              reference,r['outer'],flush=True)
        results.append(dict(case=name,status=r['status'],compiled_seconds=t,
                            repairs=r.get('repaired_draws'),unresolved=r.get('unresolved_draws'),
                            expected_repairs=round(rate*1000),
                            error=max(abs(reference-r['outer'])) if r['outer'] else np.nan))
        pd.DataFrame(results).to_csv('reports/ci-verify.csv',index=False)


if __name__=='__main__':
    run()
