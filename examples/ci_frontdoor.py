"""Complete the paired front-door sample with time-limited direct KL."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from examples.ci_paired import REPS,collect
from examples.kl_stress import solve
from examples.nonlinear_projection import design


def run(i):
    # Use the same data generator as the other three methods.
    import examples.kl_stress as stress
    from unittest.mock import patch
    rng = np.random.default_rng(43026)
    _, _, p, truth = design('frontdoor')
    counts = rng.multinomial(1000, p, size=REPS)
    out=[]
    for j in range(i,REPS,40):
        class Replay:
            def multinomial(self,n,probs):
                assert n==1000 and np.allclose(probs,p)
                return counts[j]
        with patch.object(stress.np.random,'default_rng',return_value=Replay()):
            r=solve('frontdoor',j,True,.25)
        row=collect('frontdoor','KL',[[r['lo'],r['hi']]],[truth,truth],r['seconds'],
                    gap=max(r['lo_primal']-r['lo'],r['hi']-r['hi_primal']),
                    inner_cover=r['lo_primal']<=truth<=r['hi_primal'])
        row['draw']=j
        row['optimal']=r['lo_status']==r['hi_status']=='optimal'
        out.append(row)
    return pd.concat(out)


if __name__=='__main__':
    with ProcessPoolExecutor(12) as pool:
        pd.concat(pool.map(run,range(40))).sort_values('draw').to_csv(
            'reports/ci-frontdoor.csv',index=False)
