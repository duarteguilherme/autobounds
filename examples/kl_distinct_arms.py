"""Pooled common-risk benchmark and genuinely distinct factorial interventions."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import kl_div
from scipy.stats import chi2

from autobounds.workflows.projection import clopper_pearson
from examples.kl_coverage_stress import single
from examples.kl_factorial_scale import solve


def population(obs, risks):
    """Sharp P(Y(1,B)=1) interval under arbitrary response dependence."""
    cells = obs.reshape(2, -1, 2)
    pb = cells.sum(axis=(0, 2))
    h = risks[len(pb):]
    lower = np.maximum(cells[1, :, 1], h + pb - 1)
    upper = np.minimum(pb-cells[1, :, 0], h)
    return lower.sum(), upper.sum()


def design(k, kind):
    """Each arm has a different risk. Observation samples have uniform assignments."""
    a = 2**k
    risks = np.linspace(.10, .85, a)
    natural = risks
    if kind == 'rare':
        risks = np.linspace(.006, .020, a)
        natural = risks
    elif kind == 'binding':
        # Success under each intervention occurs only among natural takers.
        natural = np.linspace(.2, .8, a)
        risks = natural/a
    elif kind == 'sparse':
        risks = np.linspace(.006, .020, a)
        natural = np.linspace(.20, .80, a)
    elif kind != 'regular':
        raise ValueError(kind)
    obs = np.c_[1-natural, natural].ravel()/a
    assert np.all(risks >= obs[1::2]-1e-14) and np.all(risks <= 1-obs[::2]+1e-14)
    return obs, risks


def cp_contains(data, trials, obs, risks, arm_n, include_obs):
    """Simultaneous CP coverage of the data law before projection."""
    a = len(risks)
    splits = 3*a-1 if include_obs else a
    lo, hi = clopper_pearson(trials, arm_n, splits)
    hits = ((lo <= risks) & (risks <= hi)).all(axis=1)
    if include_obs:
        while len(obs) > 1:
            parent = data[:, ::2]+data[:, 1::2]
            mass = obs[::2]+obs[1::2]
            lo, hi = clopper_pearson(data[:, 1::2], parent, splits)
            hits &= ((lo*mass <= obs[1::2]) & (obs[1::2] <= hi*mass)).all(axis=1)
            data, obs = parent, mass
    return hits


def run(task):
    k, kind, arm_n, obs_per_arm, seed, reps, use_kl = task
    rng = np.random.default_rng(seed)
    a = 2**k
    obs, risks = design(k, kind)
    truth = population(obs, risks)
    trials = rng.binomial(arm_n, risks, (reps, a))
    data = rng.multinomial(obs_per_arm*a, obs, size=reps)
    trial_score = (kl_div(trials, arm_n*risks)+kl_div(arm_n-trials, arm_n*(1-risks))).sum(axis=1)
    score = trial_score+kl_div(data, obs_per_arm*a*obs).sum(axis=1)
    if use_kl:
        arm_hits = trial_score <= chi2.isf(.05, a)/2
        joint_hits = score <= chi2.isf(.05, 3*a-1)/2
    else:
        arm_hits = cp_contains(data, trials, obs, risks, arm_n, False)
        joint_hits = cp_contains(data, trials, obs, risks, arm_n, True)
    frames = []
    for i, (x, y) in enumerate(zip(data, trials)):
        row = solve(k, x, np.c_[arm_n-y, y], use_kl)
        statuses = (row['lo_status'], row['hi_status'])
        valid = all(v in ('Solved', 'AlmostSolved') for v in statuses)
        empty = all(v in ('PrimalInfeasible', 'AlmostPrimalInfeasible') for v in statuses)
        covers = valid and row['lo'] <= truth[0]+1e-6 and row['hi'] >= truth[1]-1e-6
        witness = valid and row['lo_primal'] <= truth[0]+1e-6 and row['hi_primal'] >= truth[1]-1e-6
        frames.append(dict(case=kind, arms=a, seed=seed, draw=i, n_arm=arm_n,
                           n_obs=obs_per_arm*a, truth_lo=truth[0], truth_hi=truth[1],
                           experimental=arm_hits[i],
                           joint=joint_hits[i],
                           covered=covers, witness=witness, empty=empty,
                           unresolved=not (valid or empty),
                           width=row['hi']-row['lo'] if valid else np.nan,
                           seconds=row['seconds'], lo_status=statuses[0], hi_status=statuses[1]))
    return frames


def main(use_kl=True):
    pooled = []
    for m in [1, 4, 16, 64, 256, 1024]:
        n = 100*m
        p = .013
        kl, cp = single(n, p)
        draws = np.random.default_rng(1960+m).binomial(n, p, 50000)
        score = kl_div(draws, n*p)+kl_div(n-draws, n*(1-p))
        pooled.append(dict(sources=m, n=n, p=p, exact_kl=kl, exact_cp=cp,
                           simulated_kl=(score <= chi2.isf(.05, 1)/2).mean()))
    pd.DataFrame(pooled).to_csv('reports/kl-pooled-rerun.csv', index=False)
    jobs = []
    for k in (2, 4, 6, 8):
        for kind in ('regular', 'rare', 'binding', 'sparse'):
            if kind == 'sparse' and k < 8:
                continue
            for j in range(10):
                jobs.append((k, kind, 100, 100, 30300+len(jobs), 100))
    jobs = [job+(use_kl,) for job in jobs]
    tag = "kl" if use_kl else "cp"
    with ProcessPoolExecutor(10) as pool:
        frames = []
        for i, part in enumerate(pool.map(run, jobs)):
            frames.extend(part)
            if i % 10 == 9:
                print(i, part[0]['arms'], part[0]['case'], flush=True)
    df = pd.DataFrame(frames)
    df.groupby(['arms', 'case', 'n_arm', 'n_obs'], sort=False).agg(
        reps=('draw', 'size'), lo=('truth_lo','first'), hi=('truth_hi','first'),
        arm_region=('experimental','mean'), joint_region=('joint','mean'),
        causal=('covered','mean'), witness=('witness','mean'),
        empty=('empty','mean'), unresolved=('unresolved','mean'),
        mean_width=('width','mean'), median_seconds=('seconds','median')
    ).to_csv(f'reports/{tag}-distinct-arms.csv')
    df[~df.witness].to_csv(f'reports/{tag}-distinct-misses.csv', index=False)


def retry():
    """Replay unresolved KL optimizations with equivalent positive scalings."""
    import clarabel as cb
    from scipy import sparse as sp
    from examples.kl_factorial_scale import build

    rows = []
    for rec in pd.read_csv('reports/kl-distinct-misses.csv').itertuples():
        if not rec.unresolved:
            continue
        obs, risks = design(int(np.log2(rec.arms)), rec.case)
        rng = np.random.default_rng(rec.seed)
        y = rng.binomial(rec.n_arm, risks, (100, rec.arms))[rec.draw]
        x = rng.multinomial(rec.n_obs, obs, size=100)[rec.draw]
        c, mat, rhs, cones = build(int(np.log2(rec.arms)), x, np.c_[rec.n_arm-y, y], True)
        settings = cb.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        for side, sign, target in [('lo', 1, rec.truth_lo), ('hi', -1, rec.truth_hi)]:
            excess, point = np.inf, np.nan
            for factor in (10., .1, 100., 1.):
                res = cb.DefaultSolver(sp.csc_matrix((len(c), len(c))), sign*factor*c,
                                       mat, rhs, cones, settings).solve()
                if str(res.status) not in ('Solved', 'AlmostSolved'):
                    continue
                # Reconstruct feasible margins. Test the KL constraint and the
                # attainable endpoint from these margins independently.
                o = np.maximum(np.array(res.x[:2*rec.arms]), 0)
                o /= o.sum()
                h = np.clip(res.x[2*rec.arms:3*rec.arms], o[1::2], 1-o[::2])
                # Move slightly toward compatible empirical margins to avoid
                # accepting a witness on numerical tolerance alone.
                emp = x/rec.n_obs
                arm = np.clip(y/rec.n_arm, emp[1::2], 1-emp[::2])
                o = .9999*o+.0001*emp
                h = .9999*h+.0001*arm
                score = (kl_div(x, rec.n_obs*o).sum()+kl_div(y, rec.n_arm*h).sum()
                         +kl_div(rec.n_arm-y, rec.n_arm*(1-h)).sum())
                point = population(o, h)[int(sign < 0)]
                excess = score-chi2.isf(.05, 3*rec.arms-1)/2
                if excess < 0 and sign*(point-target) < 0:
                    break
            rows.append(dict(seed=rec.seed, draw=rec.draw, arms=rec.arms, side=side,
                             status=str(res.status), factor=factor, excess=excess,
                             point=point, target=target, margin=sign*(target-point)))
    return pd.DataFrame(rows)



if __name__ == '__main__':
    main()
    main(False)
    retry().to_csv('reports/kl-distinct-retry.csv', index=False)
