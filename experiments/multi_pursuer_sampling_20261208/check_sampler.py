#!/usr/bin/env python3
"""Pre-registered checks S1-S10 for sampler.py (DESIGN.md section 6), for 15D and 21D.

l, g and the dynamics come from DR1 (15D) and DR2 (21D) verification code, loaded as references.
Usage: python3 check_sampler.py   -> prints tables and writes results.json
"""
import json, math
from pathlib import Path
import numpy as np
from scipy.stats import ks_2samp
import sampler as SM

HERE = Path(__file__).resolve().parent
DR2 = HERE.parents[0] / 'four_vessel_derivation_20261208' / 'verify_derivation.py'
_src = DR2.read_text(); _cut = _src.index('# ---------------------------------------------------------------- W1')
M = {'__file__': str(DR2), '__name__': 'dr2_model'}
exec(compile(_src[:_cut], str(DR2), 'exec'), M)
D1 = M['D1']
FMAX, AU, AR = M['FMAX'], M['AU'], M['AR']
assert (M['RC'], M['RPP']) == (SM.R_C, SM.R_PP)

def ell(z, N): return D1['ell'](z) if N == 2 else M['ell21'](z)
def gcon(z, N): return D1['gcon'](z) if N == 2 else M['g21'](z)
def dists(z, N):
    qE = z[:, 0:2]; P = [np.zeros_like(qE)] + [z[:, 2*j:2*j+2] for j in range(1, N)]
    return np.stack([np.hypot(*(qE - p).T) for p in P], 1)
def rhs(z, T, N):
    if N == 2: return D1['f15'](z, T[1], T[2], T['E'])
    return M['f21'](z, T)

def lo_hi(N):
    L = SM.layout(N); lo = np.empty(L['dim']); hi = np.empty(L['dim'])
    lo[L['pos']], hi[L['pos']] = -SM.POS_BOX, SM.POS_BOX
    lo[L['ang']], hi[L['ang']] = -np.pi, np.pi
    for k in range(N + 1):
        s = L['nu'](k); lo[s], hi[s] = SM.NU_LO, SM.NU_HI
    return lo, hi

out = {}
for N in (2, 3):
    D = 6*N + 3; L = SM.layout(N); lo, hi = lo_hi(N); n = 200000
    rng = np.random.default_rng(20261208 + N)
    z, tags, far = SM.sample_states(n, N, rng, t_stage=3.0)
    zu, _, _ = SM.sample_states(n, N, rng, shares=dict(U=1.0))
    res = {}
    def rec(cid, value, passed, note=''):
        res[cid] = dict(value=float(value), passed=bool(passed), note=note)
        print(f"{D}D {cid:4s} {'PASS' if passed else 'FAIL'}  {value:9.4f}  {note}")

    vel_ok = all(((z[:, L['nu'](k)] >= SM.NU_LO - 1e-12) & (z[:, L['nu'](k)] <= SM.NU_HI + 1e-12)).all()
                 for k in range(N + 1))
    s1 = (z.shape == (n, D) and np.isfinite(z).all() and (np.abs(z[:, L['pos']]) <= SM.POS_BOX).all()
          and (np.abs(z[:, L['ang']]) <= np.pi + 1e-12).all() and vel_ok)
    rec('S1', 1.0 if s1 else 0.0, s1, f'shape {z.shape}, finite, in box')

    def fractions(zz):
        l, g, d = ell(zz, N), gcon(zz, N), np.sort(dists(zz, N), 1)
        f = dict(cap=np.mean(np.abs(l) <= .5), clr=np.mean(np.abs(g) <= .5),
                 cont=np.mean((np.abs(g) <= .5) & (l <= 3)),
                 kink=np.mean((d[:, 1] - d[:, 0] <= .3) & (d[:, 0] <= 8)))
        if N == 3: f['kink3'] = np.mean((d[:, 2] - d[:, 0] <= .3) & (d[:, 0] <= 8))
        return f
    fs, fu = fractions(z), fractions(zu)
    out[f'{D}D_uniform_baseline'] = {k: float(v) for k, v in fu.items()}
    rec('S2', fs['cap'], fs['cap'] >= .15, f'capture band |l|<=0.5 (uniform baseline {fu["cap"]:.4f})')
    rec('S3', fs['clr'], fs['clr'] >= .15, f'clearance band |g|<=0.5 (uniform {fu["clr"]:.4f})')
    rec('S4', fs['cont'], fs['cont'] >= .05, f'contested |g|<=0.5 and l<=3 (uniform {fu["cont"]:.4f})')
    ok5 = fs['kink'] >= .10 and (N == 2 or fs['kink3'] >= .02)
    rec('S5', fs['kink'], ok5, f'kink d2-d1<=0.3 (uniform {fu["kink"]:.4f})'
        + (f'; three-way {fs["kink3"]:.4f} (uniform {fu["kink3"]:.4f})' if N == 3 else ''))

    nearest = np.argmin(dists(z, N), 1); share = np.bincount(nearest, minlength=N)/n
    rec('S6', np.abs(share - 1/N).max(), (np.abs(share - 1/N) <= .05).all(),
        f'closest-pursuer shares {np.round(share, 4).tolist()} (target {1/N:.3f} +/- 0.05)')

    pv = {'Y_E': ks_2samp(z[:, 1], -z[:, 1]).pvalue, 'theta_E': ks_2samp(z[:, L['ang'][0]], -z[:, L['ang'][0]]).pvalue}
    if N == 3:
        d = dists(z, N); q2, q3 = z[:, 2:4], z[:, 4:6]
        pv['d_2 vs d_3'] = ks_2samp(d[:, 1], d[:, 2]).pvalue
        pv['d_12 vs d_13'] = ks_2samp(np.hypot(*q2.T), np.hypot(*q3.T)).pvalue
        pv['theta_2 vs theta_3'] = ks_2samp(z[:, 7], z[:, 8]).pvalue
        pv['u_2 vs u_3'] = ks_2samp(z[:, 12], z[:, 15]).pvalue
    rec('S7', min(pv.values()), min(pv.values()) > 1e-3, 'KS p-values ' + ', '.join(f'{k} {v:.3f}' for k, v in pv.items()))

    tol = .05*(hi - lo)
    cov = ((z.min(0) <= lo + tol) & (z.max(0) >= hi - tol))
    ushare = np.mean(tags == 'U')
    rec('S8', ushare, cov.all() and ushare >= .19, f'coordinates covering both ends {int(cov.sum())}/{D}; U share {ushare:.4f}')

    dm = tags == 'D'; zD = z[dm]; fk = far[dm]
    if dm.any():
        W = np.zeros((dm.sum(), N + 1, 2))                       # pursuers 0..N-1, E = N, in P1 frame
        W[:, N] = zD[:, 0:2]
        for j in range(1, N): W[:, j] = zD[:, 2*j:2*j+2]
        reach = SM.CLOSING*3.0; okD = np.ones(len(zD), bool)
        for other in range(N + 1):
            dd = np.hypot(*(W[np.arange(len(zD)), fk] - W[:, other]).T)
            need = np.where(other == N, SM.R_C, SM.R_PP) + reach
            okD &= (other == fk) | (dd > need)
        rec('S9', okD.mean(), okD.all(), f'{dm.sum()} D samples (share {dm.mean():.4f}) beyond the 3 s reach bound')
    else:
        rec('S9', 0.0, False, 'no D samples')

    nl = 4000; zl, _, _ = SM.sample_states(nl, N, rng, interior=True)
    r = np.random.default_rng(5); fr = r.uniform(.2, 1.5, (N + 1, nl, 2)); ph = r.uniform(0, 2*np.pi, (N + 1, nl, 2))
    keys = list(range(1, N + 1)) + ['E']
    inside = np.ones(nl, bool); x = zl.copy(); dt = .02
    for k in range(int(round(3.0/dt))):
        a = np.sin(fr*k*dt + ph)
        T = {key: np.stack([FMAX + .9*AU*a[b, :, 0], .9*AR*a[b, :, 1]], 1) for b, key in enumerate(keys)}
        x = D1['rk4'](lambda s: rhs(s, T, N), x, dt)
        x[:, L['ang']] = SM.wrap(x[:, L['ang']])
        inside &= ((x >= lo - 1e-9) & (x <= hi + 1e-9)).all(1)
    rec('S10', inside.mean(), inside.mean() >= .95, f'label states inside the box after 3 s rollouts')
    out[f'{D}D'] = res
    out[f'{D}D_tag_shares'] = {t: float(np.mean(tags == t)) for t in SM.SHARES}

allp = all(c['passed'] for k, v in out.items() if k in ('15D', '21D') for c in v.values())
out['all_passed'] = allp
(HERE/'results.json').write_text(json.dumps(out, indent=2) + '\n')
print('\nALL PASS' if allp else '\nSOME CHECKS FAILED')
