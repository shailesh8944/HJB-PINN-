#!/usr/bin/env python3
"""Checks X1-X8 for the encirclement game (DERIVATION.md section 8).

The 21D model (state layout, l, g_PP) is loaded from DR2's verify_derivation.py (model section only).
Usage: python3 verify_encirclement.py   -> prints a table and writes results.json
"""
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DR2 = HERE.parents[0] / 'four_vessel_derivation_20261208' / 'verify_derivation.py'
_src = DR2.read_text(); _cut = _src.index('# ---------------------------------------------------------------- W1')
M = {'__file__': str(DR2), '__name__': 'dr2_model'}
exec(compile(_src[:_cut], str(DR2), 'exec'), M)
ell, gpp, wrap = M['ell21'], M['g21'], M['wrap']
RC, RPP = M['RC'], M['RPP']
rng = np.random.default_rng(20261209)
results = {}

def record(cid, value, passed, note=''):
    results[cid] = dict(value=float(value), passed=bool(passed), note=note)
    print(f"{cid:3s} {'PASS' if passed else 'FAIL'}  {value:10.3e}  {note}")

# ---------------------------------------------------------------- escape function (DERIVATION.md section 1)
def cross(x, y): return x[..., 0]*y[..., 1] - x[..., 1]*y[..., 0]

def gesc_pts(e, a, b, c):
    s = np.sign(cross(b - a, c - a)); s = np.where(s == 0, 1.0, s)
    h = [cross(Q - P, e - P)/np.linalg.norm(Q - P, axis=-1) for P, Q in ((a, b), (b, c), (c, a))]
    return -np.min(np.stack([s*x for x in h]), 0)

def gesc(z):
    a = np.zeros((len(z), 2)); return gesc_pts(z[:, 0:2], a, z[:, 2:4], z[:, 4:6])

def gfull(z): return np.maximum(gpp(z), gesc(z))

def sample_z(n):
    lo = [-14]*6 + [-np.pi]*3 + [-0.2, -0.6, -1.5]*4; hi = [14]*6 + [np.pi]*3 + [1.2, 0.6, 1.5]*4
    return rng.uniform(lo, hi, (n, 21))

# ---------------------------------------------------------------- X1 inside test vs barycentric, distance
n = 200000; z = sample_z(n)
h = n//2                                       # half: put E within 1e-3 m of a random edge
k = rng.integers(0, 3, h); V = [np.zeros((n, 2)), z[:, 2:4], z[:, 4:6]]
P = np.stack(V, 1)[np.arange(h), k]; Q = np.stack(V, 1)[np.arange(h), (k + 1) % 3]
lam = rng.uniform(0.05, 0.95, h); u = Q - P; nrm = np.stack([-u[:, 1], u[:, 0]], 1)/np.linalg.norm(u, axis=1)[:, None]
z[:h, 0:2] = P + lam[:, None]*u + rng.uniform(-1e-3, 1e-3, h)[:, None]*nrm
e, b, c = z[:, 0:2], z[:, 2:4], z[:, 4:6]
det = cross(b, c); l1 = cross(e, c)/det; l2 = cross(b, e)/det        # e = l1 b + l2 c (a = 0)
inside_bary = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
g = gesc(z); sign_bad = int(((g <= 0) != inside_bary).sum())
def seg_dist(p, A, B):
    t = np.clip(((p - A)*(B - A)).sum(1)/((B - A)**2).sum(1), 0, 1)
    return np.linalg.norm(p - (A + t[:, None]*(B - A)), axis=1)
zero = np.zeros_like(e)
dseg = np.minimum.reduce([seg_dist(e, zero, b), seg_dist(e, b, c), seg_dist(e, c, zero)])
ins = inside_bary & (g <= 0)
derr = np.abs(-g[ins] - dseg[ins]).max()
record('X1', sign_bad, sign_bad == 0 and derr < 1e-12,
       f'sign disagreements {sign_bad} of {n} (half within 1e-3 m of an edge); inside distance error {derr:.1e}')

# ---------------------------------------------------------------- X2 symmetries and world frame
SIG = list(range(21))
for a_, b_ in ((2, 4), (3, 5), (7, 8), (12, 15), (13, 16), (14, 17)): SIG[a_], SIG[b_] = b_, a_
def Pi(z):
    c_, s_ = np.cos(z[:, 7]), np.sin(z[:, 7])
    def rT(x, y): return c_*x + s_*y, -s_*x + c_*y
    o = z.copy()
    o[:, 0], o[:, 1] = rT(z[:, 0] - z[:, 2], z[:, 1] - z[:, 3]); o[:, 2], o[:, 3] = rT(-z[:, 2], -z[:, 3])
    o[:, 4], o[:, 5] = rT(z[:, 4] - z[:, 2], z[:, 5] - z[:, 3])
    o[:, 6] = wrap(z[:, 6] - z[:, 7]); o[:, 7] = wrap(-z[:, 7]); o[:, 8] = wrap(z[:, 8] - z[:, 7])
    o[:, 9:12], o[:, 12:15] = z[:, 12:15], z[:, 9:12]
    return o
Sd = np.array([1, -1, 1, -1, 1, -1, -1, -1, -1] + [1, -1, -1]*4, float)
z = sample_z(50000); g0 = gesc(z)
e2 = max(np.abs(gesc(z*Sd) - g0).max(), np.abs(gesc(z[:, SIG]) - g0).max(), np.abs(gesc(Pi(z)) - g0).max())
Wp = rng.uniform(-8, 8, (50000, 4, 2)); psi1 = rng.uniform(-np.pi, np.pi, 50000)     # world: P1, P2, P3, E
c1, s1 = np.cos(psi1), np.sin(psi1)
def rot(d): return np.stack([c1*d[:, 0] + s1*d[:, 1], -s1*d[:, 0] + c1*d[:, 1]], 1)
zw = np.zeros((50000, 21)); zw[:, 0:2] = rot(Wp[:, 3] - Wp[:, 0]); zw[:, 2:4] = rot(Wp[:, 1] - Wp[:, 0])
zw[:, 4:6] = rot(Wp[:, 2] - Wp[:, 0])
e2w = np.abs(gesc(zw) - gesc_pts(Wp[:, 3], Wp[:, 0], Wp[:, 1], Wp[:, 2])).max()
record('X2', max(e2, e2w), max(e2, e2w) < 1e-12, f'invariance under S, sigma, Pi {e2:.1e}; P1 frame vs world {e2w:.1e}')

# ---------------------------------------------------------------- X3 continuity through collinear pursuers
ns = 2000; steps = np.arange(-1000, 1001)*1e-6                    # P3 crosses the P1-P2 line, 1e-6 m steps
L = rng.uniform(2, 8, ns); ang = rng.uniform(0, 2*np.pi, ns); dirn = np.stack([np.cos(ang), np.sin(ang)], 1)
q2 = L[:, None]*dirn; nrm = np.stack([-dirn[:, 1], dirn[:, 0]], 1)
lam = np.where(rng.random(ns) < .5, rng.uniform(-2.5, -1.5, ns), rng.uniform(1.5, 2.5, ns))/L   # P3 beyond P1 or past P2
lam = np.where(lam > 0, 1 + lam, lam)                                                           # keep >= 1.5 m from both
mid = q2/2; eE = mid + rng.uniform(-3, 3, (ns, 2))
jump = 0.0
for i in range(ns):
    q3 = (lam[i]*q2[i])[None] + steps[:, None]*nrm[i][None]
    gg = gesc_pts(np.repeat(eE[i][None], len(steps), 0), np.zeros((len(steps), 2)), np.repeat(q2[i][None], len(steps), 0), q3)
    jump = max(jump, np.abs(np.diff(gg)).max())
record('X3', jump, jump <= 1e-5, f'largest g_esc change per 1e-6 m step while P3 crosses the P1-P2 line ({ns} scenes, E within 3 m of the P1-P2 midpoint)')

# ---------------------------------------------------------------- X4 recursion with terminal g vs outcome
def outcome(Ls, Gs):
    run = np.maximum.accumulate(Gs)
    return min(min(max(Ls[k], run[k]) for k in range(len(Ls))), run[-1])
def recursion(Ls, Gs):
    v = Gs[-1]
    for k in range(len(Ls) - 2, -1, -1): v = max(Gs[k], min(Ls[k], v))
    return v
mism = 0
for _ in range(10000):
    N = rng.integers(1, 30); Ls = rng.normal(size=N); Gs = rng.normal(size=N)
    mism += outcome(Ls, Gs) != recursion(Ls, Gs)
cases = {
    'contained to the end, never captured':   ([3, 2, 1], [-1, -1, -1], True),
    'escape, then a pursuer reaches E':       ([3, 1, -0.1], [-1, 0.2, -1], False),
    'capture and escape at the same instant': ([3, -0.1], [-1, 0.2], False),
    'capture while contained':                ([3, -0.1, 5], [-1, -1, 0.5], True),
    'escape at the final instant':            ([3, 2, 1], [-1, -1, 0.1], False),
    'pursuer collision before capture':       ([2, -0.5], [0.3, -1], False),
    'g = 0 at the end counts as contained':   ([2, 2], [-1, 0.0], True),
}
bad = [k for k, (Ls, Gs, exp) in cases.items() if (recursion(Ls, Gs) <= 0) != exp]
record('X4', mism, mism == 0 and not bad, f'recursion vs outcome mismatches; event cases failed: {bad or "none"}')

# ---------------------------------------------------------------- X5 value structure
n5 = 100000; z = sample_z(n5); Lv, Gv = ell(z), gfull(z)
Nn = np.abs(rng.normal(size=n5))*3; tt = -rng.uniform(1e-3, 3, n5)
def struct(Lv, Gv, N, t): return np.maximum(Gv, np.minimum(Lv, Gv + (-t)*N))
term = np.abs(struct(Lv, Gv, Nn, 0.0) - Gv).max()
Vs = struct(Lv, Gv, Nn, tt)
bounds = int((Vs < Gv).sum() + (Vs > np.maximum(Lv, Gv) + 1e-15).sum())
Vt = Gv + rng.uniform(0, 1, n5)*(np.maximum(Lv, Gv) - Gv)
Nrec = np.where(Vt > Gv, (Vt - Gv)/(-tt), 0.0)
comp = np.abs(struct(Lv, Gv, Nrec, tt) - Vt).max(); neg = int((Nrec < -1e-12).sum())
record('X5', max(term, comp), term == 0 and bounds == 0 and comp < 1e-9 and neg == 0,
       f'terminal exact ({term:.1e}); bound violations {bounds}; completeness {comp:.1e}; negative N {neg}')

# ---------------------------------------------------------------- X6 Lipschitz bound
z = sample_z(20000)
keep = np.minimum.reduce([np.hypot(*z[:, 2:4].T), np.hypot(*z[:, 4:6].T), np.hypot(*(z[:, 2:4] - z[:, 4:6]).T)]) >= RPP
z = z[keep][:5000]; hstep = 1e-6; grad = np.zeros((len(z), 6))
for j in range(6):
    dz = np.zeros(21); dz[j] = hstep
    grad[:, j] = (gesc(z + dz) - gesc(z - dz))/(2*hstep)
gn = np.linalg.norm(grad, axis=1)
Dmax = np.max(np.stack([np.hypot(*(z[:, 0:2] - v).T) for v in (np.zeros((len(z), 2)), z[:, 2:4], z[:, 4:6])]), 0)
ratio = (gn/(1 + 2*Dmax/RPP)).max()
record('X6', ratio, ratio <= 1.0, f'max |grad g_esc| / (1 + 2D/R_PP) over {len(z)} clear scenes (<= 1 passes)')

# ---------------------------------------------------------------- X7 start scenarios
sys.path.insert(0, str(HERE.parents[0] / 'multi_pursuer_sampling_20261208'))
import sampler as SM
rows, meta, err7, fit_bad, rot_err = [], [], 0.0, 0, 0.0
for side in (3, 4, 5, 6, 7, 8):
    R = side/math.sqrt(3)                                      # circumradius
    for hd in (0, 15, 30, 45, 60):
        Wd = np.array([[R*math.cos(math.radians(90 + 120*k)), R*math.sin(math.radians(90 + 120*k))] for k in range(3)] + [[0, 0]])
        psi = np.array([math.atan2(-Wd[k, 1], -Wd[k, 0]) for k in range(3)] + [0.0])
        psi[3] = psi[0] + math.pi + math.radians(hd)           # 0 deg = facing directly at P1
        states = []
        for first in range(3):                                 # the same scene seen with each pursuer as "P1"
            order = [first, (first + 1) % 3, (first + 2) % 3, 3]
            W = Wd[order][None]; ps = psi[order][None]
            pos, angs = SM.to_rel(W, ps, 3)
            states.append(np.concatenate([pos, angs, np.zeros((1, 12))], 1)[0])
            fit_bad += int(not SM.fits(W, ps, 3, SM.POS_BOX)[0])
        S = np.array(states)
        exp = np.array([R - RC, RPP - side, -side/(2*math.sqrt(3))])
        got = np.stack([ell(S), gpp(S), gesc(S)], 1)
        err7 = max(err7, np.abs(got - exp).max()); rot_err = max(rot_err, np.abs(got - got[0]).max())
        rows.append(S[0].tolist()); meta.append(dict(side_m=side, evader_heading_deg=hd, ell=exp[0], g_pp=exp[1], g_esc=exp[2]))
(HERE/'start_scenarios.json').write_text(json.dumps(dict(
    layout='DR2 21D: [q_E, q_2, q_3, theta_E, theta_2, theta_3, nu_1, nu_2, nu_3, nu_E], P1 frame, all at rest',
    scenarios=[dict(m, z=r) for m, r in zip(meta, rows)]), indent=1) + '\n')
record('X7', max(err7, rot_err), err7 < 1e-12 and rot_err < 1e-12 and fit_bad == 0,
       f'30 scenarios: formula error {err7:.1e}; 120-deg relabelling {rot_err:.1e}; not fitting the box {fit_bad}')

# ---------------------------------------------------------------- X8 SD1 coverage of the escape band (information)
zs, tags, _ = SM.sample_states(200000, 3, np.random.default_rng(20261211))
gs = gesc(zs)
cov = dict(inside=float(np.mean(gs <= 0)), escape_band=float(np.mean(np.abs(gs) <= .5)),
           inside_and_clear=float(np.mean((gs <= 0) & (gpp(zs) <= 0))))
results['X8'] = dict(value=cov['escape_band'], passed=True, note='information only', coverage=cov)
print(f"X8  INFO  inside {cov['inside']:.4f}; |g_esc| <= 0.5: {cov['escape_band']:.4f}; inside and pursuers clear: {cov['inside_and_clear']:.4f}")

(HERE/'results.json').write_text(json.dumps(dict(checks=results, seed=20261209, R_c=RC, R_PP=RPP,
    all_passed=all(r['passed'] for r in results.values())), indent=2) + '\n')
print('\nALL PASS' if all(r['passed'] for r in results.values()) else '\nSOME CHECKS FAILED')
