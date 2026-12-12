#!/usr/bin/env python3
"""Turn-direction test, v2: enough states to actually decide the gate.

WHY v2 EXISTS. v1 evaluates 48 states, skips the ~20 that are genuinely
indifferent, and reports a percentage over the remaining 28. At p ~ 0.7 the
binomial standard error on n = 28 is +-8.7 PERCENTAGE POINTS. Measured on one
run's checkpoints, v1 returned 64.3, 71.4, 57.1, 71.4, 92.9, 71.4 - a 36-point
spread that is almost entirely sampling noise. It cannot resolve an 85% gate,
and it cannot tell two checkpoints apart. Conclusions were drawn from it anyway,
including by me; this is the instrument fix.

CHANGES
  - grid: 6 ranges x 16 headings x 7 bearings = 672 states (was 2 x 8 x 3 = 48)
  - evader sweep 24 fixed angles (was 12), so the best response is tighter
  - reports a Wilson 95% interval, so the number comes with a resolution
  - reports MARGIN-WEIGHTED accuracy as well as the raw count: a state where the
    two yaw choices differ by 0.8 m matters more than one differing by 0.03 m,
    and the raw count treats them identically
  - breaks the score down by |bearing|, because v1's failures were all at
    bearing 0 (the near-symmetric geometry) and that signal was being averaged
    away

UNCHANGED, and still the point: the pursuer COMMITS to +max or -max yaw for the
whole rollout; the evader best-responds with its best fixed thrust-ellipse
angle; the pursuer prefers the smaller resulting minimum separation; compare
with the sign the network commands.

LIMITS, stated plainly. Both players use restricted strategies, so this is not
the game-optimal answer, and it is built from the SAME restricted-strategy
rollout family as the labels and the reference table. A network trained on those
labels and scored here shares their bias - this measures consistency with our
teacher, not correctness. Chance = 50%.
"""

import argparse, json, math
from pathlib import Path

import numpy as np
import torch

from hydrodynamics import damping
from controlled_tests import load_model
from value_network import value_and_grads
from vessel_dynamics import optimal_controls
from equivariant_value import EquivariantValue
from config import (M11, M22, M33, M23, M32, DELTA, DAMP_SIGN,
                    FMAX, ALPHA_U, ALPHA_R)

ap = argparse.ArgumentParser()
ap.add_argument('checkpoint')
ap.add_argument('--plain', action='store_true', help='do not wrap in EquivariantValue')
ap.add_argument('--tol', type=float, default=0.02, help='skip states this close to indifferent')
ap.add_argument('--dt', type=float, default=0.05)
ap.add_argument('--horizon', type=float, default=8.0)
ap.add_argument('--evader-angles', type=int, default=24)
a = ap.parse_args()
DT, T = a.dt, a.horizon
EVADER_ANGLES = np.linspace(0, 2*math.pi, a.evader_angles + 1)[:-1]


def nu_dot(NU):
    t = torch.as_tensor(NU, dtype=torch.float64)
    X, Y, N = damping(t[:, 0], t[:, 1], t[:, 2])
    b = DAMP_SIGN*torch.stack((X, Y, N), 1).numpy()
    return np.stack([b[:, 0]/M11,
                     (M33*b[:, 1] - M23*b[:, 2])/DELTA,
                     (-M32*b[:, 1] + M22*b[:, 2])/DELTA], 1)


def deriv(S, TAU):
    x, y, psi, u, v, r = S.T
    acc = nu_dot(S[:, 3:])
    return np.stack([u*np.cos(psi) - v*np.sin(psi),
                     u*np.sin(psi) + v*np.cos(psi), r,
                     acc[:, 0] + TAU[:, 0]/M11,
                     acc[:, 1] - M23*TAU[:, 1]/DELTA,
                     acc[:, 2] + M22*TAU[:, 1]/DELTA], 1)


def rk4(S, TAU):
    k1 = deriv(S, TAU); k2 = deriv(S + .5*DT*k1, TAU)
    k3 = deriv(S + .5*DT*k2, TAU); k4 = deriv(S + DT*k3, TAU)
    Q = S + DT*(k1 + 2*k2 + 2*k3 + k4)/6
    Q[:, 2] = np.arctan2(np.sin(Q[:, 2]), np.cos(Q[:, 2]))
    return Q


def ellipse(th):
    return np.stack([FMAX + ALPHA_U*np.cos(th), ALPHA_R*np.sin(th)], 1)


def min_sep(d, h, b, pursuer_sign):
    """Minimum separation with the pursuer at a fixed yaw sign, evader best-responding."""
    n = len(EVADER_ANGLES); br = math.radians(b)
    P = np.tile([0, 0, 0, .8, 0, 0.], (n, 1)).astype(float)
    E = np.tile([d*math.cos(br), d*math.sin(br), math.radians(h), .8, 0, 0.], (n, 1)).astype(float)
    tp = ellipse(np.full(n, pursuer_sign*math.pi/2)); te = ellipse(EVADER_ANGLES)
    m = np.full(n, 1e9)
    for _ in range(int(T/DT)):
        P = rk4(P, tp); E = rk4(E, te)
        m = np.minimum(m, np.hypot(E[:, 0]-P[:, 0], E[:, 1]-P[:, 1]))
    return float(m.max())          # evader picks its best fixed angle


base, _ = load_model(a.checkpoint, 'cpu')
model = base if a.plain else EquivariantValue(base)
model.eval()


def commanded_yaw(d, h, b):
    br = math.radians(b); z = torch.zeros(1, 9)
    z[0, 0] = d*math.cos(br); z[0, 1] = d*math.sin(br)
    z[0, 2] = math.radians(h); z[0, 3] = .8; z[0, 5] = .8
    _, _, g = value_and_grads(model, z, torch.full((1,), -10.))
    tp, _ = optimal_controls(g.detach())
    return float(tp[0, 1])


rows, agree, total, skipped = [], 0, 0, 0
DIST = (2.5, 3., 4., 5., 6., 8.)
HEAD = tuple(int(round(22.5*k)) for k in range(16))
BEAR = (-60, -40, -20, 0, 20, 40, 60)
print(f'grid: {len(DIST)}x{len(HEAD)}x{len(BEAR)} = {len(DIST)*len(HEAD)*len(BEAR)} states, '
      f'{a.evader_angles} evader angles', flush=True)
for d in DIST:
    for h in HEAD:
        for b in BEAR:
            mp, mm = min_sep(d, h, b, 1), min_sep(d, h, b, -1)
            if abs(mp - mm) < a.tol:
                skipped += 1; continue
            best = 1 if mp < mm else -1
            tau = commanded_yaw(d, h, b)
            ok = (best == (1 if tau > 0 else -1))
            total += 1; agree += ok
            rows.append(dict(d=d, h=h, b=b, min_plus=mp, min_minus=mm,
                             best=best, net_tau_r=tau, agree=bool(ok)))

def wilson(k, n, z=1.96):
    if n == 0:
        return (0., 0.)
    p = k/n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    hw = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return (max(0., c-hw), min(1., c+hw))


print(f'checkpoint: {a.checkpoint}')
pct = 100*agree/max(total, 1)
lo, hi = wilson(agree, total)
print(f'\nAGREEMENT: {agree}/{total} = {pct:.1f}%   '
      f'95% CI [{100*lo:.1f}, {100*hi:.1f}]   (chance = 50%)')
print(f'resolution: +-{100*(hi-lo)/2:.1f} points. A gate at 85% is decidable only '
      f'if the interval excludes it.')
print(f'skipped as indifferent (<{a.tol} m): {skipped}')

w = np.array([abs(r['min_plus']-r['min_minus']) for r in rows])
ok = np.array([r['agree'] for r in rows], dtype=float)
if w.sum() > 0:
    print(f'margin-weighted agreement: {100*float((w*ok).sum()/w.sum()):.1f}%  '
          f'(weights each state by how much the two yaw choices actually differ)')

print('\nby |bearing| - v1 showed every failure at bearing 0, the near-symmetric'
      ' geometry where V is flattest:')
for ab in sorted({abs(r['b']) for r in rows}):
    sub = [r for r in rows if abs(r['b']) == ab]
    k = sum(r['agree'] for r in sub)
    l2, h2 = wilson(k, len(sub))
    mag = np.mean([abs(r['net_tau_r']) for r in sub])
    print(f'  |b|={ab:3d}: {k:4d}/{len(sub):4d} = {100*k/len(sub):5.1f}%  '
          f'CI [{100*l2:5.1f},{100*h2:5.1f}]  mean |commanded| {mag:.3f} of 2.650')

print('\nby range:')
for d in sorted({r['d'] for r in rows}):
    sub = [r for r in rows if r['d'] == d]
    k = sum(r['agree'] for r in sub)
    print(f'  d={d:4.1f}: {k:4d}/{len(sub):4d} = {100*k/len(sub):5.1f}%')

Path(a.checkpoint).with_name('turn_direction_v2.json').write_text(
    json.dumps(dict(checkpoint=a.checkpoint, agreement=agree, total=total,
                    percent=pct, ci95=[100*lo, 100*hi], skipped=skipped,
                    margin_weighted=float((w*ok).sum()/w.sum()) if w.sum() else None,
                    grid=dict(dist=list(DIST), head=list(HEAD), bear=list(BEAR),
                              evader_angles=a.evader_angles),
                    rows=rows), indent=2)+'\n')
