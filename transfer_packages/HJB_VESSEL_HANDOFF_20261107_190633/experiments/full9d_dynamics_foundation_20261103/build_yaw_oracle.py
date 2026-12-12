#!/usr/bin/env python3
"""Precompute the ground-truth best yaw sign, so training can score the POLICY.

WHY. The value gates are blind to the thing this project cares about. Measured
on three checkpoints: mean abs error 0.310 / 0.317 / 0.318 - identical to within
0.01 m - while the commanded turn direction ranged 84.3% / 71.7% / 58.7%. A
run can therefore be tracked, checkpointed and declared best on value while its
policy collapses. `best_by_reference.pt` did exactly that.

The fix is cheap because of an asymmetry nobody exploited: in the turn-direction
test the EXPENSIVE part (rollouts for both committed yaw signs, with the evader
best-responding over a fixed-angle sweep) does not depend on the network. Only
the final sign comparison does. So the oracle is computed once here, and at
checkpoint time scoring the policy is one batched forward+gradient pass.

Output: states (n,9), best_sign (n,), margin (n,) in metres.
Indifferent states (margin < tol) are dropped, so the stored set is exactly the
states with a real answer.

LIMITS, unchanged and important: the pursuer is restricted to a FIXED yaw sign
and the evader to a FIXED thrust angle, and this is the same restricted-strategy
family as the labels and the reference table. This measures consistency with our
teacher, not correctness.
"""
import argparse, json, math
from pathlib import Path

import numpy as np
import torch

from hydrodynamics import damping
from config import (M11, M22, M33, M23, M32, DELTA, DAMP_SIGN,
                    FMAX, ALPHA_U, ALPHA_R)

ap = argparse.ArgumentParser()
ap.add_argument('--dt', type=float, default=0.05)
ap.add_argument('--horizon', type=float, default=8.0)
ap.add_argument('--evader-angles', type=int, default=24)
ap.add_argument('--tol', type=float, default=0.02)
ap.add_argument('--u0', type=float, default=0.8)
ap.add_argument('--out', default='yaw_oracle.npz')
a = ap.parse_args()

EA = np.linspace(0, 2*math.pi, a.evader_angles + 1)[:-1]
NA = len(EA)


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


def rk4(S, TAU, dt):
    k1 = deriv(S, TAU); k2 = deriv(S + .5*dt*k1, TAU)
    k3 = deriv(S + .5*dt*k2, TAU); k4 = deriv(S + dt*k3, TAU)
    Q = S + dt*(k1 + 2*k2 + 2*k3 + k4)/6
    Q[:, 2] = np.arctan2(np.sin(Q[:, 2]), np.cos(Q[:, 2]))
    return Q


def ellipse(th):
    return np.stack([FMAX + ALPHA_U*np.cos(th), ALPHA_R*np.sin(th)], 1)


def min_sep(d, h, b, sign):
    br = math.radians(b)
    P = np.tile([0, 0, 0, a.u0, 0, 0.], (NA, 1)).astype(float)
    E = np.tile([d*math.cos(br), d*math.sin(br), math.radians(h), a.u0, 0, 0.],
                (NA, 1)).astype(float)
    tp = ellipse(np.full(NA, sign*math.pi/2)); te = ellipse(EA)
    m = np.full(NA, 1e9)
    for _ in range(int(round(a.horizon/a.dt))):
        P = rk4(P, tp, a.dt); E = rk4(E, te, a.dt)
        m = np.minimum(m, np.hypot(E[:, 0]-P[:, 0], E[:, 1]-P[:, 1]))
    return float(m.max())            # evader keeps its best fixed angle


import os
if os.environ.get('YAW_ORACLE_FINAL'):
    # THIRD grid, disjoint from both the training grid and the held-out grid.
    # Needed because the held-out grid has now been used to CHOOSE among
    # candidate ensembles, which makes it a selection set rather than a test
    # set. This grid is touched exactly once, for the final verdict.
    DIST = (3.25, 4.75, 5.75, 6.5, 7.5, 8.5)
    HEAD = tuple(int(round(22.5*k + 5.625)) for k in range(16))
    BEAR = (-45, -25, -5, 0, 5, 25, 45)
elif os.environ.get('YAW_ORACLE_HELDOUT'):
    # Disjoint grid: ranges between the training ranges, headings offset by
    # half a step, bearings interleaved. Used to get an UNBIASED estimate,
    # because best_by_policy.pt is selected on the training grid and its
    # in-sample maximum over ~20 checkpoints is biased upward.
    DIST = (2.75, 3.5, 4.5, 5.5, 7., 9.)
    HEAD = tuple(int(round(22.5*k + 11.25)) for k in range(16))
    # Bearing 0 MUST be present. It is the symmetry axis and the project's core
    # failure mode, and a held-out grid without it is systematically optimistic:
    # the first version omitted it and produced held-out scores ABOVE in-sample
    # ones, which made the two incomparable and inflated an apparent "selection
    # bias". Bearing cannot be offset the way d and h can - 0 is 0 - so
    # disjointness is carried by range and heading instead.
    BEAR = (-50, -30, -10, 0, 10, 30, 50)
else:
    DIST = (2.5, 3., 4., 5., 6., 8.)
    HEAD = tuple(int(round(22.5*k) ) for k in range(16))
    BEAR = (-60, -40, -20, 0, 20, 40, 60)

Z, SGN, MAR, META = [], [], [], []
skipped = 0
for d in DIST:
    for h in HEAD:
        for b in BEAR:
            mp, mm = min_sep(d, h, b, 1), min_sep(d, h, b, -1)
            if abs(mp - mm) < a.tol:
                skipped += 1
                continue
            br = math.radians(b)
            z = np.zeros(9)
            z[0] = d*math.cos(br); z[1] = d*math.sin(br)
            z[2] = math.radians(h); z[3] = a.u0; z[5] = a.u0
            Z.append(z); SGN.append(1 if mp < mm else -1)
            MAR.append(abs(mp - mm)); META.append((d, h, b))
    print(f'  d={d} done, kept {len(Z)}', flush=True)

Z = np.array(Z); SGN = np.array(SGN, dtype=np.int8); MAR = np.array(MAR)
META = np.array(META, dtype=float)
np.savez_compressed(a.out, states=Z, best_sign=SGN, margin=MAR, meta=META,
                    info=json.dumps(dict(
                        plant=str(Path(damping.__globals__['__file__']).parent),
                        dt=a.dt, horizon=a.horizon, evader_angles=a.evader_angles,
                        u0=a.u0, tol=a.tol, skipped_indifferent=skipped,
                        grid=dict(dist=list(DIST), head=list(HEAD), bear=list(BEAR)),
                        method='pursuer commits +/-max yaw; evader best fixed '
                               'thrust-ellipse angle; pursuer prefers smaller min separation',
                        caveat='restricted strategies both sides; same family as the '
                               'labels and the reference table - consistency, not correctness')))
print(f'\n{len(Z)} decided states (skipped {skipped} indifferent) -> {a.out}')
print(f'margin: min {MAR.min():.3f}  median {np.median(MAR):.3f}  max {MAR.max():.3f} m')
print(f'sign balance: +1 {int((SGN>0).sum())}  -1 {int((SGN<0).sum())}')
