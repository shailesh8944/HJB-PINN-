#!/usr/bin/env python3
"""Reference values at EVERY integer horizon, not just the final one.

Why this exists. `build_reference.py` tabulates V at a single horizon (15 s).
During a staged curriculum the network is at horizon 1, 2, ... 14 for most of
training, and scoring it against a 15 s table is a category error: the error is
large by construction, which (a) makes the whole climb unmeasurable and (b)
fired a false fail-fast. The single-horizon table flagged itself honestly via a
`comparable` flag, but fail-fast ignored it.

One rollout yields V at every horizon, because

    V(z, T) = min_{s in [0,T]} ell(x(s))

is a running minimum. So this costs the same as the single-horizon table and
turns the entire ladder into something that can be scored rung by rung.

Same restricted strategies and therefore the same caveat as the single-horizon
table: pursuer pure pursuit at full surge, evader best fixed thrust-ellipse
angle. A screen, not ground truth.
"""

import argparse, json, math
from pathlib import Path

import numpy as np
import torch

from hydrodynamics import damping, TA
from config import (M11, M22, M33, M23, M32, DELTA, DAMP_SIGN,
                    FMAX, ALPHA_U, ALPHA_R, R_COLLIDE)

ap = argparse.ArgumentParser()
ap.add_argument('--horizon', type=float, default=15.0)
ap.add_argument('--dt', type=float, default=0.05)
ap.add_argument('--evader-angles', type=int, default=36)
ap.add_argument('--out', default='reference_multi.json')
ap.add_argument('--record-every', type=float, default=1.0)
a = ap.parse_args()

EA = np.linspace(0, 2*math.pi, a.evader_angles + 1)[:-1]
N = len(EA)


def nu_dot(NU):
    t = torch.as_tensor(NU, dtype=torch.float64)
    X, Y, Nn = damping(t[:, 0], t[:, 1], t[:, 2])
    b = DAMP_SIGN*torch.stack((X, Y, Nn), 1).numpy()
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


TS = np.arange(a.record_every, a.horizon + 1e-9, a.record_every)


def reference_value(d, h, b, u0):
    """Best-response minimum separation minus the capture radius, at EVERY horizon.

    The evader picks its best fixed angle SEPARATELY per horizon - what is best
    over 3 s need not be best over 15 s - so the max over angles is taken inside
    the recording step, not once at the end.
    """
    br = math.radians(b)
    P = np.tile([0, 0, 0, u0, 0, 0.], (N, 1)).astype(float)
    E = np.tile([d*math.cos(br), d*math.sin(br), math.radians(h), u0, 0, 0.], (N, 1)).astype(float)
    te = ellipse(EA)
    m = np.full(N, 1e9)
    out, j = [], 0
    for k in range(int(round(a.horizon/a.dt))):
        los = np.arctan2(E[:, 1]-P[:, 1], E[:, 0]-P[:, 0])
        err = np.arctan2(np.sin(los - P[:, 2]), np.cos(los - P[:, 2]))
        P = rk4(P, ellipse(np.clip(err*3, -1, 1)*math.pi/2), a.dt)
        E = rk4(E, te, a.dt)
        m = np.minimum(m, np.hypot(E[:, 0]-P[:, 0], E[:, 1]-P[:, 1]))
        if j < len(TS) and (k+1)*a.dt >= TS[j] - 1e-9:
            out.append(float(m.max()) - R_COLLIDE)
            j += 1
    return out


DIST = [3., 4., 5., 6., 8., 10., 12.]   # extended: d>8 was previously unsupervised
HEAD = [0, 45, 90, 135, 180, 225, 270, 315]
BEAR = [-40, 0, 40]
SPEED = [0.0, 0.8]

rows = []
for u0 in SPEED:
    for d in DIST:
        for h in HEAD:
            for b in BEAR:
                rows.append(dict(d=d, h=h, b=b, u0=u0,
                                 V_ref_by_T=reference_value(d, h, b, u0)))

src = Path(damping.__globals__['__file__']).parent
meta = dict(plant=str(src), horizon_s=a.horizon, dt=a.dt,
            horizons=[float(t) for t in TS],
            evader_angles=a.evader_angles,
            parity=dict(Dy_u_absv=TA['Dy_u_absv'], Dn_u_absr=TA['Dn_u_absr']),
            method='pursuer pure-pursuit at full surge; evader best fixed thrust-ellipse '
                   'angle chosen per horizon',
            caveat='restricted strategies on BOTH sides - a screen, not the game value',
            n_states=len(rows), rows=rows)
Path(a.out).write_text(json.dumps(meta, indent=2)+'\n')

A = np.array([r['V_ref_by_T'] for r in rows])
print(f'plant  : {src.name}')
print(f'states : {len(rows)}   horizons: {len(TS)}  ({TS[0]:.0f}..{TS[-1]:.0f} s)')
print()
print('per-horizon screen (span at d=5, b=0, u0=0.8 - the metric that exposed the collapse):')
idx = [i for i, r in enumerate(rows) if r['d'] == 5. and r['b'] == 0 and r['u0'] == 0.8]
for j, t in enumerate(TS):
    col = A[idx, j]
    cap = int((A[:, j] < 0).sum())
    print(f'  T={t:5.1f}s  span {col.max()-col.min():6.3f}   mean V {A[:, j].mean():+7.3f}'
          f'   capture states {cap:3d}/{len(rows)}')
print(f'\nwrote {a.out}')
