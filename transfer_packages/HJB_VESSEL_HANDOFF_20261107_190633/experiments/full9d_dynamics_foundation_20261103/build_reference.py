#!/usr/bin/env python3
"""Build a ground-truth reference table for the value function.

This is the instrument the project has never had. For two days every judgement
was made against structural properties - symmetry, HJI residual, terminal
condition, monotonicity - and a value function that was essentially V = ell
passed all of them. Only a comparison against actual values in metres exposes
that.

Method per state: the pursuer uses pure pursuit at full surge; the evader
sweeps a fixed thrust-ellipse angle and keeps its best. The resulting minimum
separation over the horizon gives

    V_ref = min_separation - R_COLLIDE

LIMITS, stated plainly. Both players use restricted strategies - the evader a
single fixed thrust angle, the pursuer a fixed pure-pursuit law - so this is
NOT the game-optimal value. A stronger evader raises V_ref; a stronger pursuer
lowers it. Treat it as an estimate with a few tenths of a metre of uncertainty.

That is enough, because the errors being chased are 3-4 m. It is not enough to
certify a checkpoint - that still needs a verified teacher.

Usage:
    python3 build_reference.py --horizon 15 --out reference_15s.json
Run with the intended plant's snapshot first on PYTHONPATH.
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
ap.add_argument('--out', default='reference.json')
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


def reference_value(d, h, b, u0):
    """Best-response minimum separation, minus the capture radius."""
    br = math.radians(b)
    P = np.tile([0, 0, 0, u0, 0, 0.], (N, 1)).astype(float)
    E = np.tile([d*math.cos(br), d*math.sin(br), math.radians(h), u0, 0, 0.], (N, 1)).astype(float)
    te = ellipse(EA)
    m = np.full(N, 1e9)
    for _ in range(int(a.horizon/a.dt)):
        los = np.arctan2(E[:, 1]-P[:, 1], E[:, 0]-P[:, 0])
        err = np.arctan2(np.sin(los - P[:, 2]), np.cos(los - P[:, 2]))
        P = rk4(P, ellipse(np.clip(err*3, -1, 1)*math.pi/2), a.dt)
        E = rk4(E, te, a.dt)
        m = np.minimum(m, np.hypot(E[:, 0]-P[:, 0], E[:, 1]-P[:, 1]))
    return float(m.max()) - R_COLLIDE          # evader keeps its best angle


DIST = [3., 4., 5., 6., 8.]
HEAD = [0, 45, 90, 135, 180, 225, 270, 315]
BEAR = [-40, 0, 40]
SPEED = [0.0, 0.8]

rows = []
for u0 in SPEED:
    for d in DIST:
        for h in HEAD:
            for b in BEAR:
                rows.append(dict(d=d, h=h, b=b, u0=u0, V_ref=reference_value(d, h, b, u0)))

src = Path(damping.__globals__['__file__']).parent
meta = dict(plant=str(src), horizon_s=a.horizon, dt=a.dt,
            evader_angles=a.evader_angles,
            parity=dict(Dy_u_absv=TA['Dy_u_absv'], Dn_u_absr=TA['Dn_u_absr']),
            method='pursuer pure-pursuit at full surge; evader best fixed thrust-ellipse angle',
            caveat='restricted strategies on BOTH sides - an estimate, not the game value',
            n_states=len(rows), rows=rows)
Path(a.out).write_text(json.dumps(meta, indent=2)+'\n')

v = np.array([r['V_ref'] for r in rows])
print(f'plant  : {src.name}')
print(f'horizon: {a.horizon} s   states: {len(rows)}')
print(f'V_ref  : min {v.min():+.3f}  max {v.max():+.3f}  mean {v.mean():+.3f}')
print(f'capture states (V_ref < 0): {(v < 0).sum()}/{len(v)}')
print()
print('heading span at each range (u0 = 0.8), the metric that exposed the collapse:')
for d in DIST:
    s = [r['V_ref'] for r in rows if r['d'] == d and r['b'] == 0 and r['u0'] == 0.8]
    print(f'  d={d:.0f}: span {max(s)-min(s):.3f} m   (h=0: {s[0]:+.3f}, h=180: {s[4]:+.3f})')
print(f'\nwrote {a.out}')
