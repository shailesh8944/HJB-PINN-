#!/usr/bin/env python3
"""Does the policy turn the way that actually closes distance?

This replaces "fraction of samples turning toward the line of sight", which is
a weak test: turning toward the target is almost always locally sensible, so a
poor policy scores well on it. On the costate checkpoint that metric read 95.8%
while this one reads 78.6%.

Method, per state:
  - the pursuer COMMITS to +max or -max yaw on the thrust ellipse for the whole
    rollout;
  - for each choice the evader picks its best fixed thrust-ellipse angle from a
    12-point sweep (its best fixed response);
  - the pursuer prefers whichever choice yields the SMALLER resulting minimum
    separation;
  - compare that with the sign the network actually commands at t = -10 s.

States where the two options differ by less than `--tol` metres are genuinely
indifferent and are skipped, so the score is over states with a real answer.

Limits, stated plainly: the evader is restricted to a FIXED thrust angle and
the pursuer to a FIXED yaw sign, so this is not the game-optimal answer. It is
a far stronger test than toward-LOS and it is reproducible. Chance = 50%.

Usage:
    python3 turn_direction_test.py <checkpoint> [--plain] [--tol 0.02]

Run with the checkpoint's own source_snapshot first on PYTHONPATH.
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
a = ap.parse_args()
DT, T = a.dt, a.horizon
EVADER_ANGLES = np.linspace(0, 2*math.pi, 13)[:-1]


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
for d in (3., 5.):
    for h in (0, 45, 90, 135, 180, 225, 270, 315):
        for b in (-40, 0, 40):
            mp, mm = min_sep(d, h, b, 1), min_sep(d, h, b, -1)
            if abs(mp - mm) < a.tol:
                skipped += 1; continue
            best = 1 if mp < mm else -1
            tau = commanded_yaw(d, h, b)
            ok = (best == (1 if tau > 0 else -1))
            total += 1; agree += ok
            rows.append(dict(d=d, h=h, b=b, min_plus=mp, min_minus=mm,
                             best=best, net_tau_r=tau, agree=bool(ok)))

print(f'checkpoint: {a.checkpoint}')
print(f'{"d":>4s} {"h":>5s} {"b":>5s} | {"min(+)":>7s} {"min(-)":>7s} | {"best":>5s} {"net_tau_r":>10s}  ok')
for r in rows:
    print(f'{r["d"]:4.0f} {r["h"]:5d} {r["b"]:5d} | {r["min_plus"]:7.3f} {r["min_minus"]:7.3f} | '
          f'{r["best"]:5d} {r["net_tau_r"]:10.3f}  {"YES" if r["agree"] else "no"}')
pct = 100*agree/max(total, 1)
print(f'\nAGREEMENT: {agree}/{total} = {pct:.1f}%   (chance = 50%)')
print(f'skipped as indifferent (<{a.tol} m): {skipped}')
bad = [r for r in rows if not r['agree']]
if bad:
    nz = sum(1 for r in bad if r['b'] == 0)
    print(f'failures at bearing 0: {nz}/{len(bad)}  '
          f'(mean |commanded| there = {np.mean([abs(r["net_tau_r"]) for r in bad if r["b"]==0]):.3f} '
          f'N.m against a 2.650 limit)')
Path(a.checkpoint).with_name('turn_direction_test.json').write_text(
    json.dumps(dict(checkpoint=a.checkpoint, agreement=agree, total=total,
                    percent=pct, skipped=skipped, rows=rows), indent=2)+'\n')
