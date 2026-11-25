#!/usr/bin/env python3
"""Labels from a TWO-SIDED fixed-strategy game, not a pure-pursuit pursuer.

WHY. `build_labels.py` gives the pursuer pure pursuit at full surge - it never
optimises. Only the evader optimises (best fixed thrust angle). So the labels
are biased HIGH: the pursuer is weaker than optimal, separations are larger
than they should be, and the network learns an over-optimistic value.

Evidence that this is now the binding constraint:
  - Every training-side lever is exhausted. Uniform residual, global weighting,
    region-weighting magnitude and domain coverage were each tried and each
    either failed or landed inside seed noise.
  - The EVALUATION oracle is robust: agreement between oracles built at
    horizons 6/8/12 s and 24/48 evader angles is 100.0% (CI [99.2, 100]) on 464
    shared states. So the 85% target is well defined and achievable; the models
    are genuinely wrong on ~20% of states.
  - Best configuration (R1d) averages 80.6% over three seeds, [77.5, 83.7].
    The shortfall is real and is not a metric artefact.

WHAT CHANGES. Both players now optimise over the thrust ellipse:

    V(z,T) = max_{theta_e} min_{theta_p}  min_{s in [0,T]} ||p_e(s) - p_p(s)||  -  R

over fixed angles on both sides, evaluated as a matrix game per state. The
pursuer can therefore trade surge for a tighter turn, which pure pursuit could
never do - `theta` restricted to [-pi/2, pi/2] kept its surge at or above FMAX.

LIMITS, unchanged in kind. Fixed (open-loop) strategies on both sides are still
restricted, so this is an upper bound on the game value that is TIGHTER than
before, not the value itself. The ordering is max-min over a finite strategy
set, so it is an upper bound on the lower value. Still supervision, not a
certificate.
"""
import argparse, json, math
from pathlib import Path

import numpy as np
import torch

from hydrodynamics import damping, TA
from config import (M11, M22, M33, M23, M32, DELTA, DAMP_SIGN,
                    FMAX, ALPHA_U, ALPHA_R, R_COLLIDE, STATE_LO, STATE_HI)

ap = argparse.ArgumentParser()
ap.add_argument('--states', type=int, default=3000)
ap.add_argument('--pursuer-angles', type=int, default=12)
ap.add_argument('--evader-angles', type=int, default=16)
ap.add_argument('--horizon', type=float, default=15.0)
ap.add_argument('--dt', type=float, default=0.05)
ap.add_argument('--record-every', type=float, default=1.0)
ap.add_argument('--max-range', type=float, default=13.0)
ap.add_argument('--chunk', type=int, default=40)
ap.add_argument('--seed', type=int, default=20261105)
ap.add_argument('--out', default='labels_twosided.npz')
a = ap.parse_args()

PA = np.linspace(0, 2*math.pi, a.pursuer_angles + 1)[:-1]
EA = np.linspace(0, 2*math.pi, a.evader_angles + 1)[:-1]
NP, NE = len(PA), len(EA)
PAIRS = NP*NE
TS = np.arange(a.record_every, a.horizon + 1e-9, a.record_every)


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


# Pursuer strategy set = the NP fixed thrust-ellipse angles PLUS pure pursuit.
#
# Measured: fixed-angle labels were only 0.064 m lower than pure-pursuit labels
# on average, and sometimes HIGHER. Reason: pure pursuit is CLOSED-LOOP - it
# recomputes bearing every step - while a fixed angle is open-loop, so pure
# pursuit is the stronger strategy in most geometries. The fixed angles win only
# at close range, where committing to a hard turn beats tracking bearing (hence
# capture labels tripling, 33 -> 88, while the mean barely moved).
#
# Taking min over the UNION is strictly stronger than either set alone, which is
# what a teacher should be. The last strategy slot is pure pursuit.
NPS = NP + 1
PAIRS = NPS*NE
TP1 = ellipse(np.repeat(PA, NE))                       # fixed angles
TE1 = np.tile(ellipse(EA), (NPS, 1))                   # evader grid per strategy
IS_PP = np.zeros(PAIRS, dtype=bool)
IS_PP[NP*NE:] = True                                   # the pure-pursuit block


def label_chunk(Z):
    """Z: (n,9). Returns (n, len(TS)) with V = max_e min_p running-min separation."""
    n = len(Z)
    m = n*PAIRS
    P = np.zeros((m, 6)); E = np.zeros((m, 6))
    rep = lambda col: np.repeat(Z[:, col], PAIRS)
    P[:, 3] = rep(5); P[:, 4] = rep(6); P[:, 5] = rep(8)
    E[:, 0] = rep(0); E[:, 1] = rep(1); E[:, 2] = rep(2)
    E[:, 3] = rep(3); E[:, 4] = rep(4); E[:, 5] = rep(7)
    te = np.tile(TE1, (n, 1))
    tp = np.tile(np.vstack([TP1, np.zeros((NE, 2))]), (n, 1))   # pp rows filled per step
    pp = np.tile(IS_PP, n)
    run = np.hypot(E[:, 0]-P[:, 0], E[:, 1]-P[:, 1])
    out = np.empty((n, len(TS)))
    j, steps = 0, int(round(a.horizon/a.dt))
    for k in range(steps):
        # pure-pursuit rows steer toward the current bearing; fixed-angle rows
        # keep their constant command
        los = np.arctan2(E[pp, 1]-P[pp, 1], E[pp, 0]-P[pp, 0])
        errb = np.arctan2(np.sin(los - P[pp, 2]), np.cos(los - P[pp, 2]))
        tp[pp] = ellipse(np.clip(errb*3, -1, 1)*math.pi/2)
        P = rk4(P, tp, a.dt); E = rk4(E, te, a.dt)
        sep = np.hypot(E[:, 0]-P[:, 0], E[:, 1]-P[:, 1])
        bad = ~np.isfinite(sep) | ~np.isfinite(P).all(1) | ~np.isfinite(E).all(1)
        if bad.any():
            sep = np.where(bad, np.nan, sep)
            P[bad] = 0.; E[bad] = 0.; E[bad, 0] = 1e3
        run = np.fmin(run, sep)
        if j < len(TS) and (k+1)*a.dt >= TS[j] - 1e-9:
            with np.errstate(all='ignore'):
                g = run.reshape(n, NPS, NE)
                # pursuer minimises over the UNION (fixed angles + pure pursuit),
                # THEN evader maximises over its own: max_e min_p.
                out[:, j] = np.nanmax(np.nanmin(g, axis=1), axis=1) - R_COLLIDE
            j += 1
    return out


g = np.random.default_rng(a.seed)
lo, hi = np.array(STATE_LO), np.array(STATE_HI)
Z = lo + (hi-lo)*g.random((a.states*4, 9))
d = np.hypot(Z[:, 0], Z[:, 1])
Z = Z[(d > 1.2) & (d < a.max_range)][:a.states]

print(f'{len(Z)} states x {NP} pursuer x {NE} evader angles = '
      f'{len(Z)*PAIRS} rollouts (pursuer set includes pure pursuit)', flush=True)
V = np.empty((len(Z), len(TS)))
for i in range(0, len(Z), a.chunk):
    V[i:i+a.chunk] = label_chunk(Z[i:i+a.chunk])
    if (i//a.chunk) % 10 == 0:
        print(f'  {min(i+a.chunk, len(Z))}/{len(Z)}', flush=True)
keep = np.isfinite(V).all(1)
Z, V = Z[keep], V[keep]
print(f'dropped {int((~keep).sum())} divergent states')

np.savez_compressed(a.out, states=Z, horizons=TS, values=V,
                    meta=json.dumps(dict(
                        plant=str(Path(damping.__globals__['__file__']).parent),
                        parity=dict(Dy_u_absv=TA['Dy_u_absv'], Dn_u_absr=TA['Dn_u_absr']),
                        pursuer_angles=NP, pursuer_strategies=NPS, evader_angles=NE, dt=a.dt,
                        horizon=a.horizon, seed=a.seed, max_range=a.max_range,
                        method='V = max_e min_p running-min separation; pursuer minimises over the '
                               'UNION of fixed thrust-ellipse angles AND closed-loop pure pursuit',
                        caveat='fixed open-loop strategies both sides - a TIGHTER upper '
                               'bound than pure-pursuit labels, still not the game value')))
print(f'\n{len(Z)} x {len(TS)} = {V.size} labels -> {a.out}')
print(f'V range {V.min():+.3f} .. {V.max():+.3f}   capture labels (V<0): {int((V<0).sum())}')
print(f'at T=15 mean {V[:, -1].mean():+.3f}   at T=1 mean {V[:, 0].mean():+.3f}')
