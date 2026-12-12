#!/usr/bin/env python3
"""Start sampler for the 21D encirclement labels: SD1 plus a containment-targeted share (owner, 2026-12-12:
"yes add the evader inside triangle starts to sampler").

SD1 (`multi_pursuer_sampling_20261208/sampler.py`) is NOT modified. This module mixes:
  * share_T (default 0.7) of "T" starts: E strictly inside the pursuers' triangle, pursuers clear of each other,
    not yet captured (g <= 0 and l > 0); E placed by one of three modes
        uniform  (55%): uniform over the triangle's area (barycentric Dirichlet(1,1,1))
        edge     (30%): depth 0-0.5 m inside a random edge (the escape band)
        capture  (15%): 0-0.5 m outside a random pursuer's capture disc, still inside the triangle
    Triangle: pursuers at 120 deg +- 0.6 rad around a centre, radii R x U(0.6, 1.4), R ~ U(1.2, 6) m
    (sides about 2-10 m, so the DR3 range 3-8 m is covered on both sides). Headings uniform, velocities from SD1's
    _velocities. Accepted only if the scene fits the box in EVERY pursuer's frame (SD1's `fits`).
  * 1 - share_T of ordinary SD1 starts (all SD1 tags, unchanged), which keep the escape, collision and far cases.
Layout is DR2's 21D, P1 frame (same as SD1 with N = 3).
"""
import importlib.util
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parent.parent
_sp = importlib.util.spec_from_file_location('sd1_sampler', EXP / 'multi_pursuer_sampling_20261208' / 'sampler.py')
SM = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(SM)
N = 3
R_C, R_PP = SM.R_C, SM.R_PP

def _cross(a, b): return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]

def _depth_and_terms(P, E):
    """P (n,3,2), E (n,2) -> signed edge depth (>0 inside), l, min pursuer spacing."""
    s = np.sign(_cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])); s[s == 0] = 1
    h = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        u = P[:, j] - P[:, i]
        h.append(s*_cross(u, E - P[:, i])/np.linalg.norm(u, axis=-1))
    depth = np.min(np.stack(h), 0)
    ell = np.linalg.norm(P - E[:, None], axis=-1).min(1) - R_C
    spc = np.min(np.stack([np.linalg.norm(P[:, i] - P[:, j], axis=-1) for i, j in ((0, 1), (0, 2), (1, 2))]), 0)
    return depth, ell, spc

def _triangle_scenes(m, rng, box):
    base = rng.uniform(-np.pi, np.pi, m)
    th = base[:, None] + np.array([0, 2*np.pi/3, 4*np.pi/3])[None] + rng.uniform(-.6, .6, (m, 3))
    R = rng.uniform(1.2, 6.0, m)[:, None]*rng.uniform(.6, 1.4, (m, 3))
    P = np.stack([R*np.cos(th), R*np.sin(th)], -1)
    perm = np.argsort(rng.random((m, 3)), 1)                               # random labels: pursuers exchangeable
    P = np.take_along_axis(P, perm[..., None], 1)
    mode = rng.choice(3, m, p=[.55, .30, .15])
    E = np.einsum('ni,nij->nj', rng.dirichlet([1, 1, 1], m), P)          # uniform
    # edge band: point on a random edge, moved inward by U(0, 0.5) m
    k = rng.integers(0, 3, m); A = P[np.arange(m), k]; B = P[np.arange(m), (k + 1) % 3]
    lam = rng.uniform(.05, .95, m)[:, None]; u = B - A
    n_ = np.stack([-u[:, 1], u[:, 0]], -1)/np.linalg.norm(u, axis=-1)[:, None]
    cen = P.mean(1); n_ *= np.sign(((cen - A)*n_).sum(-1))[:, None]        # inward normal
    Ee = A + lam*u + rng.uniform(0, .5, m)[:, None]*n_
    # near capture: R_C + U(0, 0.5) m from a random pursuer, in a random direction
    j = rng.integers(0, 3, m); a = rng.uniform(-np.pi, np.pi, m)
    Ec = P[np.arange(m), j] + (R_C + rng.uniform(0, .5, m))[:, None]*np.stack([np.cos(a), np.sin(a)], -1)
    E = np.where((mode == 1)[:, None], Ee, np.where((mode == 2)[:, None], Ec, E))
    shift = rng.uniform(-3, 3, (m, 1, 2))
    W = np.concatenate([P, E[:, None]], 1) + shift                          # [P1, P2, P3, E]
    psi = rng.uniform(-np.pi, np.pi, (m, N + 1))
    depth, ell, spc = _depth_and_terms(P, E)
    ok = (depth > 0) & (ell > 0) & (spc >= R_PP) & SM.fits(W, psi, N, box)
    return W[ok], psi[ok], mode[ok]

def sample_T(n, rng, box=SM.POS_BOX):
    Ws, ps, ms = [], [], []; got = 0
    while got < n:
        W, psi, mode = _triangle_scenes(2*(n - got) + 16, rng, box)
        Ws.append(W); ps.append(psi); ms.append(mode); got += len(W)
    W = np.concatenate(Ws)[:n]; psi = np.concatenate(ps)[:n]; mode = np.concatenate(ms)[:n]
    pos, ang = SM.to_rel(W, psi, N)
    nu = SM._velocities(n, N, rng)
    z = np.concatenate([pos, ang, nu.reshape(n, -1)], 1)
    return z, np.array(['T_' + ('uniform', 'edge', 'capture')[k] for k in mode])

def sample_states(n, rng, share_T=0.7):
    nT = int(round(share_T*n))
    zT, tT = sample_T(nT, rng)
    zS, tS, _ = SM.sample_states(n - nT, N, rng)
    z = np.concatenate([zT, zS]); tags = np.concatenate([tT, np.array(['SD1_' + t for t in tS])])
    order = rng.permutation(n)
    return z[order], tags[order]
