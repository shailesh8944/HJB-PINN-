#!/usr/bin/env python3
"""LG1 21D MPC label generator (rung 0), NumPy, CPU.

Implements experiments/mpc_labels_21d_20261210/mpc_labels_21d.tex:
  * score  = backward reach-avoid recursion  W_K = g_K,  W_k = max{g_k, min{l_k, W_{k+1}}},  J = W_0   (Eq. recursion)
  * y^E    = max over the evader's open-loop sequence vs the frozen TEAM feedback        (Eq. yE)
  * y^P    = min over the team's open-loop sequences vs the frozen EVADER feedback       (Eq. yP)
  * team search: block knots (b = 5 steps = 0.1 s), cyclic one-pursuer steps + a joint step, n/4 candidates each
  * evader search: block knots, best-sample Gaussian shooting with n candidates
  * suffix rows before the deciding index k*, weight 1/rows, validity g - eps <= y <= max(l, g) + eps
  * replay of every winner in a batch of one (|dJ| <= 2e-5)

Rung-0 opponents (owner-approved change from LG1's pairwise-9D opponents, following TH1-TH3):
  frozen team   = SE (shrink-and-equalize; least exploitable rule in TH2)
  frozen evader = for each start, the stronger of GAP and ST (the y^P search is run against both; the larger
                  y^P, i.e. the harder evader for the team, is kept). Opponents are a pluggable feedback callable,
                  so a trained network replaces them at later rungs.
Starts: SD1 sampler (21D, P1 frame), as LG1 section 9 specifies. Full-horizon rollouts only (no learned
continuation exists at rung 0, so final labels end with W_K = g_K).
Simulation: world frame, frozen plant (`nudot` from DR2), RK4, dt = h/K with K = round(h/0.02).
Rollouts that leave the training box (21D, P1 frame) score +inf for the team and -inf for the evader.
"""
import importlib.util, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent

def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m

T = _load('tournament', EXP / 'heuristic_tournament_20261212' / 'tournament.py')    # plant, game terms, rules
sys.path.insert(0, str(EXP / 'multi_pursuer_sampling_20261208'))
SM = _load('sampler', EXP / 'multi_pursuer_sampling_20261208' / 'sampler.py')         # SD1 sampler
FMAX, AU, AR, wrap = T.FMAX, T.AU, T.AR, T.wrap
EPS_ROW = 2e-5
BOX_POS = SM.POS_BOX
NU_LO, NU_HI = SM.NU_LO, SM.NU_HI

# ------------------------------------------------------------------ state conversion (21D P1 frame <-> world)
def z_to_world(z):
    """21D [q_E, q_2, q_3, th_E, th_2, th_3, nu_1, nu_2, nu_3, nu_E] -> world (B,4,6), P1 at origin heading 0."""
    B = len(z); S = np.zeros((B, 4, 6))
    S[:, 3, :2], S[:, 1, :2], S[:, 2, :2] = z[:, 0:2], z[:, 2:4], z[:, 4:6]
    S[:, 3, 2], S[:, 1, 2], S[:, 2, 2] = z[:, 6], z[:, 7], z[:, 8]
    S[:, 0, 3:], S[:, 1, 3:], S[:, 2, 3:], S[:, 3, 3:] = z[:, 9:12], z[:, 12:15], z[:, 15:18], z[:, 18:21]
    return S

def world_to_z(S):
    """(..., 4, 6) world -> (..., 21) in P1's body frame."""
    P1 = S[..., 0, :]; c, s = np.cos(P1[..., 2]), np.sin(P1[..., 2])
    def rel(j):
        d = S[..., j, :2] - P1[..., :2]
        return np.stack([c*d[..., 0] + s*d[..., 1], -s*d[..., 0] + c*d[..., 1]], -1)
    ang = [wrap(S[..., j, 2] - P1[..., 2])[..., None] for j in (3, 1, 2)]
    return np.concatenate([rel(3), rel(1), rel(2)] + ang + [S[..., k, 3:6] for k in (0, 1, 2, 3)], -1)

def in_box(z):
    pos = np.abs(z[..., 0:6]).max(-1) <= BOX_POS + 1e-9
    nu = z[..., 9:21].reshape(*z.shape[:-1], 4, 3)
    return pos & ((nu >= NU_LO - 1e-9) & (nu <= NU_HI + 1e-9)).all((-1, -2))

# ------------------------------------------------------------------ score
def recursion(ell, g):
    """ell, g (B, K+1) -> W (B, K+1); W_K = g_K, W_k = max(g_k, min(l_k, W_{k+1}))."""
    W = np.empty_like(g); W[:, -1] = g[:, -1]
    for k in range(g.shape[1] - 2, -1, -1):
        W[:, k] = np.maximum(g[:, k], np.minimum(ell[:, k], W[:, k + 1]))
    return W

def outcome(ell, g):
    """Direct DR3 outcome: min{ min_k max(l_k, max_{j<=k} g_j), max_j g_j }."""
    gm = np.maximum.accumulate(g, 1)
    return np.minimum(np.maximum(ell, gm).min(1), gm[:, -1])

# ------------------------------------------------------------------ opponents (feedback callables S -> thrust)
def team_SE(S): return T.team_shrink(S)
def make_evader(name, S0):
    if name == 'ST':
        psi0 = S0[:, 3, 2].copy(); return lambda S: T.ev_straight(S, psi0)
    if name == 'GAP': return T.EvGap(len(S0))
    if name == 'FL': return T.ev_flee
    raise ValueError(name)

# ------------------------------------------------------------------ rollout
def step_dt(S, Tq, dt):
    k1 = T.rhs(S, Tq); k2 = T.rhs(S + dt/2*k1, Tq); k3 = T.rhs(S + dt/2*k2, Tq); k4 = T.rhs(S + dt*k3, Tq)
    return S + dt/6*(k1 + 2*k2 + 2*k3 + k4)

def knots_to_thrust(w):
    return np.stack([FMAX + AU*w[..., 0], AR*w[..., 1]], -1)

def project(w):
    n = np.linalg.norm(w, axis=-1, keepdims=True); return w/np.maximum(1.0, n)

def rollout(S0, K, dt, b, team_W=None, team_fb=None, ev_W=None, ev_fb=None, keep_path=False, capture=False):
    """Each side either plays knots (W, shape (B,NK,[3,]2), knot length b steps) or a feedback callable.
    Returns dict(J, ell, g, valid, path(optional, (B,K+1,4,6)), Tt, Te logs)."""
    S = S0.copy(); B = len(S)
    ell = np.empty((B, K + 1)); g = np.empty((B, K + 1)); valid = np.ones(B, bool)
    path = np.empty((B, K + 1, 4, 6)) if keep_path else None
    logT = np.empty((B, K, 3, 2)); logE = np.empty((B, K, 2))
    for k in range(K + 1):
        l_, gpp, ge, _ = T.game_terms(S); ell[:, k] = l_; g[:, k] = np.maximum(gpp, ge)
        valid &= in_box(world_to_z(S))
        if keep_path: path[:, k] = S
        if k == K: break
        Tt = knots_to_thrust(team_W[:, k//b]) if team_W is not None else team_fb(S)
        Te = knots_to_thrust(ev_W[:, k//b]) if ev_W is not None else ev_fb(S)
        logT[:, k] = Tt; logE[:, k] = Te
        S = step_dt(S, np.concatenate([Tt, Te[:, None]], 1), dt)
    if capture:                                         # 9D special case: g = -inf, W_K = l_K, J = min_k l_k
        W = np.minimum.accumulate(ell[:, ::-1], 1)[:, ::-1]
    else:
        W = recursion(ell, g)
    return dict(J=W[:, 0], W=W, ell=ell, g=g, valid=valid, path=path, logT=logT, logE=logE)

def log_to_knots(log, b):
    """thrust log (B,K,...,2) -> unit-disc knots (B,NK,...,2), averaging each block."""
    w = np.stack([(log[..., 0] - FMAX)/AU, log[..., 1]/AR], -1)
    B, K = w.shape[:2]; NK = math.ceil(K/b); pad = NK*b - K
    if pad: w = np.concatenate([w, np.repeat(w[:, -1:], pad, 1)], 1)
    return project(w.reshape(B, NK, b, *w.shape[2:]).mean(2))

# ------------------------------------------------------------------ searches
def search_evader(S0, K, dt, b, team_fb_factory, seeds, rng, n=100, iters=10, sigmas=(0.7, 0.4, 0.2)):
    """y^E: maximise J over evader knots vs frozen team feedback. seeds: list of (B,NK,2)."""
    B = len(S0)
    def score(C):                                       # C (B,m,NK,2)
        m = C.shape[1]; S = np.repeat(S0, m, 0)
        r = rollout(S, K, dt, b, team_fb=team_fb_factory(S), ev_W=C.reshape(B*m, *C.shape[2:]))
        J = np.where(r['valid'], r['J'], -np.inf); return J.reshape(B, m)
    C0 = np.stack(seeds, 1); J0 = score(C0)
    best = C0[np.arange(B), J0.argmax(1)]; bestJ = J0.max(1); hist = [bestJ.copy()]
    for it in range(iters):
        C = project(best[:, None] + sigmas[it % len(sigmas)]*rng.standard_normal((B, n) + best.shape[1:]))
        C[:, 0] = best; J = score(C); j = J.argmax(1); imp = J[np.arange(B), j] > bestJ
        best = np.where(imp[:, None, None], C[np.arange(B), j], best); bestJ = np.where(imp, J[np.arange(B), j], bestJ)
        hist.append(bestJ.copy())
    return best, bestJ, np.array(hist)

def search_team(S0, K, dt, b, ev_fb_factory, seeds, rng, n=100, iters=10, sigmas=(0.7, 0.4, 0.2)):
    """y^P: minimise J over team knots (B,NK,3,2) vs frozen evader feedback; cyclic + joint, n/4 each."""
    B = len(S0); q = n//4
    def score(C):
        m = C.shape[1]; S = np.repeat(S0, m, 0)
        r = rollout(S, K, dt, b, team_W=C.reshape(B*m, *C.shape[2:]), ev_fb=ev_fb_factory(S))
        J = np.where(r['valid'], r['J'], np.inf); return J.reshape(B, m)
    C0 = np.stack(seeds, 1); J0 = score(C0)
    best = C0[np.arange(B), J0.argmin(1)]; bestJ = J0.min(1); hist = [bestJ.copy()]
    for it in range(iters):
        sg = sigmas[it % len(sigmas)]
        for part in (0, 1, 2, 'joint'):
            noise = sg*rng.standard_normal((B, q) + best.shape[1:])
            if part != 'joint':
                mask = np.zeros(3); mask[part] = 1; noise = noise*mask[None, None, None, :, None]
            C = project(best[:, None] + noise); C[:, 0] = best; J = score(C)
            j = J.argmin(1); imp = J[np.arange(B), j] < bestJ
            best = np.where(imp[:, None, None, None], C[np.arange(B), j], best)
            bestJ = np.where(imp, J[np.arange(B), j], bestJ)
        hist.append(bestJ.copy())
    return best, bestJ, np.array(hist)

# ------------------------------------------------------------------ suffix rows
def suffix_rows(W, ell, g, path, h, dt, side):
    """Rows before the deciding index k* (first k with l_k or g_k equal to W_0); k = 0 always kept."""
    B, K1 = W.shape; Z, TAU, Y, WT, SRC, KK = [], [], [], [], [], []
    for i in range(B):
        hit = np.nonzero((ell[i] == W[i, 0]) | (g[i] == W[i, 0]))[0]
        kstar = int(hit[0]) if len(hit) else K1 - 1
        ks = np.arange(max(kstar, 1))
        Z.append(world_to_z(path[i, ks])); TAU.append(h - ks*dt); Y.append(W[i, ks])
        WT.append(np.full(len(ks), 1.0/len(ks))); SRC.append(np.full(len(ks), i)); KK.append(ks)
    return dict(z=np.concatenate(Z), tau=np.concatenate(TAU), y=np.concatenate(Y), w=np.concatenate(WT),
                start=np.concatenate(SRC), k=np.concatenate(KK), side=side)

def row_validity(rows, h):
    from_world = z_to_world(rows['z'])
    l_, gpp, ge, _ = T.game_terms(from_world); g = np.maximum(gpp, ge)
    lo_ok = rows['y'] >= g - EPS_ROW; hi_ok = rows['y'] <= np.maximum(l_, g) + EPS_ROW
    t_ok = (rows['tau'] > 0) & (rows['tau'] <= h + 1e-12)
    return dict(n=len(rows['y']), bad_lower=int((~lo_ok).sum()), bad_upper=int((~hi_ok).sum()),
                bad_time=int((~t_ok).sum()), out_of_box=int((~in_box(rows['z'])).sum()))

# ------------------------------------------------------------------ generation for one rung
def generate(z0, h, rng, n=100, iters=10, b=5, dt_nom=0.02, evaders=('GAP', 'ST')):
    K = max(1, round(h/dt_nom)); dt = h/K
    S0 = z_to_world(z0); B = len(S0)
    # --- evader side: seeds = what the evader rules did vs the frozen team, plus coast
    seeds_e = []
    for name in ('ST', 'FL', 'GAP'):
        r = rollout(S0, K, dt, b, team_fb=team_SE, ev_fb=make_evader(name, S0))
        seeds_e.append(log_to_knots(r['logE'], b))
    seeds_e.append(np.zeros_like(seeds_e[0]))
    bestE, yE, histE = search_evader(S0, K, dt, b, lambda S: team_SE, seeds_e, rng, n=n, iters=iters)
    # --- team side vs each frozen evader rule; keep the larger y^P (harder evader)
    team_runs = []
    for evn in evaders:
        seeds_t = []
        for tr in ('GR', 'SE', 'SL'):
            fb = T.team_greedy if tr == 'GR' else (lambda S, L=(tr == 'SL'): T.team_shrink(S, lead=L))
            r = rollout(S0, K, dt, b, team_fb=fb, ev_fb=make_evader(evn, S0))
            seeds_t.append(log_to_knots(r['logT'], b))
        seeds_t.append(np.zeros_like(seeds_t[0]))
        bestT, yP, histP = search_team(S0, K, dt, b, lambda S, e=evn: make_evader(e, S), seeds_t, rng,
                                       n=n, iters=iters)
        team_runs.append(dict(ev=evn, best=bestT, yP=yP, hist=histP))
    pick = np.argmax(np.stack([r['yP'] for r in team_runs]), 0)
    yP = np.stack([r['yP'] for r in team_runs])[pick, np.arange(B)]
    bestT = np.stack([r['best'] for r in team_runs])[pick, np.arange(B)]
    ev_used = np.array([team_runs[p]['ev'] for p in pick])
    # --- final full-horizon replays, one start at a time (batch of one), and suffix rows
    def replay_e(i):
        Si = S0[i:i+1]; return rollout(Si, K, dt, b, team_fb=team_SE, ev_W=bestE[i:i+1], keep_path=True)
    def replay_p(i):
        Si = S0[i:i+1]; return rollout(Si, K, dt, b, team_W=bestT[i:i+1], ev_fb=make_evader(ev_used[i], Si),
                                       keep_path=True)
    RE = [replay_e(i) for i in range(B)]; RP = [replay_p(i) for i in range(B)]
    cat = lambda R, k: np.concatenate([r[k] for r in R])
    # replays use the same box rule as the search (left the box: -inf for E, +inf for the team)
    JE = np.where(cat(RE, 'valid'), cat(RE, 'J'), -np.inf); JP = np.where(cat(RP, 'valid'), cat(RP, 'J'), np.inf)
    same = lambda a, c: np.where(np.isinf(a) & (a == c), 0.0, np.abs(a - c))
    with np.errstate(invalid='ignore'):
        drift = max(same(JE, yE).max(), same(JP, yP).max())
    validE = cat(RE, 'valid'); validP = cat(RP, 'valid')
    rowsE = suffix_rows(cat(RE, 'W'), cat(RE, 'ell'), cat(RE, 'g'), cat(RE, 'path'), h, dt, 'e')
    rowsP = suffix_rows(cat(RP, 'W'), cat(RP, 'ell'), cat(RP, 'g'), cat(RP, 'path'), h, dt, 'p')
    for rows, valid in ((rowsE, validE), (rowsP, validP)):          # drop rows from paths that left the box
        keep = valid[rows['start']]
        for key in ('z', 'tau', 'y', 'w', 'start', 'k'): rows[key] = rows[key][keep]
    return dict(h=h, K=K, dt=dt, yE=yE, yP=yP, ev_used=ev_used, replay_drift=float(drift),
                rowsE=rowsE, rowsP=rowsP, validE=validE, validP=validP,
                histE=histE, histP=[r['hist'] for r in team_runs])
