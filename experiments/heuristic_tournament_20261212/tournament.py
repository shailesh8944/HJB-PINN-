#!/usr/bin/env python3
"""TH1: frozen-plant tournament of hand-made strategies for the DR3 encirclement game.

Team strategies   : GR  greedy (each pursuer heads straight at the evader)
                    SE  shrink-and-equalize (homothety about the evader + 120 deg spacing + spacing repulsion)
                    SL  SE built around the evader's predicted position (lead / interception)
Evader strategies : ST  straight (keep the start heading, full speed)
                    FL  flee the nearest pursuer
                    GAP run for the edge point the evader reaches first (arrival-time margin)

Dynamics: the frozen plant's body dynamics `nudot` loaded from DR2's model section, simulated in the world frame
(4 boats x [x, y, psi, u, v, r]), RK4, dt = 0.02 s, zero-order hold on thrust.  Outcome rules are DR3's:
at each step, g = max(g_PP, g_esc) > 0 ends the game for the evader (escape or pursuer collision; escape at the same
instant as capture counts for the evader); otherwise l <= 0 ends it for the team; containment until time-out is a
team win.  The reach-avoid score V = min{ min_k max(l_k, max_{r<=k} g_r), max_r g_r } is also reported (metres;
<= 0 team win).

Heuristics only: no value network, no MPC search, no training.  Usage: python tournament.py [--quick]
"""
import json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DR2 = EXP / 'four_vessel_derivation_20261208' / 'verify_derivation.py'
DR3 = EXP / 'encirclement_game_20261208' / 'verify_encirclement.py'

_s = DR2.read_text(); _c = _s.index('# ---------------------------------------------------------------- W1')
M2 = {'__file__': str(DR2), '__name__': 'dr2_model'}; exec(compile(_s[:_c], str(DR2), 'exec'), M2)
_s = DR3.read_text(); _c = _s.index('# ---------------------------------------------------------------- X1')
M3 = {'__file__': str(DR3), '__name__': 'dr3_model'}; exec(compile(_s[:_c], str(DR3), 'exec'), M3)
nudot, wrap = M2['nudot'], M2['wrap']
FMAX, AU, AR = M2['FMAX'], M2['AU'], M2['AR']
RC, RPP = M2['RC'], M2['RPP']
gesc_pts = M3['gesc_pts']

DT = 0.02
UMAX = 1.077          # measured top surge speed at full thrust (probe, this task)
RMAX_FAST = 0.16      # steady max yaw rate at cruise thrust (rad/s); ~0.47 rad/s at minimum thrust

# ------------------------------------------------------------------ plant (world frame)
def rhs(S, T):
    """S (B,4,6) world states; T (B,4,2) thrust."""
    ps, u, v, r = S[..., 2], S[..., 3], S[..., 4], S[..., 5]
    d = np.empty_like(S)
    d[..., 0] = u*np.cos(ps) - v*np.sin(ps); d[..., 1] = u*np.sin(ps) + v*np.cos(ps); d[..., 2] = r
    B = S.shape[0]
    d[..., 3:6] = nudot(S[..., 3:6].reshape(-1, 3), T.reshape(-1, 2)).reshape(B, 4, 3)
    return d

def step(S, T):
    k1 = rhs(S, T); k2 = rhs(S + DT/2*k1, T); k3 = rhs(S + DT/2*k2, T); k4 = rhs(S + DT*k3, T)
    return S + DT/6*(k1 + 2*k2 + 2*k3 + k4)

def track(Sb, psi_d, u_d):
    """Heading/speed tracker -> thrust inside the ellipse. Slows down to turn (yaw authority grows at low speed)."""
    e = wrap(psi_d - Sb[..., 2])
    wr = np.clip(4.0*e - 8.0*Sb[..., 5], -1, 1)
    u_cmd = u_d*np.clip(np.cos(e), 0.0, 1.0)            # large heading error -> minimum thrust
    wu = np.clip(3.0*(u_cmd - Sb[..., 3]), -1, 1)
    lim = np.sqrt(np.clip(1 - wr**2, 0, 1)); wu = np.clip(wu, -lim, lim)
    return np.stack([FMAX + AU*wu, AR*wr], -1)

def vel_to_cmd(vx, vy):
    return np.arctan2(vy, vx), np.clip(np.hypot(vx, vy), 0, UMAX)

# ------------------------------------------------------------------ game functions (world frame)
def game_terms(S):
    P = S[:, :3, :2]; E = S[:, 3, :2]
    d = np.linalg.norm(P - E[:, None], axis=-1)
    ell = d.min(1) - RC
    dpp = np.stack([np.linalg.norm(P[:, i] - P[:, j], axis=-1) for i, j in ((0, 1), (0, 2), (1, 2))], 1)
    gpp = RPP - dpp.min(1)
    ge = gesc_pts(E, P[:, 0], P[:, 1], P[:, 2])
    return ell, gpp, ge, dpp.min(1)

# ------------------------------------------------------------------ team strategies
def team_greedy(S):
    P = S[:, :3]; E = S[:, 3]
    dx = E[:, None, 0] - P[..., 0]; dy = E[:, None, 1] - P[..., 1]
    psi, _ = vel_to_cmd(dx, dy)
    return track(P, psi, np.full(psi.shape, UMAX))

def _equal_angles(phi):
    """Rotation of a 120-deg star closest (least squares) to the angles phi (B,3), keeping their cyclic order."""
    order = np.argsort(phi, 1); B = len(phi)
    srt = np.take_along_axis(phi, order, 1)
    off = srt - np.array([0, 2*np.pi/3, 4*np.pi/3])[None]
    th0 = np.angle(np.exp(1j*off).mean(1))                     # circular mean
    tgt_sorted = th0[:, None] + np.array([0, 2*np.pi/3, 4*np.pi/3])[None]
    tgt = np.empty_like(phi); np.put_along_axis(tgt, order, tgt_sorted, 1)
    return tgt

def team_shrink(S, kappa_rate=0.35, rho_cap=0.93, tc=1.2, k_eq=0.6, rep_d=2.3, k_rep=1.2, lead=False):
    P = S[:, :3]; E = S[:, 3]
    ve = np.stack([E[:, 3]*np.cos(E[:, 2]) - E[:, 4]*np.sin(E[:, 2]),
                   E[:, 3]*np.sin(E[:, 2]) + E[:, 4]*np.cos(E[:, 2])], -1)
    rel = P[..., :2] - E[:, None, :2]
    if lead:                                    # SL: build the star around E's predicted position (interception)
        tau = np.clip(np.linalg.norm(rel, axis=-1).mean(1)/UMAX, 0, 2.0)
        Ec = E[:, :2] + ve*tau[:, None]
        rel = P[..., :2] - Ec[:, None]
    else:
        Ec = E[:, :2]
    rho = np.linalg.norm(rel, axis=-1); phi = np.arctan2(rel[..., 1], rel[..., 0])
    phi_t = phi + k_eq*wrap(_equal_angles(phi) - phi)              # move part-way to equal spacing
    rho_t = np.maximum(rho_cap, rho*(1 - kappa_rate))               # shrink (homothety about E)
    tgt = Ec[:, None] + rho_t[..., None]*np.stack([np.cos(phi_t), np.sin(phi_t)], -1)
    v = ve[:, None] + (tgt - P[..., :2])/tc
    for i in range(3):                                              # spacing repulsion
        for j in range(3):
            if i == j: continue
            dvec = P[:, i, :2] - P[:, j, :2]; dd = np.linalg.norm(dvec, axis=-1)
            push = k_rep*np.clip(rep_d - dd, 0, None)/np.maximum(dd, 1e-6)
            v[:, i] += push[:, None]*dvec
    psi, u = vel_to_cmd(v[..., 0], v[..., 1])
    return track(P, psi, u)

# ------------------------------------------------------------------ evader strategies
def ev_straight(S, psi0):
    return track(S[:, 3], psi0, np.full(len(S), UMAX))

def ev_flee(S):
    P = S[:, :3, :2]; E = S[:, 3]
    d = np.linalg.norm(P - E[:, None, :2], axis=-1); k = d.argmin(1)
    away = E[:, :2] - P[np.arange(len(S)), k]
    psi, _ = vel_to_cmd(away[:, 0], away[:, 1])
    return track(E, psi, np.full(len(S), UMAX))

def _arrival(B6, pts):
    """Rough time for boat states B6 (...,6) to reach points pts (...,2): distance/UMAX + turn time."""
    dv = pts - B6[..., :2]; dist = np.linalg.norm(dv, axis=-1)
    turn = np.abs(wrap(np.arctan2(dv[..., 1], dv[..., 0]) - B6[..., 2]))
    return dist/UMAX + turn/0.45

class EvGap:
    """Pick the edge point (9 per edge) maximizing (fastest pursuer arrival - evader arrival); aim 1.5 m beyond it."""
    def __init__(self, B): self.tgt = None; self.score = None
    def __call__(self, S):
        P = S[:, :3]; E = S[:, 3]; B = len(S)
        lam = np.linspace(0.1, 0.9, 9)
        cands, outs = [], []
        cen = P[..., :2].mean(1)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            A, C = P[:, i, :2], P[:, j, :2]
            pts = A[:, None] + lam[None, :, None]*(C - A)[:, None]          # (B,9,2)
            u = C - A; n = np.stack([-u[:, 1], u[:, 0]], -1)/np.maximum(np.linalg.norm(u, axis=-1), 1e-9)[:, None]
            n = n*np.sign(((A + C)/2 - cen)*n).sum(-1, keepdims=True)       # outward normal
            cands.append(pts); outs.append(pts + 1.5*n[:, None])
        pts = np.concatenate(cands, 1); out = np.concatenate(outs, 1)       # (B,27,2)
        te = _arrival(E[:, None], pts)
        tp = np.min(np.stack([_arrival(P[:, k][:, None], pts) for k in range(3)], 0), 0)
        sc = tp - te
        best = sc.argmax(1); bs = sc[np.arange(B), best]; bt = out[np.arange(B), best]
        if self.tgt is None:
            self.tgt, self.score = bt, bs
        else:                                                             # hysteresis: switch only if clearly better
            keep = (np.min(np.stack([_arrival(P[:, k], self.tgt) for k in range(3)], 0), 0)
                    - _arrival(E, self.tgt))                              # current margin of the kept target
            sw = bs > keep + 0.4
            self.tgt = np.where(sw[:, None], bt, self.tgt); self.score = np.where(sw, bs, keep)
        dv = self.tgt - E[:, :2]
        psi, _ = vel_to_cmd(dv[:, 0], dv[:, 1])
        return track(E, psi, np.full(B, UMAX))

# ------------------------------------------------------------------ starts
def scenario_starts():
    sc = json.loads((EXP / 'encirclement_game_20261208' / 'start_scenarios.json').read_text())['scenarios']
    S = np.zeros((len(sc), 4, 6)); meta = []
    for k, s in enumerate(sc):
        z = np.array(s['z'])
        S[k, 1, :2], S[k, 2, :2], S[k, 3, :2] = z[2:4], z[4:6], z[0:2]
        S[k, 3, 2], S[k, 1, 2], S[k, 2, 2] = z[6], z[7], z[8]
        meta.append(dict(side=s['side_m'], heading=s['evader_heading_deg']))
    return S, meta

def random_starts(n, rng):
    """Evader inside a random triangle (sides 3-8 m, all pairwise >= 2.5 m), not yet captured; pursuers roughly face E."""
    S = np.zeros((n, 4, 6)); k = 0
    while k < n:
        P = rng.uniform(-5, 5, (3, 2))
        dpp = [np.linalg.norm(P[i] - P[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
        if min(dpp) < 2.5 or max(dpp) > 8: continue
        w = rng.dirichlet([2, 2, 2]); E = w @ P
        g = gesc_pts(E[None], P[0][None], P[1][None], P[2][None])[0]
        if g > -0.15 or np.linalg.norm(P - E, axis=1).min() < RC + 0.3: continue
        S[k, :3, :2] = P; S[k, 3, :2] = E
        to_e = np.arctan2(E[1] - P[:, 1], E[0] - P[:, 0])
        S[k, :3, 2] = to_e + rng.uniform(-np.pi/4, np.pi/4, 3)
        S[k, 3, 2] = rng.uniform(-np.pi, np.pi)
        S[k, :, 3] = rng.uniform(0.3, 1.0, 4)
        k += 1
    return S

# ------------------------------------------------------------------ match
def play(S0, team, evader, tmax, horizons=(3.0,)):
    S = S0.copy(); B = len(S); nsteps = int(round(tmax/DT))
    psi0 = S0[:, 3, 2].copy()
    ev = EvGap(B) if evader == 'GAP' else None
    done = np.zeros(B, bool); result = np.full(B, 'timeout', dtype=object); t_end = np.full(B, tmax)
    gmax = np.full(B, -np.inf); inner = np.full(B, np.inf)                 # running max g; min_k max(l_k, gmax_k)
    min_margin = np.full(B, np.inf); min_spacing = np.full(B, np.inf)
    hz = {h: None for h in horizons}
    for k in range(nsteps + 1):
        ell, gpp, ge, dmin = game_terms(S)
        g = np.maximum(gpp, ge)
        act = ~done
        gmax = np.where(act, np.maximum(gmax, g), gmax)
        inner = np.where(act, np.minimum(inner, np.maximum(ell, gmax)), inner)
        min_margin = np.where(act, np.minimum(min_margin, -ge), min_margin)
        min_spacing = np.where(act, np.minimum(min_spacing, dmin), min_spacing)
        ev_win = act & (g > 0); tm_win = act & ~ev_win & (ell <= 0)
        result[ev_win & (ge > 0)] = 'escape'; result[ev_win & (ge <= 0)] = 'collision'
        result[tm_win] = 'capture'
        t_end[ev_win | tm_win] = k*DT; done |= ev_win | tm_win
        for h in horizons:
            if hz[h] is None and abs(k*DT - h) < DT/2:
                hz[h] = np.minimum(inner, gmax).copy()
        if done.all() or k == nsteps: break
        Tt = team_greedy(S) if team == 'GR' else team_shrink(S, lead=(team == 'SL'))
        if evader == 'ST': Te = ev_straight(S, psi0)
        elif evader == 'FL': Te = ev_flee(S)
        else: Te = ev(S)
        T = np.concatenate([Tt, Te[:, None]], 1)
        S = np.where(done[:, None, None], S, step(S, T))
    score = np.minimum(inner, gmax)
    for h in horizons:
        if hz[h] is None: hz[h] = score
    return dict(result=result, t_end=t_end, score=score, score_h={h: hz[h] for h in horizons},
                min_margin=min_margin, min_spacing=min_spacing)

def summarize(r):
    res = r['result']; n = len(res)
    out = {c: int((res == c).sum()) for c in ('capture', 'timeout', 'escape', 'collision')}
    out['team_win'] = out['capture'] + out['timeout']
    out['n'] = n
    cap = res == 'capture'
    out['median_capture_time'] = float(np.median(r['t_end'][cap])) if cap.any() else None
    out['median_score'] = float(np.median(r['score']))
    out['median_score_3s'] = float(np.median(r['score_h'][3.0]))
    out['min_spacing_median'] = float(np.median(r['min_spacing']))
    out['min_margin_median'] = float(np.median(r['min_margin']))
    esc = res == 'escape'
    out['escapes_before_0p5s'] = int((esc & (r['t_end'] < 0.5)).sum())
    return out

def main():
    quick = '--quick' in sys.argv
    t0 = time.time(); rng = np.random.default_rng(20261212)
    S_sc, meta = scenario_starts()
    S_rd = random_starts(60 if quick else 400, rng)
    TMAX = 30.0
    out = dict(settings=dict(dt=DT, tmax=TMAX, umax=UMAX, seed=20261212, n_random=len(S_rd)), scenario={}, random={},
               per_scenario={})
    print(f"{'set':9s} {'team':4s} {'evader':5s} {'win%':>6s} {'capt':>5s} {'cont':>5s} {'esc':>5s} {'coll':>5s} "
          f"{'t_cap':>6s} {'score':>7s} {'sc@3s':>7s} {'spc':>5s}")
    for team in ('GR', 'SE', 'SL'):
        for evd in ('ST', 'FL', 'GAP'):
            for name, S0 in (('scenario', S_sc), ('random', S_rd)):
                r = play(S0, team, evd, TMAX)
                s = summarize(r); out[name][f'{team}_vs_{evd}'] = s
                if name == 'scenario':
                    out['per_scenario'][f'{team}_vs_{evd}'] = [dict(**m, result=str(r['result'][i]),
                        t=float(r['t_end'][i]), score=float(r['score'][i]), min_spacing=float(r['min_spacing'][i]))
                        for i, m in enumerate(meta)]
                tc = f"{s['median_capture_time']:6.1f}" if s['median_capture_time'] is not None else '     -'
                print(f"{name:9s} {team:4s} {evd:5s} {100*s['team_win']/s['n']:6.1f} {s['capture']:5d} {s['timeout']:5d} "
                      f"{s['escape']:5d} {s['collision']:5d} {tc} {s['median_score']:7.2f} {s['median_score_3s']:7.2f} "
                      f"{s['min_spacing_median']:5.2f}")
    out['seconds'] = time.time() - t0
    if not quick:
        (HERE / 'results.json').write_text(json.dumps(out, indent=1))
    print(f"done in {out['seconds']:.1f} s")

if __name__ == '__main__':
    main()
