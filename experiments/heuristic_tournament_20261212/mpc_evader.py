#!/usr/bin/env python3
"""TH2: MPC best-response evader against the frozen heuristic teams (GR, SE, SL) on the 30 DR3 triangle starts.

The evader plays an open-loop thrust sequence; the team plays its feedback heuristic (from tournament.py).
This is the y^E problem of LG1 with a heuristic team in place of the network:
    y^E(z) = max_{u_E} V(z; team feedback, u_E),
    V = min{ min_k max(l_k, max_{r<=k} g_r), max_{r<=K} g_r }   (metres; > 0 evader win, <= 0 team win),
computed over the whole horizon (no early stop), terminal condition g (containment at time-out = team win).

Search (9D-style best-sample Gaussian shooting): sequence of unit-disc points w at knots every KNOT s, thrust
tau = (FMAX + AU w_u, AR w_r), zero-order hold. Seeds: the thrust sequences the three heuristic evaders (ST, FL,
GAP) actually produced against that team, plus coast. Candidate 0 is always the incumbent, so the score never
decreases. Final winners are replayed alone and must reproduce their score.

Pre-registered reading (fixed before running): a start counts as "exploited" if the searched evader reaches V > 0
there while all three heuristic evaders lost. Two independent search seeds; a start's verdict is the max of both.
Usage: python mpc_evader.py [--quick]
"""
import json, sys, time
from pathlib import Path
import numpy as np
import importlib.util

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('tournament', HERE / 'tournament.py')
T = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(T)

DT, FMAX, AU, AR = T.DT, T.FMAX, T.AU, T.AR
HORIZON = 8.0
KNOT = 0.2
NSTEP = int(round(HORIZON/DT)); B_K = int(round(KNOT/DT)); NK = NSTEP//B_K

def team_ctrl(team, S):
    return T.team_greedy(S) if team == 'GR' else T.team_shrink(S, lead=(team == 'SL'))

def rollout(S0, team, W=None, ev_fn=None, record=False):
    """S0 (B,4,6). Evader from knots W (B,NK,2) or from feedback ev_fn. Returns V (B,) and optionally thrust log."""
    S = S0.copy(); B = len(S)
    gmax = np.full(B, -np.inf); inner = np.full(B, np.inf)
    log = np.zeros((B, NSTEP, 2)) if record else None
    for k in range(NSTEP + 1):
        ell, gpp, ge, _ = T.game_terms(S)
        g = np.maximum(gpp, ge); gmax = np.maximum(gmax, g)
        inner = np.minimum(inner, np.maximum(ell, gmax))
        if k == NSTEP: break
        Tt = team_ctrl(team, S)
        if W is not None:
            w = W[:, k//B_K]
            Te = np.stack([FMAX + AU*w[:, 0], AR*w[:, 1]], -1)
        else:
            Te = ev_fn(S)
        if record: log[:, k] = Te
        S = T.step(S, np.concatenate([Tt, Te[:, None]], 1))
    V = np.minimum(inner, gmax)
    return (V, log) if record else V

def project(w):
    n = np.linalg.norm(w, axis=-1, keepdims=True); return w/np.maximum(1.0, n)

def thrust_to_knots(log):
    w = np.stack([(log[..., 0] - FMAX)/AU, log[..., 1]/AR], -1)          # (B,NSTEP,2)
    return project(w.reshape(len(w), NK, B_K, 2).mean(2))

def heuristic_seeds(S0, team):
    seeds, scores = {}, {}
    psi0 = S0[:, 3, 2].copy()
    for name, fn in (('ST', lambda S: T.ev_straight(S, psi0)), ('FL', T.ev_flee), ('GAP', T.EvGap(len(S0)))):
        V, log = rollout(S0, team, ev_fn=fn, record=True)
        seeds[name] = thrust_to_knots(log); scores[name] = V
    seeds['coast'] = np.zeros((len(S0), NK, 2))
    return seeds, scores

def search(S0, team, seeds, rng, n=100, iters=24, sigmas=(0.7, 0.4, 0.2)):
    B = len(S0)
    cand0 = np.stack(list(seeds.values()), 1)                             # (B,ns,NK,2)
    ns = cand0.shape[1]
    V0 = rollout(np.repeat(S0, ns, 0), team, W=cand0.reshape(B*ns, NK, 2)).reshape(B, ns)
    best = cand0[np.arange(B), V0.argmax(1)]; bestV = V0.max(1)
    hist = [bestV.copy()]
    for it in range(iters):
        sg = sigmas[it % len(sigmas)]
        C = project(best[:, None] + sg*rng.standard_normal((B, n, NK, 2)))
        C[:, 0] = best
        V = rollout(np.repeat(S0, n, 0), team, W=C.reshape(B*n, NK, 2)).reshape(B, n)
        j = V.argmax(1); improve = V[np.arange(B), j] > bestV
        best = np.where(improve[:, None, None], C[np.arange(B), j], best)
        bestV = np.where(improve, V[np.arange(B), j], bestV)
        hist.append(bestV.copy())
    replay = rollout(S0, team, W=best)                                   # batch of B, one candidate each
    return best, bestV, replay, np.array(hist)

def main():
    quick = '--quick' in sys.argv
    t0 = time.time()
    S0, meta = T.scenario_starts()
    if quick: S0, meta = S0[::6], meta[::6]
    teams = ('SL',) if quick else ('GR', 'SE', 'SL')
    seeds_rng = (1, 2) if not quick else (1,)
    iters = 6 if quick else 40
    out = dict(settings=dict(horizon=HORIZON, knot=KNOT, n=100, iters=iters, sigmas=[0.7, 0.4, 0.2],
                             search_seeds=list(seeds_rng)), teams={})
    for team in teams:
        seeds, hscore = heuristic_seeds(S0, team)
        h_best = np.max(np.stack(list(hscore.values())), 0)
        runs = []
        for sd in seeds_rng:
            best, bestV, replay, hist = search(S0, team, seeds, np.random.default_rng(sd), iters=iters)
            runs.append(dict(V=bestV, replay=replay, hist=hist))
            print(f"{team} seed {sd}: replay drift {np.abs(replay - bestV).max():.2e}; "
                  f"evader wins {int((bestV > 0).sum())}/{len(S0)}; {time.time() - t0:.0f} s", flush=True)
        Vmpc = np.max(np.stack([r['V'] for r in runs]), 0)
        rows = []
        for i, m in enumerate(meta):
            rows.append(dict(**m, heur={k: float(v[i]) for k, v in hscore.items()},
                             mpc=[float(r['V'][i]) for r in runs], mpc_best=float(Vmpc[i])))
        out['teams'][team] = dict(
            heuristic_evader_wins=int((h_best > 0).sum()), mpc_evader_wins=int((Vmpc > 0).sum()),
            exploited=int(((Vmpc > 0) & (h_best <= 0)).sum()), n=len(S0),
            seed_disagreement_max=float(np.abs(runs[0]['V'] - runs[-1]['V']).max()),
            seed_verdict_disagree=int(((runs[0]['V'] > 0) != (runs[-1]['V'] > 0)).sum()),
            replay_drift_max=float(max(np.abs(r['replay'] - r['V']).max() for r in runs)),
            improvement_last_6_iters_max=float(max((r['hist'][-1] - r['hist'][-7]).max() for r in runs)),
            rows=rows)
        o = out['teams'][team]
        print(f"== {team}: heuristic-evader wins {o['heuristic_evader_wins']}/{o['n']}, MPC-evader wins "
              f"{o['mpc_evader_wins']}/{o['n']}, newly exploited {o['exploited']}, seed verdict disagreements "
              f"{o['seed_verdict_disagree']}, last-6-iteration gain {o['improvement_last_6_iters_max']:.3f} m", flush=True)
        for side in (3, 4, 5, 6, 7, 8):
            cells = [r for r in rows if r['side'] == side]
            if cells:
                print('   side', side, ' '.join(f"{r['heading']:2d}:{r['mpc_best']:+.2f}" for r in cells), flush=True)
    out['seconds'] = time.time() - t0
    (HERE / ('mpc_evader_quick.json' if quick else 'mpc_evader_results.json')).write_text(json.dumps(out, indent=1))
    print(f"done in {out['seconds']:.0f} s")

if __name__ == '__main__':
    main()
