#!/usr/bin/env python3
"""TH3: team-side MPC search (the y^P problem of LG1) against frozen rule-based evaders, and the bracket with TH2.

The team plays open-loop thrust sequences for its three pursuers; the evader plays a feedback rule (ST, FL or GAP
from tournament.py).  Score: the same exact reach-avoid value as TH2 (8 s horizon, whole horizon, terminal g;
<= 0 team win), which the team MINIMISES.

Search (LG1 section 7.2): knots every 0.2 s for each pursuer (40 knots x 3 boats x 2 = 240 numbers), best-sample
Gaussian shooting with each iteration split into three cyclic one-pursuer steps and one joint step, n/4 = 25
candidates each (n = 100 rollouts per iteration, as in TH2).  Candidate 0 of each step is the incumbent, so the
score never increases.  Seeds: the thrust sequences GR, SE and SL actually produced against that evader, plus coast.

Bracket (reading fixed before running):
    lower(z) = max over evader rules of the found y^P   (team plan vs each frozen evader)
    upper(z) = min over team rules  of the found y^E   (TH2: evader plan vs each frozen team)
If both searches were exact, lower <= V <= upper.  Found values are not exact (found y^P >= exact, found y^E <=
exact), so a crossing (lower > upper) means a search failed somewhere, and the bracket is a diagnostic only.
Usage: python team_search.py [--quick]
"""
import json, sys, time
from pathlib import Path
import numpy as np
import importlib.util

HERE = Path(__file__).resolve().parent
def _load(name):
    sp = importlib.util.spec_from_file_location(name, HERE / f'{name}.py'); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
T = _load('tournament'); ME = _load('mpc_evader')
DT, FMAX, AU, AR = T.DT, T.FMAX, T.AU, T.AR
NSTEP, B_K, NK = ME.NSTEP, ME.B_K, ME.NK

def make_evader(name, S0):
    psi0 = S0[:, 3, 2].copy()
    if name == 'ST': return lambda S: T.ev_straight(S, psi0)
    if name == 'FL': return T.ev_flee
    return T.EvGap(len(S0))

def rollout(S0, evname, W=None, team_rule=None, record=False):
    """Team from knots W (B,NK,3,2) or from a team rule; evader from its feedback rule."""
    S = S0.copy(); B = len(S); ev = make_evader(evname, S0)
    gmax = np.full(B, -np.inf); inner = np.full(B, np.inf)
    log = np.zeros((B, NSTEP, 3, 2)) if record else None
    for k in range(NSTEP + 1):
        ell, gpp, ge, _ = T.game_terms(S)
        g = np.maximum(gpp, ge); gmax = np.maximum(gmax, g); inner = np.minimum(inner, np.maximum(ell, gmax))
        if k == NSTEP: break
        if W is not None:
            w = W[:, k//B_K]; Tt = np.stack([FMAX + AU*w[..., 0], AR*w[..., 1]], -1)
        else:
            Tt = ME.team_ctrl(team_rule, S)
        if record: log[:, k] = Tt
        Te = ev(S)
        S = T.step(S, np.concatenate([Tt, Te[:, None]], 1))
    V = np.minimum(inner, gmax)
    return (V, log) if record else V

def to_knots(log):
    w = np.stack([(log[..., 0] - FMAX)/AU, log[..., 1]/AR], -1)                # (B,NSTEP,3,2)
    return ME.project(w.reshape(len(w), NK, B_K, 3, 2).mean(2))

def search(S0, evname, seeds, rng, n=100, iters=40, sigmas=(0.7, 0.4, 0.2)):
    B = len(S0); q = n//4
    cand0 = np.stack(list(seeds.values()), 1); ns = cand0.shape[1]
    V0 = rollout(np.repeat(S0, ns, 0), evname, W=cand0.reshape(B*ns, NK, 3, 2)).reshape(B, ns)
    best = cand0[np.arange(B), V0.argmin(1)]; bestV = V0.min(1); hist = [bestV.copy()]
    for it in range(iters):
        sg = sigmas[it % len(sigmas)]
        for part in (0, 1, 2, 'joint'):
            noise = sg*rng.standard_normal((B, q, NK, 3, 2))
            if part != 'joint':
                mask = np.zeros(3); mask[part] = 1; noise *= mask[None, None, None, :, None]
            C = ME.project(best[:, None] + noise); C[:, 0] = best
            V = rollout(np.repeat(S0, q, 0), evname, W=C.reshape(B*q, NK, 3, 2)).reshape(B, q)
            j = V.argmin(1); imp = V[np.arange(B), j] < bestV
            best = np.where(imp[:, None, None, None], C[np.arange(B), j], best)
            bestV = np.where(imp, V[np.arange(B), j], bestV)
        hist.append(bestV.copy())
    replay = rollout(S0, evname, W=best)
    return best, bestV, replay, np.array(hist)

def main():
    quick = '--quick' in sys.argv; t0 = time.time()
    S0, meta = T.scenario_starts()
    if quick: S0, meta = S0[::6], meta[::6]
    evaders = ('GAP',) if quick else ('ST', 'FL', 'GAP')
    sseeds = (1,) if quick else (1, 2); iters = 6 if quick else 40
    out = dict(settings=dict(horizon=ME.HORIZON, knot=ME.KNOT, n=100, iters=iters, search_seeds=list(sseeds)),
               evaders={})
    for evn in evaders:
        seeds, rule_scores = {}, {}
        for tr in ('GR', 'SE', 'SL'):
            V, log = rollout(S0, evn, team_rule=tr, record=True); seeds[tr] = to_knots(log); rule_scores[tr] = V
        seeds['coast'] = np.zeros((len(S0), NK, 3, 2))
        runs = []
        for sd in sseeds:
            best, bestV, replay, hist = search(S0, evn, seeds, np.random.default_rng(100 + sd), iters=iters)
            runs.append(dict(V=bestV, replay=replay, hist=hist))
            print(f"{evn} seed {sd}: replay drift {np.abs(replay - bestV).max():.2e}; team wins "
                  f"{int((bestV <= 0).sum())}/{len(S0)}; {time.time() - t0:.0f} s", flush=True)
        Vp = np.min(np.stack([r['V'] for r in runs]), 0)
        rule_best = np.min(np.stack(list(rule_scores.values())), 0)
        out['evaders'][evn] = dict(
            rule_team_wins=int((rule_best <= 0).sum()), planned_team_wins=int((Vp <= 0).sum()), n=len(S0),
            seed_verdict_disagree=int(((runs[0]['V'] <= 0) != (runs[-1]['V'] <= 0)).sum()),
            seed_diff_max=float(np.abs(runs[0]['V'] - runs[-1]['V']).max()),
            replay_drift_max=float(max(np.abs(r['replay'] - r['V']).max() for r in runs)),
            gain_last_6_iters_max=float(max((r['hist'][-7] - r['hist'][-1]).max() for r in runs)),
            yP=[float(v) for v in Vp], rule_best=[float(v) for v in rule_best])
        o = out['evaders'][evn]
        print(f"== vs {evn}: best team rule wins {o['rule_team_wins']}/{o['n']}, planned team wins "
              f"{o['planned_team_wins']}/{o['n']}, seed verdict disagreements {o['seed_verdict_disagree']}, "
              f"seed diff max {o['seed_diff_max']:.3f}, last-6 gain {o['gain_last_6_iters_max']:.3f}", flush=True)
    if not quick:
        th2 = json.loads((HERE / 'mpc_evader_results.json').read_text())['teams']
        upper = np.min(np.stack([[r['mpc_best'] for r in th2[t]['rows']] for t in ('GR', 'SE', 'SL')]), 0)
        lower = np.max(np.stack([out['evaders'][e]['yP'] for e in evaders]), 0)
        out['bracket'] = [dict(**m, lower=float(lower[i]), upper=float(upper[i]), gap=float(upper[i] - lower[i]))
                          for i, m in enumerate(meta)]
        print("bracket lower(max over evader rules of planned-team y^P) / upper(min over team rules of MPC-evader y^E)")
        for side in (3, 4, 5, 6, 7, 8):
            cells = [b for b in out['bracket'] if b['side'] == side]
            print('  side', side, ' '.join(f"{b['heading']:2d}:[{b['lower']:+.2f},{b['upper']:+.2f}]" for b in cells))
        gaps = np.array([b['gap'] for b in out['bracket']])
        print(f"gap median {np.median(gaps):.3f} m, max {gaps.max():.3f} m, crossings {int((gaps < 0).sum())}")
    out['seconds'] = time.time() - t0
    (HERE / ('team_search_quick.json' if quick else 'team_search_results.json')).write_text(json.dumps(out, indent=1))
    print(f"done in {out['seconds']:.0f} s")

if __name__ == '__main__':
    main()
