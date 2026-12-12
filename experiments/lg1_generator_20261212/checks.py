#!/usr/bin/env python3
"""LG1 generator checks G1-G5 (criteria fixed in mpc_labels_21d.tex section 12 before running) and a rung-0 trial.

G1  recursion vs DR3 outcome: 10,000 random paths + 7 event cases                       pass: exact (0 difference)
G2  rollout parity vs the frozen 9D source (pilot_core.step, float64), P2/P3 far, capture mode
                                                                                        pass: |dJ| <= 1e-6 m
G3  replay of every final winner in a batch of one                                      pass: |dJ| <= 2e-5 m
G4  row validity g-eps <= y <= max(l,g)+eps, times in (0,h], all row states in the box   pass: all rows
G5  block knots (b=5) vs per-step search on the 1v1 (9D) game, same starts and seeds    pass: median |dy| <= 0.05 m
                                                                                              and p95 <= 0.15 m
    Deviation (recorded): the frozen opponent in G5 is a rule (greedy pursuer / flee evader), not the 9D network.
Trial: rung 0 (h = 0.5 s) on 64 SD1 starts; reports cost per start, rows, G3, G4 and the G7 bracket share
(information here; G6-G10 are not run).
Usage: python checks.py
"""
import json, sys, time
from pathlib import Path
import numpy as np
import importlib.util

HERE = Path(__file__).resolve().parent
sp = importlib.util.spec_from_file_location('generator', HERE / 'generator.py')
G = importlib.util.module_from_spec(sp); sp.loader.exec_module(G)
T = G.T
results = {}

def record(cid, passed, value, note):
    results[cid] = dict(passed=None if passed is None else bool(passed), value=value, note=note)
    tag = 'INFO' if passed is None else ('PASS' if passed else 'FAIL')
    print(f"{cid:4s} {tag}  {value}  {note}", flush=True)

t0 = time.time(); rng = np.random.default_rng(20261212)

# ------------------------------------------------------------------ G1
B, K1 = 10000, 41
ell = rng.uniform(-1, 2, (B, K1)); g = rng.uniform(-2, 0.5, (B, K1))
ties = rng.random((B, K1)) < 0.05; g[ties] = ell[ties]                         # exact ties
ell[rng.random((B, K1)) < 0.02] = 0.0; g[rng.random((B, K1)) < 0.02] = 0.0     # exact zeros
d_rand = np.abs(G.recursion(ell, g)[:, 0] - G.outcome(ell, g)).max()
tail_err = max(np.abs(G.recursion(ell[:, k:], g[:, k:])[:, 0] - G.recursion(ell, g)[:, k]).max() for k in (5, 20, 40))
neg = -1.0
cases = {   # name: (ell path, g path, expected sign of V: -1 team, +1 evader)
    'capture while contained':        ([2, 1, -0.1, 1], [neg, neg, neg, neg], -1),
    'escape before capture':          ([2, 1, -0.1, 1], [neg, 0.2, neg, neg], +1),
    'escape and capture same instant': ([2, 1, -0.1, 1], [neg, neg, 0.1, neg], +1),
    'pursuer collision first':        ([2, -0.1, 1, 1], [0.3, neg, neg, neg], +1),
    'contained to the end':           ([2, 1, 1, 1], [neg, -0.5, -0.3, -0.4], -1),
    'escape at the final instant':    ([2, 1, 1, 1], [neg, neg, neg, 0.05], +1),
    'capture at the final instant':   ([2, 1, 1, -0.2], [neg, neg, neg, -0.3], -1),
}
case_bad = 0
for name, (l_, g_, sgn) in cases.items():
    l_ = np.array([l_], float); g_ = np.array([g_], float)
    W0 = G.recursion(l_, g_)[0, 0]; V = G.outcome(l_, g_)[0]
    case_bad += int(W0 != V or np.sign(W0) != sgn)
record('G1', d_rand == 0 and tail_err == 0 and case_bad == 0, f'{d_rand:.1e}',
       f'max |W_0 - outcome| on {B} random paths with ties; tail identity {tail_err:.1e}; event cases wrong {case_bad}/7')

# ------------------------------------------------------------------ G2 parity with the frozen 9D source
import subprocess, tempfile

def g2(h, nb=64, seed=7):
    r = np.random.default_rng(seed); K = round(h/0.02); dt = h/K
    x9 = np.zeros((nb, 9))
    ang = r.uniform(-np.pi, np.pi, nb); dist = r.uniform(1.5, 6, nb)
    x9[:, 0], x9[:, 1] = dist*np.cos(ang), dist*np.sin(ang)
    x9[:, 2] = r.uniform(-np.pi, np.pi, nb)
    x9[:, 3], x9[:, 5] = r.uniform(0, 1, nb), r.uniform(0, 1, nb)               # uE, uP
    x9[:, 4], x9[:, 6] = r.uniform(-.1, .1, nb), r.uniform(-.1, .1, nb)         # vE, vP
    x9[:, 7], x9[:, 8] = r.uniform(-.2, .2, nb), r.uniform(-.2, .2, nb)         # rE, rP
    fr, ph = r.uniform(.5, 3, (2, nb, 2)), r.uniform(0, 2*np.pi, (2, nb, 2))
    Pth = np.stack([G.knots_to_thrust(G.project(0.8*np.sin(fr[0]*k*dt + ph[0]))) for k in range(K)], 1)
    Eth = np.stack([G.knots_to_thrust(G.project(0.8*np.sin(fr[1]*k*dt + ph[1]))) for k in range(K)], 1)
    with tempfile.TemporaryDirectory() as td:
        fi, fo = Path(td)/'in.npz', Path(td)/'out.npz'
        np.savez(fi, x9=x9, P=Pth, E=Eth, dt=dt)
        subprocess.run([sys.executable, str(HERE/'g2_9d_side.py'), str(fi), str(fo)], check=True)
        o = np.load(fo); J9, okn = o['J'], o['ok']
    # 21D generator simulator: P1 = 9D pursuer, E = 9D evader, P2/P3 200 m away coasting
    S = np.zeros((nb, 4, 6))
    S[:, 3, :2] = x9[:, :2]; S[:, 3, 2] = x9[:, 2]; S[:, 3, 3:] = x9[:, [3, 4, 7]]; S[:, 0, 3:] = x9[:, [5, 6, 8]]
    S[:, 1, :2] = (200, 0); S[:, 2, :2] = (0, 200)
    ellk = [T.game_terms(S)[0]]
    for k in range(K):
        Tq = np.zeros((nb, 4, 2)); Tq[:, :, 0] = G.FMAX; Tq[:, 0] = Pth[:, k]; Tq[:, 3] = Eth[:, k]
        S = G.step_dt(S, Tq, dt); ellk.append(T.game_terms(S)[0])
    J21 = np.min(np.stack(ellk, 1), 1)
    return np.abs(J21 - J9)[okn].max(), int(okn.sum()), nb

e05, n05, _ = g2(0.5); e3, n3, nb = g2(3.0)
e2 = max(e05, e3)
record('G2', e2 <= 1e-6, f'{e2:.1e}', f'|J_21D - J_9D| capture-mode score; {n05}/{nb} (0.5 s) and {n3}/{nb} (3 s) '
       'random-thrust paths that stay in the 9D box')

# ------------------------------------------------------------------ G5 knots vs per-step on the 1v1 game
def starts_1v1(nb, r):
    S = np.zeros((nb, 4, 6)); ang = r.uniform(-np.pi, np.pi, nb); dist = r.uniform(2, 6, nb)
    S[:, 3, :2] = np.stack([dist*np.cos(ang), dist*np.sin(ang)], 1)
    S[:, 3, 2] = r.uniform(-np.pi, np.pi, nb); S[:, 0, 2] = ang + r.uniform(-np.pi/3, np.pi/3, nb)
    S[:, 0, 3], S[:, 3, 3] = r.uniform(.3, 1, nb), r.uniform(.3, 1, nb)
    S[:, 1, :2] = (200, 0); S[:, 2, :2] = (0, 200)
    return S

def coast(S):
    Tq = np.zeros((len(S), 2)); Tq[:, 0] = G.FMAX; return Tq

def g5_side(S0, side, b, seed, h=3.0, n=100, iters=10, sigmas=(0.7, 0.4, 0.2)):
    """side 'e': evader searches vs greedy P1; side 'p': P1 searches vs fleeing evader. Capture-mode score."""
    K = round(h/0.02); dt = h/K; B = len(S0); r = np.random.default_rng(seed)
    def run(Wknots, S):
        Sx = S.copy(); ell = [T.game_terms(Sx)[0]]
        for k in range(K):
            Tq = np.zeros((len(Sx), 4, 2)); Tq[:, :, 0] = G.FMAX
            w = G.knots_to_thrust(Wknots[:, k//b])
            if side == 'e': Tq[:, 0] = T.team_greedy(Sx)[:, 0]; Tq[:, 3] = w
            else:           Tq[:, 0] = w; Tq[:, 3] = T.ev_flee(Sx)
            Sx = G.step_dt(Sx, Tq, dt); ell.append(T.game_terms(Sx)[0])
        return np.min(np.stack(ell, 1), 1)
    # seed: the rule this side would play (flee for E, greedy for P), as a per-step log, averaged into knots
    Sx = S0.copy(); log = np.zeros((B, K, 2))
    for k in range(K):
        Tq = np.zeros((B, 4, 2)); Tq[:, :, 0] = G.FMAX
        Tq[:, 0] = T.team_greedy(Sx)[:, 0]; Tq[:, 3] = T.ev_flee(Sx)
        log[:, k] = Tq[:, 3] if side == 'e' else Tq[:, 0]
        Sx = G.step_dt(Sx, Tq, dt)
    seeds = [G.log_to_knots(log, b), np.zeros((B, -(-K//b), 2))]
    sgn = 1.0 if side == 'e' else -1.0                                        # maximise for E, minimise for P
    C0 = np.stack(seeds, 1); J0 = sgn*run(C0.reshape(-1, *C0.shape[2:]), np.repeat(S0, 2, 0)).reshape(B, 2)
    best = C0[np.arange(B), J0.argmax(1)]; bestJ = J0.max(1)
    for it in range(iters):
        C = G.project(best[:, None] + sigmas[it % 3]*r.standard_normal((B, n) + best.shape[1:])); C[:, 0] = best
        J = sgn*run(C.reshape(-1, *C.shape[2:]), np.repeat(S0, n, 0)).reshape(B, n)
        j = J.argmax(1); imp = J[np.arange(B), j] > bestJ
        best = np.where(imp[:, None, None], C[np.arange(B), j], best); bestJ = np.where(imp, J[np.arange(B), j], bestJ)
    return sgn*bestJ

S1 = starts_1v1(48, np.random.default_rng(55))
d5 = []
for side in ('e', 'p'):
    yk = g5_side(S1, side, 5, seed=9); ys = g5_side(S1, side, 1, seed=9)
    d5.append(np.abs(yk - ys)); print(f"   G5 side {side}: knots mean {yk.mean():+.3f}, per-step mean {ys.mean():+.3f}, "
                                     f"knots better at {int(((yk > ys) if side == 'e' else (yk < ys)).sum())}/48", flush=True)
d5 = np.concatenate(d5); med, p95 = np.median(d5), np.quantile(d5, .95)
record('G5', med <= 0.05 and p95 <= 0.15, f'median {med:.3f} m, p95 {p95:.3f} m',
       '|y(b=5) - y(per step)|, 1v1 game, 3 s, 48 starts x 2 sides, n=100, 10 iterations, same seeds')
# G5 diagnostic (information only, added after G5 was first run; does not change G5's verdict):
# same comparison with 40 iterations, to see whether the disagreement is the knot restriction or under-converged search
d5b, better = [], []
for side in ('e', 'p'):
    yk = g5_side(S1, side, 5, seed=9, iters=40); ys = g5_side(S1, side, 1, seed=9, iters=40)
    d5b.append(np.abs(yk - ys)); better.append(int(((yk > ys) if side == 'e' else (yk < ys)).sum()))
d5b = np.concatenate(d5b)
record('G5d', None, f'median {np.median(d5b):.3f} m, p95 {np.quantile(d5b, .95):.3f} m',
       f'diagnostic, 40 iterations; knots better than per-step at E {better[0]}/48, P {better[1]}/48')

# ------------------------------------------------------------------ rung-0 trial: G3, G4, G7 (info)
zs, tags, _ = G.SM.sample_states(64, 3, np.random.default_rng(20261213))
inside0 = (np.maximum(*T.game_terms(G.z_to_world(zs))[1:3]) <= 0)
tg = time.time()
out = G.generate(zs, 0.5, np.random.default_rng(1), n=100, iters=10)
cost = time.time() - tg
record('G3', out['replay_drift'] <= 2e-5, f"{out['replay_drift']:.1e}", 'max |J replay (batch of one) - J search|, both sides, 64 starts')
vE = G.row_validity(out['rowsE'], 0.5); vP = G.row_validity(out['rowsP'], 0.5)
bad = sum(v[k] for v in (vE, vP) for k in ('bad_lower', 'bad_upper', 'bad_time', 'out_of_box'))
record('G4', bad == 0, f'{bad} bad', f"rows E {vE['n']}, P {vP['n']}; details E {vE} P {vP}; "
       f"paths that left the box: E {int((~out['validE']).sum())}, P {int((~out['validP']).sum())}")
okb = out['validE'] & out['validP'] & np.isfinite(out['yE']) & np.isfinite(out['yP'])
cross = (out['yP'] > out['yE'] + 0.05)[okb]; gap = (out['yE'] - out['yP'])[okb]
record('G7', None, f'crossing share {cross.mean():.3f}', f'median gap {np.median(gap):.3f} m, max {gap.max():.3f} m '
       f'over {int(okb.sum())} starts whose paths stay in the box (threshold for later rungs: share <= 0.05); '
       f'starts with g_0 <= 0 (contained, clear): {int(inside0.sum())}/64; crossing starts: {np.nonzero(cross)[0].tolist()}')
record('cost', None, f'{cost:.0f} s', f"rung 0 (h=0.5 s), 64 starts, both sides, n=100, 10 iterations: "
       f"{cost/64:.2f} s per start on CPU; evader rule chosen for y^P: GAP {int((out['ev_used'] == 'GAP').sum())}, "
       f"ST {int((out['ev_used'] == 'ST').sum())}")
results['trial'] = dict(yE=out['yE'].tolist(), yP=out['yP'].tolist(), inside0=inside0.tolist(),
                        tags=[str(t) for t in tags])
results['seconds'] = time.time() - t0
(HERE / 'checks_results.json').write_text(json.dumps(results, indent=1))
np.savez_compressed(HERE / 'rung0_trial_rows.npz', **{f'{s}_{k}': out[f'rows{s}'][k] for s in ('E', 'P')
                    for k in ('z', 'tau', 'y', 'w', 'start', 'k')})
print(f"done in {results['seconds']:.0f} s")
