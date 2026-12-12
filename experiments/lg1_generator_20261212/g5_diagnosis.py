#!/usr/bin/env python3
"""G5 diagnosis (information only; G5's verdict and the O1 decision are unchanged).
Q1: at the starts where knots and per-step labels differ by > 0.15 m, which one is better?
Q2: is per-step search weaker because white per-step noise is filtered by the slow boat dynamics? Test: per-step
    search with sigma scaled by sqrt(5) (same trajectory-level push as one 0.1 s knot) and with knot-correlated noise.
Same 48 starts x 2 sides, n = 100, 10 iterations, seed 9 as G5.
"""
import numpy as np, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
src = (HERE / 'checks.py').read_text()
pre = src[:src.index('# ------------------------------------------------------------------ G1')]
g5 = src[src.index('def starts_1v1'):src.index('S1 = starts_1v1')]
ns = {'__file__': str(HERE / 'checks.py'), '__name__': 'checks_part'}; exec(compile(pre + g5, 'checks_part', 'exec'), ns)
G, g5_side, starts_1v1 = ns['G'], ns['g5_side'], ns['starts_1v1']
S1 = starts_1v1(48, np.random.default_rng(55))
out = {}
for side in ('e', 'p'):
    sgn = 1 if side == 'e' else -1
    yk = g5_side(S1, side, 5, seed=9); ys = g5_side(S1, side, 1, seed=9)
    ys5 = g5_side(S1, side, 1, seed=9, sigmas=tuple(np.sqrt(5)*np.array([0.7, 0.4, 0.2])))
    d = yk - ys; big = np.abs(d) > 0.15
    out[side] = dict(n_big=int(big.sum()), knots_better_in_big=int((sgn*d[big] > 0).sum()),
                     mean_knots=float(yk.mean()), mean_step=float(ys.mean()), mean_step_sigma_x_sqrt5=float(ys5.mean()),
                     med_abs_knots_vs_step=float(np.median(np.abs(d))),
                     med_abs_knots_vs_step_sqrt5=float(np.median(np.abs(yk - ys5))),
                     p95_knots_vs_step_sqrt5=float(np.quantile(np.abs(yk - ys5), .95)),
                     step_sqrt5_better_than_step=int((sgn*(ys5 - ys) > 0).sum()))
    print(side, out[side], flush=True)
allk = []
(HERE / 'g5_diagnosis.json').write_text(json.dumps(out, indent=1))
