"""Runs the PROTOCOL.md matrix and writes results.json + verdicts.json."""
import json, math, time, sys
import torch
from sbc import (SBC, MPCPursuer, CKPT, load_model, initial, simulate, best_response,
                 pursuer_seq_from_neural, sha, EPS_SYM, YAW_EPS, HOLD, DELTA, THETAS, QUERY)

torch.set_num_threads(4)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
m, _ = load_model(CKPT, dev); m = m.double()
out = dict(checkpoint=str(CKPT), sha256=sha(CKPT), device=dev, query_s=QUERY,
           sbc=dict(eps_sym=EPS_SYM, yaw_eps=YAW_EPS, hold_s=HOLD, delta_m=DELTA, thetas_deg=THETAS))
HEAD = [180., 179.9, 180.1, 178., 182., 161., 199., 135.]
P1_CASES = [dict(range=r, heading=h) for r in (3., 4., 5.) for h in HEAD] + \
           [dict(range=5., heading=180., Y=0.3), dict(range=5., heading=180., Y=-0.3)]
SUB = [dict(range=r, heading=h) for r in (4., 5.) for h in (180., 179.9, 180.1, 178., 161., 135.)] + \
      [dict(range=5., heading=180., Y=0.3)]
EVADERS = {'raw': lambda: SBC(m, False), 'sbc+': lambda: SBC(m, True, 1.), 'sbc-': lambda: SBC(m, True, -1.)}


def rows(cases, r):
    res = []
    for i, c in enumerate(cases):
        res.append(dict(c, min_sep_m=r['min_sep_m'][i], capture_s=None if math.isnan(r['capture_s'][i]) else r['capture_s'][i],
                        exit_s=None if math.isnan(r['exit_s'][i]) else r['exit_s'][i],
                        init_p_yaw=r['init_yaw'][i][0], init_e_yaw=r['init_yaw'][i][1], sbc_log=r['log'][i]))
    return res


def log(*a):
    print(*a, flush=True)


t0 = time.time()
z1 = initial(P1_CASES, dev)
for dt in (0.025, 0.05):
    for name, f in EVADERS.items():
        out[f'P1_{name}_dt{dt}'] = rows(P1_CASES, simulate(m, z1, f(), 'neural', dt))
    log('P1 dt', dt, 'done', round(time.time() - t0), 's')

zs = initial(SUB, dev)
for name in ('raw', 'sbc+'):
    r = simulate(m, zs, EVADERS[name](), 'mpc', 0.025, mpc=MPCPursuer(m, seed=0))
    out[f'P2_{name}'] = rows(SUB, r); log('P2', name, round(time.time() - t0), 's')

for name in ('raw', 'sbc+', 'sbc-'):
    warm = pursuer_seq_from_neural(m, zs, EVADERS[name]())
    seq, best = best_response(m, zs, EVADERS[name], seed_seq=warm)
    r = simulate(m, zs, EVADERS[name](), 'seq', 0.025, pseq=seq)  # replay at finer dt
    out[f'P3_{name}'] = [dict(x, search_best_min_sep_dt05=float(best[i])) for i, x in enumerate(rows(SUB, r))]
    log('P3', name, round(time.time() - t0), 's')

# decision cost on CPU, single state (MAVSIM-like)
mc, _ = load_model(CKPT, 'cpu'); mc = mc.double(); ev = SBC(mc, True); ev.reset(1, 'cpu')
zc = initial([dict(range=5., heading=180.)], 'cpu'); ts = []
for _ in range(3):
    a = time.perf_counter(); ev.decide(zc); ts.append((time.perf_counter() - a) * 1e3)
out['cpu_decision_ms'] = ts
out['elapsed_s'] = time.time() - t0
(open('results.json', 'w')).write(json.dumps(out, indent=1, allow_nan=False))
log('wrote results.json', round(time.time() - t0), 's')
