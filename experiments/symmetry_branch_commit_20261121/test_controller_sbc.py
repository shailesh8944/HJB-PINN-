"""Offline checks of the MAVSIM SB1 layer (NumPy controller path).

1. Plant parity: controller _rollout_relative vs pilot_core.step (frozen plant).
2. Decision parity at 5 m / 180 deg with the torch SBC in sbc.py.
3. Closed loop at MAVSIM-like callback period (0.30 s ZOH, rolling 3 s query):
   raw vs SB1 at 5 m 180 deg, and off-symmetry 178 deg (layer must not fire).
"""
import json, math, os, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CTRL = os.path.join(HERE, '..', '..', 'mavsim_deepreach_controller')
sys.path.insert(0, CTRL)
stub = types.ModuleType('base_controller')
class BaseController:
    def __init__(self, *a, **k): pass
    def get_thruster_names(self, name): return ['th_01', 'th_02']
stub.BaseController = BaseController
sys.modules['base_controller'] = stub
os.environ['DEEPREACH_MODEL_PATH'] = os.path.join(CTRL, 'model_madr_3s_seed1_20261108.npz')
os.environ['DEEPREACH_CLOCK_MODE'] = 'rolling'
os.environ['DEEPREACH_QUERY_HORIZON_S'] = '3.0'
os.environ['DEEPREACH_LOG_DIR'] = os.path.join(HERE, 'controller_logs')
import deepreach_controller as dc  # noqa: E402


def make(sbc):
    os.environ['DEEPREACH_SYMMETRY_BRANCH_COMMIT'] = '1' if sbc else '0'
    c = dc.DeepReachController.__new__(dc.DeepReachController); dc.DeepReachController.__init__(c); return c


def z0(rng, head_deg, Y=0.0):
    h = math.radians(head_deg); return np.array([rng, Y, math.atan2(math.sin(h), math.cos(h)), 0, 0, 0, 0, 0, 0.])


out = {}
# 1. plant parity
import torch  # noqa: E402
sys.path.insert(0, os.path.join(HERE, '..', 'madr_3s_20261108', 'runs', 'diagnostic_001', 'source_snapshot'))
from pilot_core import step as tstep  # noqa: E402
c = make(False); rs = np.random.default_rng(0); err = 0.0
for _ in range(64):
    z = np.r_[rs.uniform(-6, 6, 2), rs.uniform(-3, 3), rs.uniform(0, 1, 1), rs.uniform(-.3, .3, 1), rs.uniform(0, 1, 1), rs.uniform(-.3, .3, 1), rs.uniform(-.8, .8, 2)]
    tp = np.array([rs.uniform(5, 30), rs.uniform(-2, 2)]); te = np.array([rs.uniform(5, 30), rs.uniform(-2, 2)])
    a = c._rollout_relative(z, tp, te, 0.1)
    b = tstep(torch.tensor(z[None]), torch.tensor(tp[None]), torch.tensor(te[None]), 0.1)[0].numpy()
    d = a - b; d[2] = math.atan2(math.sin(d[2]), math.cos(d[2])); err = max(err, float(np.abs(d).max()))
out['plant_parity_max_abs'] = err

# 2. decision at exact 180
c = make(True); q = c.policy.command(z0(5, 180), 3.0)
qq, act, choice = c._apply_symmetry_branch_commit(z0(5, 180), 0.01, q)
out['decision_5m_180'] = dict(choice=choice, active=act, scores=c._sbc_scores, ms=c._sbc_decision_ms,
                              evader_yaw=float(qq['evader_tau'][1]))


# 3. closed loop, ZOH callbacks
def run(sbc, z, period=0.30, T=15.0):
    c = make(sbc); t = 0.0; mn = math.hypot(z[0], z[1]); cap = None; fired = []
    while t < T:
        q = c.policy.command(z, 3.0)
        if sbc:
            q, a, ch = c._apply_symmetry_branch_commit(z, t, q)
            if ch not in ('', 'cooldown') and (not fired or fired[-1][1] != ch or a == 0): fired.append((round(t, 2), ch))
        z = c._rollout_relative(z, q['pursuer_tau'], q['evader_tau'], period); t += period
        d = math.hypot(z[0], z[1]); mn = min(mn, d)
        if not ((z >= c.policy.lo[:9]) & (z <= c.policy.hi[:9])).all(): return dict(min_sep_m=mn, exit_s=t, fired=fired)
        if d <= 1.0: cap = t; break
    return dict(min_sep_m=mn, capture_s=cap, fired=fired)


for name, z in [('5m_180', z0(5, 180)), ('4m_180', z0(4, 180)), ('5m_178', z0(5, 178)), ('5m_182', z0(5, 182))]:
    out[f'zoh0.30_{name}'] = dict(raw=run(False, z.copy()), sbc=run(True, z.copy()))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, 'controller_test.json'), 'w'), indent=1)
