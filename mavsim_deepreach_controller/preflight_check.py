#!/usr/bin/env python3
"""Exercise control_loop locally BEFORE spending a MAVSIM session code.

Three session codes were burned on a `NameError: name '_t' is not defined`
inside control_loop. `base_controller` CATCHES control-loop exceptions and logs
them, so the run looks like "the simulation never published state": zero CSV
rows, zero diagnostics, no engagement. The failure is indistinguishable from a
dead session unless you read the docker log carefully.

A compile check does not catch it - the module compiles fine, the name is only
resolved at call time. This runs the real control_loop against synthetic vessel
states and fails loudly if anything raises.
"""
import glob, os, sys, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

stub = types.ModuleType('base_controller')
class BaseController:
    def __init__(self, *a, **k): pass
    def get_thruster_names(self, name): return ['th_01', 'th_02']
stub.BaseController = BaseController
sys.modules['base_controller'] = stub

models = os.environ.get('DEEPREACH_MODEL_PATH') or ','.join(sorted(glob.glob(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_ens_*.npz'))))
if not models:
    print('PREFLIGHT FAIL: no model files', file=sys.stderr); sys.exit(1)
os.environ['DEEPREACH_MODEL_PATH'] = models
os.environ.setdefault('DEEPREACH_SYMMETRISE', '1')

import deepreach_controller as dc


def vessel(x, y, psi, t):
    return types.SimpleNamespace(
        position=types.SimpleNamespace(x=x, y=y, z=0.0),
        euler_angles=types.SimpleNamespace(x=0., y=0., z=psi),
        linear_velocity=types.SimpleNamespace(x=0.8, y=0., z=0.),
        angular_velocity=types.SimpleNamespace(x=0., y=0., z=0.),
        timestamp=t)


c = dc.DeepReachController.__new__(dc.DeepReachController)
dc.DeepReachController.__init__(c)

try:
    for i in range(5):
        t = i*0.1
        out = c.control_loop({'sookshma_01': vessel(0, 0, 0.0, t),
                              'sookshma_02': vessel(5, 0, 3.106, t)})
    c.control_loop({'sookshma_01': vessel(0, 0, 0.0, 0.5)})      # missing-vessel path
except Exception as e:
    import traceback; traceback.print_exc()
    print(f'PREFLIGHT FAIL: control_loop raised {type(e).__name__}: {e}', file=sys.stderr)
    sys.exit(1)

if not out or not isinstance(out, dict):
    print('PREFLIGHT FAIL: control_loop returned no commands', file=sys.stderr); sys.exit(1)

print(f'preflight OK: {c._calls} calls, policy {c._policy_ms:.2f} ms, '
      f'{len(models.split(","))} model(s), commands for {sorted(out)}')
