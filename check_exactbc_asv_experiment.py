"""Read-only checkpoint audit and regression checks for the isolated experiment."""
import json
import math
import torch
from exactbc_asv_experiment import ExactBCASV, restore_optimizer
from train_deepreach_uniform_9d import UniformDeepReachValue, uniform_states, value_and_grads
import train_overnight as physics

torch.manual_seed(5)
z = uniform_states(64, 'cpu', torch.Generator().manual_seed(6))
m = ExactBCASV(hidden=32, layers=2)
v, vt, g = value_and_grads(m, z, torch.zeros(64))
assert torch.equal(v, physics.terminal(z))
assert g[:, 2:].abs().max() == 0
assert torch.allclose(vt, m.correction(torch.cat((z, torch.zeros(64, 1)), 1)))
left, right = z.clone(), z.clone()
left[:, 2], right[:, 2] = -math.pi, math.pi
vl, tl, gl = value_and_grads(m, left, torch.ones(64))
vr, tr, gr = value_and_grads(m, right, torch.ones(64))
assert torch.allclose(vl, vr, atol=1e-4)
assert torch.allclose(gl, gr, atol=1e-3)
o = torch.optim.Adam(m.parameters(), lr=2e-5)
restore_optimizer(o, o.state_dict(), 3e-7)
assert all(group['lr'] == 3e-7 for group in o.param_groups)
vv, tt, gg = value_and_grads(m, z, torch.ones(64))
loss = torch.maximum(tt - physics.game_hamiltonian(z, gg), vv - physics.terminal(z)).abs().mean()
loss.backward()
assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
print(json.dumps(dict(checks='PASS', periodic_value_error=float((vl-vr).detach().abs().max()),
                      periodic_gradient_error=float((gl-gr).detach().abs().max()))))
path = '/mnt/newvolume/HJB-PINN1/outputs/hji_9d_deepreach_uniform_slope_structured_gated_1p5_to10_seed0_20261013/run/seed0_02.5s_hold.pt'
s = torch.load(path, map_location='cpu', weights_only=True)
print(json.dumps(dict(audited_checkpoint=path,
                      actual_saved_lr=[g['lr'] for g in s['optimizer']['param_groups']],
                      configured_lr=s['config']['lr'])))
arch = s['config']['architecture']
old = UniformDeepReachValue(hidden=arch['hidden'], sine_layers=arch['sine_hidden_layers'],
                           value_scale=arch['value_scale'], horizon=s['config']['horizon_seconds'])
old.load_state_dict(s['net'])
left[:, 3] = right[:, 3] = 0.8
left[:, 5] = right[:, 5] = 0.8
left[:, [4, 6, 7, 8]] = 0
right[:, [4, 6, 7, 8]] = 0
vl, _, gl = value_and_grads(old, left, torch.full((64,), 2.5))
vr, _, gr = value_and_grads(old, right, torch.full((64,), 2.5))
print(json.dumps(dict(old_checkpoint_heading_seam_value_max=float((vl-vr).detach().abs().max()),
                      old_checkpoint_heading_seam_value_mean=float((vl-vr).detach().abs().mean()),
                      old_checkpoint_heading_seam_gradient_max=float((gl-gr).detach().abs().max()),
                      samples=64, horizon=2.5)))
