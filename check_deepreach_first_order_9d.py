"""Independent derivative, boundary, and checkpoint compatibility checks."""
import ast
import hashlib
import json
import tempfile
from pathlib import Path

import torch
import train_overnight as physics
from deepreach_first_order_9d import FirstOrderDeepReachValue, initial_reach_slope
from train_deepreach_uniform_9d import uniform_states
from validate_deepreach_uniform_9d import load_checkpoint, terminal_slope


def main():
    torch.set_num_threads(4)
    torch.manual_seed(947101)
    model = FirstOrderDeepReachValue(hidden=32, sine_layers=2).double()
    gen = torch.Generator().manual_seed(947102)
    z = uniform_states(2048, 'cpu', gen).double()
    inp = torch.cat((z, torch.zeros(len(z), 1, dtype=z.dtype)), 1).requires_grad_(True)
    v = model(inp).squeeze(1)
    dv = torch.autograd.grad(v.sum(), inp)[0]
    result = {
        'terminal_max_error': float((v - physics.terminal(z)).detach().abs().max()),
        'nuisance_gradient_max': float(dv[:, 2:9].abs().max()),
        'initial_slope_max_error': float((dv[:, 9] - terminal_slope(z)).abs().max()),
    }
    assert result['terminal_max_error'] < 1e-12
    assert result['nuisance_gradient_max'] < 1e-12
    assert result['initial_slope_max_error'] < 1e-12
    p = torch.cat((z[:64], torch.full((64, 1), .2, dtype=z.dtype)), 1).requires_grad_(True)
    ad = torch.autograd.grad(model(p).sum(), p)[0]
    fd = []
    with torch.no_grad():
        for j in range(10):
            plus, minus = p.clone(), p.clone()
            plus[:, j] += 1e-6
            minus[:, j] -= 1e-6
            fd.append(((model(plus) - model(minus)) / 2e-6).squeeze(1))
    result['all_physical_input_fd_max_error'] = float((ad - torch.stack(fd, 1)).abs().max())
    assert result['all_physical_input_fd_max_error'] < 1e-6
    # Explicit switching-surface cases: closing, separating, and exactly zero.
    switch = torch.tensor([[2, 0, 0, u, 0, .5, 0, 0, 0]
                           for u in (.5-1e-6, .5, .5+1e-6)], dtype=z.dtype)
    assert torch.allclose(initial_reach_slope(switch),
                          torch.tensor([-1e-6, 0., 0.], dtype=z.dtype), atol=1e-12)
    sp = torch.cat((switch, torch.full((3, 1), .2, dtype=z.dtype)), 1).requires_grad_(True)
    assert torch.isfinite(torch.autograd.grad(model(sp).sum(), sp)[0]).all()
    # Real training uses gradients through physical-state derivatives.
    model.zero_grad()
    p = p.detach().requires_grad_(True)
    val = model(p).squeeze(1)
    grad = torch.autograd.grad(val.sum(), p, create_graph=True)[0]
    loss = torch.maximum(grad[:, 9] - physics.game_hamiltonian(p[:, :9], grad[:, :9]),
                         val - physics.terminal(p[:, :9])).abs().mean()
    loss.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
    assert sum(float(t.grad.abs().sum()) for t in model.parameters()) > 0
    # Float32 serialization is the actual training format.
    model = model.float()
    cfg = {'horizon_seconds': 20., 'architecture': {
        'hidden': 32, 'sine_hidden_layers': 2, 'value_scale': 25.,
        'heading_encoding': 'cos_sin', 'value_ansatz': 'exact_initial_slope_v1',
        'blend_time_seconds': .5}}
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'model.pt'
        torch.save({'net': model.state_dict(), 'config': cfg}, path)
        loaded, _ = load_checkpoint(path, 'cpu')
        assert torch.equal(model(p.float()), loaded(p.float()))
    # The entire validator calculation, original thresholds, and probes must
    # remain byte-for-byte identical as Python AST to the preserved baseline.
    before = Path('outputs/hji_9d_deepreach_smooth_aux_1p5_recovery_seed0_20261016/source_snapshot/validate_deepreach_uniform_9d.py')
    def definitions(path):
        tree = ast.parse(path.read_text())
        tree.body = [node for node in tree.body
                     if not (isinstance(node, ast.FunctionDef) and node.name == 'load_checkpoint')]
        return ast.dump(tree)
    assert definitions(before) == definitions(Path('validate_deepreach_uniform_9d.py'))
    assert hashlib.sha256(Path(physics.__file__).read_bytes()).hexdigest() == '1974327de5f1c3b3b8a454d7d457cf3f39d0580c3a996130ab9328cc2dfea33c'
    result.update({'switching_surface_finite': True, 'parameter_backprop_finite': True,
                   'serialization_identical': True, 'validator_functions_unchanged': True,
                   'confirmed_physics_hash_unchanged': True})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
