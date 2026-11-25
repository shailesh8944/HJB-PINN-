"""Isolated ExactBC ASV experiment; leaves the existing trainers unchanged.

ExactBC pretraining suppresses O(z,0); curriculum minimizes only the HJI-VI.
Heading embedding is an explicitly labeled ASV representation experiment.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

import train_overnight as physics
from train_deepreach_uniform_9d import STATE_LO, STATE_HI, Sine, uniform_states, value_and_grads
from validate_deepreach_uniform_9d import evaluate


class ExactBCASV(nn.Module):
    def __init__(self, hidden=512, layers=3, horizon=20.0, scale=25.0, periodic=True):
        super().__init__()
        lo, hi = torch.tensor(STATE_LO), torch.tensor(STATE_HI)
        self.register_buffer('mid', (lo + hi) / 2)
        self.register_buffer('state_half', (hi - lo) / 2)
        self.horizon, self.scale, self.periodic = horizon, scale, periodic
        inputs = 11 if periodic else 10
        modules = [nn.Linear(inputs, hidden), Sine(30)]
        for _ in range(layers - 1):
            modules += [nn.Linear(hidden, hidden), Sine(30)]
        modules += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*modules)
        with torch.no_grad():
            linear = [m for m in self.net if isinstance(m, nn.Linear)]
            linear[0].weight.uniform_(-1 / inputs, 1 / inputs)
            for layer in linear[1:]:
                bound = math.sqrt(6 / layer.in_features) / 30
                layer.weight.uniform_(-bound, bound)

    def correction(self, inp):
        z, tau = inp[:, :9], inp[:, 9:10]
        q = (z - self.mid) / self.state_half
        if self.periodic:
            q = torch.cat((q[:, :2], z[:, 2:3].cos(), z[:, 2:3].sin(), q[:, 3:]), 1)
        return self.scale * self.net(torch.cat((tau / self.horizon, q), 1)).squeeze(1)

    def forward(self, inp):
        return (physics.terminal(inp[:, :9]) + inp[:, 9] * self.correction(inp))[:, None]


def restore_optimizer(optimizer, state, lr):
    optimizer.load_state_dict(state)
    # Checkpoint groups restore their old learning rate; honor this run's rate.
    for group in optimizer.param_groups:
        group['lr'] = lr


def save(path, model, optimizer, generator, config, phase, step):
    torch.save(dict(net=model.state_dict(), optimizer=optimizer.state_dict(),
                    generator_state=generator.get_state(), config=config,
                    phase=phase, step=step), path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--heading', choices=['raw', 'periodic'], default='periodic')
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--layers', type=int, default=3)
    p.add_argument('--points', type=int, default=65000)
    p.add_argument('--source-points', type=int, default=1000)
    p.add_argument('--pretrain-steps', type=int, default=50000)
    p.add_argument('--curriculum-steps', type=int, default=100000)
    p.add_argument('--hold-steps', type=int, default=0)
    p.add_argument('--horizon', type=float, default=2.5)
    p.add_argument('--network-horizon', type=float, default=20.0)
    p.add_argument('--scale', type=float, default=25.0)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--save-every', type=int, default=5000)
    a = p.parse_args()
    if min(a.points, a.hidden, a.layers, a.pretrain_steps, a.curriculum_steps,
           a.log_every, a.save_every) <= 0 or a.hold_steps < 0:
        p.error('counts must be positive; hold-steps may be zero')
    if not 0 <= a.source_points < a.points or min(a.horizon, a.network_horizon, a.lr, a.scale) <= 0:
        p.error('invalid source points, horizon, learning rate or scale')
    if a.out.exists():
        p.error('choose a new output directory')
    a.out.mkdir(parents=True)
    torch.manual_seed(a.seed)
    generator = torch.Generator(device=a.device).manual_seed(a.seed)
    model = ExactBCASV(a.hidden, a.layers, a.network_horizon, a.scale,
                       a.heading == 'periodic').to(a.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update(method='ExactBC-ASV-ablation', objective='mean(abs(max(V_tau-H,V-ell)))',
                  pretraining='mean(abs(O(z,0)))', physics_module='train_overnight',
                  uniform_sampling=True, additional_structure_losses=False)
    (a.out / 'config.json').write_text(json.dumps(config, indent=2))
    for phase, count in [('pretrain', a.pretrain_steps), ('curriculum', a.curriculum_steps),
                         ('hold', a.hold_steps)]:
        for step in range(1, count + 1):
            z = uniform_states(a.points, a.device, generator)
            active = 0.0 if phase == 'pretrain' else a.horizon * (
                step / a.curriculum_steps if phase == 'curriculum' else 1.0)
            tau = active * torch.rand(a.points, device=a.device, generator=generator)
            if a.source_points:
                tau[-a.source_points:] = 0
            optimizer.zero_grad(set_to_none=True)
            if phase == 'pretrain':
                loss = model.correction(torch.cat((z, tau[:, None]), 1)).abs().mean()
            else:
                v, vt, grad = value_and_grads(model, z, tau)
                loss = torch.maximum(vt - physics.game_hamiltonian(z, grad),
                                     v - physics.terminal(z)).abs().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite loss; stopping experiment')
            loss.backward()
            optimizer.step()
            if step == 1 or step % a.log_every == 0 or step == count:
                print(json.dumps(dict(phase=phase, step=step, active_horizon=active,
                                      loss=float(loss.detach()),
                                      actual_lr=optimizer.param_groups[0]['lr'])), flush=True)
            if step % a.save_every == 0 or step == count:
                save(a.out / f'{phase}_{step:06d}.pt', model, optimizer, generator, config, phase, step)
    model.eval()
    metrics, checks = evaluate(model, a.horizon, a.device)
    result = dict(metrics=metrics, checks=checks,
                  passed=all(c['pass'] for c in checks.values()))
    (a.out / 'validation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(validation=result)), flush=True)


if __name__ == '__main__':
    main()
