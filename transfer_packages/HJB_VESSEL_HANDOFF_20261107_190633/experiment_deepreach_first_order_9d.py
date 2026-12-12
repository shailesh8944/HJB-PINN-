"""Bounded, matched cold-start architecture screen at fixed 1.5 seconds.

This is not a production horizon progression. Both arms receive identical raw
network initialization, uniform sample streams, optimizer settings and update
budgets. Their initial value functions differ by the ansatz under test. No
checkpoint is promoted, even if finite validation checks pass.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import train_overnight as physics
from deepreach_first_order_9d import FirstOrderDeepReachValue
from train_deepreach_uniform_9d import (
    PeriodicDeepReachValue, STATE_LO, STATE_HI, auxiliary_error,
    uniform_regime_vi_loss, uniform_states, value_and_grads)
from train_deepreach_uniform_gated_9d import save_checkpoint, upper_tail_mean, write_json
from validate_deepreach_uniform_9d import evaluate

PHYSICS_HASH = '1974327de5f1c3b3b8a454d7d457cf3f39d0580c3a996130ab9328cc2dfea33c'


def branch_metrics(a, b):
    a, b = a.detach(), b.detach()
    continuation = b < -.01
    masked = continuation & (a < b)
    return {'pde_abs_mean': float(a.abs().mean()),
            'obstacle_gap_abs_mean': float(b.abs().mean()),
            'continuation_fraction': float(continuation.float().mean()),
            'masked_continuation_fraction': float(masked.float().mean()),
            'masked_pde_abs_mean': float(a[masked].abs().mean()) if masked.any() else None,
            'continuation_pde_abs_mean': float(a[continuation].abs().mean()) if continuation.any() else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--updates', type=int, default=500)
    parser.add_argument('--points', type=int, default=131072)
    parser.add_argument('--source-points', type=int, default=2000)
    parser.add_argument('--validate-every', type=int, default=250)
    parser.add_argument('--hidden', type=int, default=512)
    parser.add_argument('--sine-layers', type=int, default=4)
    args = parser.parse_args()
    if args.out.exists() or args.updates < 1 or args.validate_every < 1:
        parser.error('new output directory and positive update counts required')
    if not 0 < args.source_points < args.points:
        parser.error('invalid source subset')
    assert hashlib.sha256(Path(physics.__file__).read_bytes()).hexdigest() == PHYSICS_HASH
    torch.set_num_threads(4)
    args.out.mkdir(parents=True)
    manifest = {'status': 'running', 'horizon': 1.5, 'promotion_allowed': False,
                'purpose': 'matched cold-start architecture screen; not a recovered trained checkpoint',
                'updates_per_arm': args.updates, 'arms': {}}
    write_json(args.out/'manifest.json', manifest)
    for arm, cls in [('control', PeriodicDeepReachValue), ('exact_slope', FirstOrderDeepReachValue)]:
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        model = cls(hidden=args.hidden, sine_layers=args.sine_layers).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-6)
        generator = torch.Generator(device='cuda').manual_seed(947111)
        directory = args.out/arm
        directory.mkdir()
        arch = {'hidden': args.hidden, 'sine_hidden_layers': args.sine_layers,
                'value_scale': 25., 'heading_encoding': 'cos_sin', 'exact_terminal': True}
        slope_weight = .5
        if arm == 'exact_slope':
            arch.update(value_ansatz='exact_initial_slope_v1', blend_time_seconds=.5)
            slope_weight = 0. # Enforced algebraically, still measured by validator.
        config = {'architecture': arch, 'horizon_seconds': 20., 'active_horizon': 1.5,
                  'seed': 0, 'points': args.points, 'source_points': args.source_points,
                  'state_lo': STATE_LO, 'state_hi': STATE_HI, 'lr': 5e-6,
                  'structure_weight': .1, 'terminal_slope_weight': slope_weight,
                  'tail_fraction': .05, 'structure_huber_beta': .01, 'slope_huber_beta': .05,
                  'vi_regime_balance': {'slow_yaw_weight': .5, 'slow_yaw_abs_max': .25},
                  'physics_sha256': PHYSICS_HASH, 'sampling': 'uniform states and times; fixed zero-time subset',
                  'targeted_sampling': False, 'initialization': 'from scratch, shared raw network weights',
                  'promotion_allowed': False, 'updates': args.updates}
        write_json(directory/'config.json', config)
        history = []
        manifest['active_arm'] = arm
        manifest['arms'][arm] = {'status': 'running', 'checkpoints': []}
        write_json(args.out/'manifest.json', manifest)
        initial_hash = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes()
                                              for p in model.net.parameters())).hexdigest()
        manifest['arms'][arm]['initial_raw_network_sha256'] = initial_hash
        started = time.monotonic()

        def validate(step):
            cp = directory/f'step{step:05d}.pt'
            save_checkpoint(cp, model, optimizer, generator, config, 0, step, step, 1.5, history)
            model.eval()
            seeds = (81091, 947201, 947202, 947203) if step == args.updates else (81091,)
            results = []
            for seed in seeds:
                metrics, checks = evaluate(model, 1.5, 'cuda', validation_seed=seed)
                row = {'checkpoint': str(cp.resolve()), 'step': step, 'validation_seed': seed,
                       'metrics': metrics, 'checks': checks,
                       'passed': all(c['pass'] for c in checks.values()),
                       'failed': [k for k, c in checks.items() if not c['pass']]}
                write_json(directory/f'step{step:05d}.seed{seed}.json', row)
                results.append(row)
            manifest['arms'][arm]['checkpoints'].extend(results)
            write_json(args.out/'manifest.json', manifest)
            model.train()
            print(json.dumps({'arm': arm, 'validation_step': step,
                              'uniform': results[0]['metrics']['vi_uniform_l1'],
                              'failed': results[0]['failed']}), flush=True)

        validate(0)
        for step in range(1, args.updates+1):
            z = uniform_states(args.points, 'cuda', generator)
            tau = 1.5*torch.rand(args.points, device='cuda', generator=generator)
            tau[-args.source_points:] = 0
            optimizer.zero_grad(set_to_none=True)
            v, vt, grad = value_and_grads(model, z, tau)
            a, b = vt-physics.game_hamiltonian(z, grad), v-physics.terminal(z)
            residual = torch.maximum(a, b)
            vi = uniform_regime_vi_loss(residual, z, .5, .25)
            obstacle = upper_tail_mean(auxiliary_error(b.clamp_min(0), .01), .05)
            more = tau+(1.5-tau)*torch.rand(args.points, device='cuda', generator=generator)
            vmore = model(torch.cat((z, more[:, None]), 1)).squeeze(1)
            mono = upper_tail_mean(auxiliary_error((vmore-v).clamp_min(0), .01), .05)
            slope = torch.zeros((), device='cuda')
            if slope_weight:
                from validate_deepreach_uniform_9d import terminal_slope
                slope = upper_tail_mean(auxiliary_error(vt[-args.source_points:]
                                        -terminal_slope(z[-args.source_points:]), .05), .05)
            loss = vi+.1*(obstacle+mono)+slope_weight*slope
            if not torch.isfinite(loss):
                raise RuntimeError(f'nonfinite loss: {arm} step {step}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 50 == 0:
                row = {'arm': arm, 'step': step, 'loss': float(loss.detach()),
                       'vi_uniform': float(residual.detach().abs().mean()),
                       'vi_training_loss': float(vi.detach()), 'obstacle_tail': float(obstacle.detach()),
                       'monotonic_tail': float(mono.detach()), 'slope_tail': float(slope.detach()),
                       'gradient_norm': float(norm), 'seconds': time.monotonic()-started,
                       **branch_metrics(a, b)}
                history.append(row)
                print(json.dumps(row), flush=True)
            if step % args.validate_every == 0 or step == args.updates:
                validate(step)
        manifest['arms'][arm]['status'] = 'completed'
        write_json(args.out/'manifest.json', manifest)
        del model, optimizer, v, vt, grad, vmore, loss, a, b, residual, vi, obstacle, mono, slope
        torch.cuda.empty_cache()
    assert len({v['initial_raw_network_sha256'] for v in manifest['arms'].values()}) == 1
    manifest['status'] = 'completed_no_promotion'
    write_json(args.out/'manifest.json', manifest)


if __name__ == '__main__':
    main()
