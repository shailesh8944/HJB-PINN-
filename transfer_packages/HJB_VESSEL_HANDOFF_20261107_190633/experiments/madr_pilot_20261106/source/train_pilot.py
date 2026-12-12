"""Matched baseline/MADR pilot with mandatory evaluation at every rung.

Configuration is the single source of parameters. A failed stage is held up to
the fixed budget, then stopped. Earlier stages are retested for forgetting.
There are no old weights, static long-horizon labels, or controller assists.
"""
import argparse
import json
import time
import shutil
from pathlib import Path

import torch

from pilot_core import (ROOT, Value, dump, sha, derivatives, values, sample_states,
                        target_states, search, check_targets, save_model, load_model, gate)
from vessel_dynamics import game_vi_residual
from evaluate_pilot import evaluate


def dataset(model, horizon, cfg, gen, seed):
    n = cfg['training']['mpc_states']
    z = target_states(n, next(model.parameters()).device, gen)
    zs, ts, ys, details = [], [], [], []
    # Every label uses its own rollout horizon, including the current boundary.
    for j, fraction in enumerate((.25, .5, 1.)):
        h = horizon*fraction
        rows = z[j::3]
        p, _, pd = search(model, rows, h, cfg['mpc'], 'p', seed+2*j)
        e, _, ed = search(model, rows, h, cfg['mpc'], 'e', seed+2*j+1)
        zs.append(rows); ts.append(rows.new_full((len(rows),), h))
        ys.append(torch.stack((p, e), 1)); details.append({'horizon': h, 'p': pd, 'e': ed})
    z, t, y = torch.cat(zs), torch.cat(ts), torch.cat(ys)
    check_targets(z, t, y, horizon)
    return z.detach(), t.detach(), y.detach(), details


def run_one(cfg, variant, seed, out, device):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    if device.startswith('cuda'): torch.cuda.manual_seed_all(seed)
    gen = torch.Generator(device=device).manual_seed(1000+seed)
    # Separate stream prevents MPC sampling from changing the PDE collocation sequence.
    data_gen = torch.Generator(device=device).manual_seed(2000+seed)
    model = Value(cfg['network']).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['training']['lr'])
    train = cfg['training']
    start = time.monotonic()
    history, passed = [], []
    for stage, horizon in enumerate(cfg['horizons']):
        targets = None
        accepted = False
        for update in range(1, train['steps_per_stage']+1):
            if variant == 'madr' and update >= train['mpc_warmup'] and (
                    targets is None or (update-train['mpc_warmup']) % train['mpc_refresh'] == 0):
                t0 = time.monotonic()
                targets = dataset(model, horizon, cfg, data_gen, 50000+seed*10000+stage*3000+update)
                zt, tt, yt, details = targets
                torch.save({'states': zt.cpu(), 'times': tt.cpu(), 'values': yt.cpu(),
                            'approximate': True, 'horizon': horizon, 'update': update,
                            'details': details}, out/f'targets_stage{stage}_{update}.pt')
                print(json.dumps({'variant': variant, 'seed': seed, 'horizon': horizon,
                                  'targets_update': update, 'generation_seconds': time.monotonic()-t0}), flush=True)
            # Each rung expands from terminal to current horizon, then holds.
            current = min(horizon, horizon*update/max(1, train['mpc_warmup']))
            z = sample_states(train['batch'], device, gen)
            tau = current*torch.rand(len(z), device=device, generator=gen)
            v, vt, grad = derivatives(model, z, tau, graph=True)
            pde = game_vi_residual(z, v, vt, grad).abs().mean()
            supervised = pde.new_zeros(())
            if targets is not None:
                zt, tt, yt, _ = targets
                mask = tt <= current+1e-7
                if not mask.any(): raise RuntimeError('no eligible same-horizon targets')
                pred = values(model, zt[mask], tt[mask])
                supervised = (pred[:, None]-yt[mask]).abs().mean(0).sum()
            loss = pde + train['mpc_weight']*supervised
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train['gradient_clip'], error_if_nonfinite=True)
            opt.step()
            if update % 100 == 0:
                entry = {'variant': variant, 'seed': seed, 'stage': stage, 'update': update,
                         'horizon': horizon, 'pde': float(pde.detach()), 'data': float(supervised.detach()),
                         'gradient_norm': float(norm), 'elapsed': time.monotonic()-start}
                with (out/'progress.jsonl').open('a') as f: f.write(json.dumps(entry, allow_nan=False)+'\n')
                print(json.dumps(entry), flush=True)
            if update % train['check_every'] == 0 or update == train['steps_per_stage']:
                save_model(out/'pending_evaluation.pt', model, opt,
                           {'variant':variant,'seed':seed,'horizon':horizon,'update':update,
                            'non_deployment':True,'evaluation_pending':True,'config':cfg})
                reports = [evaluate(model, h, cfg) for h in passed+[horizon]]
                failures = {str(r['horizon']): gate(r['metrics'], cfg['screening_limits']) for r in reports}
                accepted = not any(failures.values())
                metadata = {'variant': variant, 'seed': seed, 'horizon': horizon, 'update': update,
                            'non_deployment': True, 'accepted_screening': accepted,
                            'failures': failures, 'config': cfg}
                ck = out/f'stage{stage}_step{update}.pt'
                save_model(ck, model, opt, metadata)
                # Test persistence of value AND control, including the wrapper.
                reloaded, _ = load_model(ck, device)
                from pilot_core import policy
                with torch.no_grad():
                    vp = (values(model, z[:16], horizon)-values(reloaded, z[:16], horizon)).abs().max()
                    ap, ae = policy(model, z[:16], horizon)
                    bp, be = policy(reloaded, z[:16], horizon)
                    error = max(float(vp), float((ap-bp).abs().max()), float((ae-be).abs().max()))
                    if error > 1e-6: raise RuntimeError('checkpoint value/control round trip failed')
                dump(out/f'stage{stage}_step{update}.json', {'metadata': metadata, 'reports': reports, 'roundtrip_max': error})
                history.append(metadata)
                print(json.dumps({'evaluation': metadata}), flush=True)
                if accepted:
                    passed.append(horizon)
                    break
        if not accepted:
            break
    result = {'variant': variant, 'seed': seed, 'accepted_horizons': passed,
              'status': 'screening_pass' if len(passed) == len(cfg['horizons']) else 'stopped_at_failed_stage',
              'elapsed_seconds': time.monotonic()-start, 'history': history}
    dump(out/'result.json', result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, default=ROOT/'experiment.json')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg['production_allowed'] or cfg['status'] != 'non_deployment_diagnostic':
        raise RuntimeError('this launcher is non-deployment only')
    if cfg['horizons'] != sorted(set(cfg['horizons'])) or max(cfg['horizons']) > 1.5:
        raise ValueError('invalid or out-of-pilot horizon schedule')
    # Require tested exact source/config before any training, including a pilot.
    ready = json.loads((ROOT/'verification'/'preflight.json').read_text())
    expected = {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}
    if not ready['passed'] or ready['source_sha256'] != expected or ready['config_sha256'] != sha(args.config):
        raise RuntimeError('preflight missing, failed or stale')
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(Path(__file__).parent, args.out/'source_snapshot', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'verification'/'preflight.json', args.out/'preflight.json')
    dump(args.out/'config.json', cfg)
    results = []
    for seed in cfg['seed_list']:
        for variant in cfg['variants']:
            results.append(run_one(cfg, variant, seed, args.out/f'{variant}_seed{seed}', args.device))
            dump(args.out/'results.json', results)


if __name__ == '__main__': main()
