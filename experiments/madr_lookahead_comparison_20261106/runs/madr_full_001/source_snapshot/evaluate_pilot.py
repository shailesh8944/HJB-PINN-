"""Held-out finite-response screening. No verified value or safety certificate.

Evaluation searches a fixed Sobol sequence library, independently of training's
Gaussian incumbent refinement. Both still have finite strategy coverage. The
same frozen plant and integration routine are used; separate preflight probes
cross-check this routine in global coordinates.
"""
import math
import torch
from pilot_core import (evaluation_states, rollout, command, policy, values,
                        derivatives, terminal, reflect, sample_states)
from vessel_dynamics import game_vi_residual


@torch.no_grad()
def response_library(model, z, horizon, spec, player):
    n = spec['candidates'] * spec['iterations']
    segments = spec['segments']
    sobol = torch.quasirandom.SobolEngine(segments*2, scramble=True,
                                        seed=spec['seed']+(0 if player == 'p' else 17))
    q = sobol.draw(n).to(z.device).reshape(n, segments, 2)
    # Uniform disk rather than box clipping. Add constant and switching extremes.
    radius, angle = q[..., 0].sqrt(), 2*math.pi*q[..., 1]
    seq = torch.stack((radius*angle.cos(), radius*angle.sin()), -1)
    seq[0] = 0.
    for k in range(8):
        seq[k+1, :, 0] = math.cos(k*math.pi/4)
        seq[k+1, :, 1] = math.sin(k*math.pi/4)
    # Port/starboard choices with three possible switching times.
    for k in range(6):
        seq[9+k] = 0.
        seq[9+k, :, 1] = 1. if k % 2 else -1.
        seq[9+k, (1+k//2):, 1] *= -1.
    best, winners, valid_any = [], [], []
    exits = 0
    # Bound GPU memory; there is no opponent gradient graph through trajectories.
    for state in z:
        cost, ok, _ = rollout(model, state[None].expand(n, -1), horizon,
                             spec['dt'], player, seq)
        exits += int((~ok).sum())
        score = cost.masked_fill(~ok, float('inf') if player == 'p' else -float('inf'))
        ix = score.argmin() if player == 'p' else score.argmax()
        best.append(score[ix]); winners.append(seq[ix]); valid_any.append(bool(ok.any()))
    if not all(valid_any):
        raise RuntimeError('evaluation has no valid response for an anchor')
    return torch.stack(best), torch.stack(winners), exits/(len(z)*n)


def evaluate(model, horizon, cfg):
    device = next(model.parameters()).device
    z, names = evaluation_states(device)
    spec = cfg['evaluation']
    with torch.no_grad():
        prediction = values(model, z, horizon)
        self_j, ok, controls = rollout(model, z, horizon, spec['dt'])
        fine_self, fine_ok, _ = rollout(model, z, horizon, spec['fine_dt'])
        p, ps, pexit = response_library(model, z, horizon, spec, 'p')
        e, es, eexit = response_library(model, z, horizon, spec, 'e')
        pf, pok, _ = rollout(model, z, horizon, spec['fine_dt'], 'p', ps)
        ef, eok, _ = rollout(model, z, horizon, spec['fine_dt'], 'e', es)
        low, high = torch.minimum(p, self_j), torch.maximum(e, self_j)
        distance = (low-prediction).clamp_min(0) + (prediction-high).clamp_min(0)
        pgain, egain = (self_j-p).clamp_min(0), (e-self_j).clamp_min(0)
        vr = values(model, reflect(z), horizon)
        pr, er = policy(model, reflect(z), horizon)
        action = torch.cat((pr, er), 1)
        expected = controls*controls.new_tensor([1., -1., 1., -1.])
        monotonic = (prediction-values(model, z, horizon/2)).clamp_min(0)
        metrics = {
            'terminal_max': float((values(model, z, 0.)-terminal(z)).abs().max()),
            'reflection_value_max': float((prediction-vr).abs().max()),
            'reflection_control_max': float((action-expected).abs().max()),
            'obstacle_max': float((prediction-terminal(z)).clamp_min(0).max()),
            'floor_max': float((-1.-prediction).clamp_min(0).max()),
            'monotonic_max': float(monotonic.max()),
            'value_response_distance_mean': float(distance.mean()),
            'value_response_distance_max': float(distance.max()),
            'pursuer_improvement_max': float(pgain.max()),
            'evader_improvement_max': float(egain.max()),
            'dt_error_max': float(torch.stack(((self_j-fine_self).abs(), (p-pf).abs(), (e-ef).abs())).max()),
            'domain_exit_fraction': float((~(ok & fine_ok & pok & eok)).float().mean()),
            'false_safe_count': int(((prediction > .05) & (pf < -.05)).sum()),
            'candidate_exit_fraction_p': pexit,
            'candidate_exit_fraction_e': eexit,
            'selfplay_value_mae': float((prediction-self_j).abs().mean()),
            'pursuer_improvement_mean': float(pgain.mean()),
            'evader_improvement_mean': float(egain.mean()),
        }
    gen = torch.Generator(device=device).manual_seed(spec['seed']+300)
    probes = torch.cat((sample_states(256, device, gen), z), 0)
    times = horizon*torch.rand(len(probes), device=device, generator=gen)
    v, vt, grad = derivatives(model, probes, times)
    residual = game_vi_residual(probes, v.detach(), vt, grad)
    metrics['vi_mean'] = float(residual.abs().mean())
    metrics['vi_p95'] = float(residual.abs().quantile(.95))
    rows = [dict(name=name, state=state.tolist(), value=float(prediction[i]),
                 selfplay=float(self_j[i]), pursuer_response=float(p[i]),
                 evader_response=float(e[i]), pursuer_gain=float(pgain[i]),
                 evader_gain=float(egain[i]), raw_controls=controls[i].tolist())
            for i, (name, state) in enumerate(zip(names, z))]
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError('nonfinite evaluation')
    return {'horizon': horizon, 'metrics': metrics, 'anchors': rows,
            'qualification': 'finite-response screening, not certified minimax bounds'}
