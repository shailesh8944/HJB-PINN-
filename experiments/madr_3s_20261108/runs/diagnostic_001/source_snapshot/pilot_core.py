"""Short-horizon MADR adaptation; all controls are raw value-gradient controls.

Frozen physics modules are byte-identical to the prior snapshot. Time is
negative remaining time. Training targets use full short-horizon rollouts,
without a bootstrapped terminal value. No certified-value claims are made.
"""
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn

from config import STATE_LO, STATE_HI, M11, M22, M23, DELTA, FMAX, ALPHA_U, ALPHA_R
from value_network import SIREN
from vessel_dynamics import drift0, terminal, optimal_controls, game_vi_residual

SIGNS = (1., -1., -1., 1., -1., 1., -1., -1., -1.)
ROOT = Path(__file__).resolve().parents[1]


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reflect(z):
    return z * z.new_tensor(SIGNS)


class Value(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = dict(spec)
        self.net = SIREN(STATE_LO + [-spec['time_scale']], STATE_HI + [0.],
                         spec['hidden'], spec['layers'], spec['w0'])
        with torch.no_grad():
            self.net.net[-1].weight.zero_()
            self.net.net[-1].bias.fill_(-4. if spec['nonneg'] else 0.)

    def correction(self, x):
        n = self.net(x)
        return torch.nn.functional.softplus(n) if self.spec['nonneg'] else n

    def forward(self, x):
        n = self.correction(x)
        if self.spec['reflection']:
            xr = torch.cat((reflect(x[:, :9]), x[:, 9:]), 1)
            n = .5 * (n + self.correction(xr))
        return terminal(x[:, :9])[:, None] + x[:, 9:] * n


def derivatives(model, z, tau, graph=False):
    with torch.enable_grad():
        t = torch.as_tensor(tau, device=z.device, dtype=z.dtype).expand(len(z))
        x = torch.cat((z.detach(), -t[:, None]), 1).requires_grad_(True)
        v = model(x).squeeze(1)
        g = torch.autograd.grad(v.sum(), x, create_graph=graph)[0]
    return v, g[:, 9], g[:, :9]


def policy(model, z, tau):
    _, _, g = derivatives(model, z, tau)
    p, e = optimal_controls(g)
    return p.detach(), e.detach()


def values(model, z, tau):
    t = torch.as_tensor(tau, device=z.device, dtype=z.dtype).expand(len(z))
    return model(torch.cat((z, -t[:, None]), 1)).squeeze(1)


def save_model(path, model, optimizer, metadata):
    torch.save({'schema': 1, 'network': model.spec, 'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict() if optimizer else None,
                'metadata': metadata}, path)


def load_model(path, device):
    data = torch.load(path, map_location=device, weights_only=False)
    if data['schema'] != 1:
        raise ValueError('unsupported checkpoint schema')
    m = Value(data['network']).to(device)
    m.load_state_dict(data['state_dict'], strict=True)
    return m.eval(), data


def rhs(z, p, e):
    d = drift0(z)
    for c, iu, iv, ir in ((p, 5, 6, 8), (e, 3, 4, 7)):
        d[:, iu] += c[:, 0] / M11
        d[:, iv] -= M23 * c[:, 1] / DELTA
        d[:, ir] += M22 * c[:, 1] / DELTA
    return d


def step(z, p, e, dt):
    # Zero-order-held inputs, RK4 plant. Policy is refreshed every control step.
    a = rhs(z, p, e)
    b = rhs(z + .5*dt*a, p, e)
    c = rhs(z + .5*dt*b, p, e)
    d = rhs(z + dt*c, p, e)
    out = z + dt*(a + 2*b + 2*c + d)/6
    out[:, 2] = torch.atan2(out[:, 2].sin(), out[:, 2].cos())
    return out


def contained(z):
    lo, hi = z.new_tensor(STATE_LO), z.new_tensor(STATE_HI)
    return torch.isfinite(z).all(1) & (z >= lo-1e-6).all(1) & (z <= hi+1e-6).all(1)


def project(a):
    return a / a.norm(dim=-1, keepdim=True).clamp_min(1.)


def command(a):
    return a * a.new_tensor([ALPHA_U, ALPHA_R]) + a.new_tensor([FMAX, 0.])


@torch.no_grad()
def rollout(model, states, horizon, dt, player=None, sequences=None):
    """Each searched sequence faces feedback at its own visited states.

    Returns minimum margin, domain validity, and initial raw controls.
    Domain exits invalidate the entire trajectory, never silently clip it.
    """
    z = states.clone()
    nsteps = math.ceil(horizon/dt - 1e-9)
    h = horizon/nsteps
    cost = terminal(z)
    valid = contained(z)
    first = None
    for k in range(nsteps):
        p, e = policy(model, z, horizon-k*h)
        if first is None:
            first = torch.cat((p, e), 1)
        if sequences is not None:
            j = min(sequences.shape[1]-1, int(k*sequences.shape[1]/nsteps))
            u = command(sequences[:, j])
            if player == 'p': p = u
            elif player == 'e': e = u
            else: raise ValueError('player must be p or e')
        next_z = step(z, p, e, h)
        good = contained(next_z)
        valid &= good
        # Keep failed states finite to avoid contaminating other batch entries.
        z = torch.where(good[:, None], next_z, z)
        cost = torch.minimum(cost, terminal(z))
    return cost, valid, first


@torch.no_grad()
def search(model, states, horizon, spec, player, seed):
    """Best-sample Gaussian refinement, not a global optimization certificate."""
    gen = torch.Generator(device=states.device).manual_seed(seed)
    b, n, s = len(states), spec['candidates'], spec['segments']
    mean = states.new_zeros(b, s, 2)
    best = states.new_full((b,), float('inf') if player == 'p' else -float('inf'))
    found = torch.zeros(b, dtype=torch.bool, device=states.device)
    exits = 0
    for it in range(spec['iterations']):
        seq = project(mean[:, None] + spec.get('sigma', .7) *
                      torch.randn(b, n, s, 2, device=states.device, generator=gen))
        # Explicit incumbent and diverse constant controls, including the centre.
        seq[:, 0] = mean
        if it == 0:
            angles = torch.arange(8, device=states.device) * (math.pi/4)
            seq[:, 1:9] = torch.stack((angles.cos(), angles.sin()), 1)[None, :, None, :]
        cost, ok, _ = rollout(model, states.repeat_interleave(n, 0), horizon,
                             spec['dt'], player, seq.reshape(b*n, s, 2))
        exits += int((~ok).sum())
        cost = cost.reshape(b, n)
        ok = ok.reshape(b, n)
        cost = cost.masked_fill(~ok, float('inf') if player == 'p' else -float('inf'))
        val, ix = cost.min(1) if player == 'p' else cost.max(1)
        improved = (val < best) if player == 'p' else (val > best)
        mean[improved] = seq[torch.arange(b, device=states.device), ix][improved]
        best = torch.where(improved, val, best)
        found |= ok.any(1)
    if not found.all():
        raise RuntimeError('all MPC candidates left domain for at least one state')
    return best, mean, {'candidate_exit_fraction': exits/(b*n*spec['iterations'])}


def sample_states(n, device, gen):
    """50% full domain, 50% encounters with startup and turning transients."""
    lo, hi = torch.tensor(STATE_LO, device=device), torch.tensor(STATE_HI, device=device)
    z = lo + (hi-lo)*torch.rand(n, 9, device=device, generator=gen)
    m = n//2
    a = 2*math.pi*torch.rand(m, device=device, generator=gen)
    r = .8 + 5.2*torch.rand(m, device=device, generator=gen)
    z[:m, 0], z[:m, 1] = r*a.cos(), r*a.sin()
    z[:m, 3:7] *= .6
    z[:m, 7:] *= .4
    z[:m//4, 3:] = 0.
    return z


def target_states(n, device, gen):
    # Interior operating states, rather than near-domain edges whose rollouts exit.
    z = sample_states(n, device, gen)
    z[:, :2] *= .5
    z[:, [3, 5]] = .9*torch.rand(n, 2, device=device, generator=gen)
    z[:, [4, 6]] *= .25
    z[:, 7:] *= .2
    z[:n//4, 3:] = 0.
    return z


def evaluation_states(device):
    rows, names = [], []
    for speed in (0., .8):
        for heading in (180., 179., 181., 145., -145.):
            rows.append([1.4 if speed else 1.15, 0., math.radians(heading), speed, 0., speed, 0., 0., 0.])
            names.append(f'near_capture_u{speed}_h{heading}')
    for heading in (180., 179., 181., -145.):
        rows.append([4., 0., math.radians(heading), .8, 0., .8, 0., 0., 0.])
        names.append(f'historical_4m_h{heading}')
    for sign in (-1., 1.):
        rows.append([2., sign*.4, sign*2.4, .6, sign*.08, .7, -sign*.07, sign*.2, -sign*.15])
        names.append(f'turning_{sign}')
    z = torch.tensor(rows, device=device)
    z[:, 2] = torch.atan2(z[:, 2].sin(), z[:, 2].cos())
    return z, names


def check_targets(states, times, targets, horizon):
    if len(states) == 0 or states.shape != (len(states), 9):
        raise ValueError('empty or malformed states')
    if times.shape != (len(states),) or targets.shape != (len(states), 2):
        raise ValueError('inconsistent target dimensions')
    if not contained(states).all() or not torch.isfinite(times).all() or not torch.isfinite(targets).all():
        raise ValueError('nonfinite or out-of-domain targets')
    if not ((times > 0) & (times <= horizon+1e-7)).all():
        raise ValueError('target time exceeds current stage')
    if not (targets <= terminal(states)[:, None]+1e-5).all() or not (targets >= -1.-1e-5).all():
        raise ValueError('target violates payoff bounds')


def gate(metrics, limits):
    # Missing, negative, and NaN metrics cannot pass acceptance.
    failures = []
    for key, limit in limits.items():
        value = metrics.get(key)
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0 or value > limit:
            failures.append(key)
    return failures

# Diagnostic mixture, broad sampler retained for75% of each batch.
_broad_sample_states=sample_states
_broad_target_states=target_states
def headon_mix(z,gen):
    n=len(z)//4
    if not n:return z
    r=torch.rand((n,9),device=z.device,generator=gen)
    z[:n,0]=3+4*r[:,0]
    z[:n,1]=.5*(2*r[:,1]-1)
    angle=torch.pi+(2*r[:,2]-1)*.15
    z[:n,2]=torch.atan2(angle.sin(),angle.cos())
    z[:n,3]=.2*r[:,3];z[:n,5]=.2*r[:,5]
    for j in [4,6,7,8]:z[:n,j]=.1*(2*r[:,j]-1)
    return z
def sample_states(n,device,gen):return headon_mix(_broad_sample_states(n,device,gen),gen)
def target_states(n,device,gen):return headon_mix(_broad_target_states(n,device,gen),gen)
