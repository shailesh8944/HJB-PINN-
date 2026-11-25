"""Experimental PDE auxiliary on a frozen model's continuation estimate.

All states and times are still uniformly drawn. This changes the objective,
not the draw distribution. A reference value below ell-margin is an estimate,
not certified knowledge of the true continuation region. Validation is never
changed, and states at reference contact receive no equality penalty.
"""
import torch

import train_overnight as physics
from train_deepreach_uniform_9d import auxiliary_error, uniform_regime_vi_loss, value_and_grads
from train_deepreach_uniform_gated_9d import upper_tail_mean
from validate_deepreach_uniform_9d import terminal_slope


def continuation_pde_loss(pde, reference_gap, margin=.05):
    if margin <= 0:
        raise ValueError('continuation margin must be positive')
    mask = reference_gap.detach() < -margin
    # Average over ALL uniform points, rather than resampling or renormalizing
    # a changing selected subset. No trainable path through the reference mask.
    return (mask * pde.abs()).mean(), mask


def reference_gap(model, z, tau):
    with torch.no_grad():
        values = [model(torch.cat((a, b[:, None]), 1)).squeeze(1)-physics.terminal(a)
                  for a, b in zip(z.split(4096), tau.split(4096))]
    return torch.cat(values)


def training_terms(model, z, tau, tau_more, source_points):
    v, vt, grad = value_and_grads(model, z, tau)
    pde = vt-physics.game_hamiltonian(z, grad)
    gap = v-physics.terminal(z)
    residual = torch.maximum(pde, gap)
    vi = uniform_regime_vi_loss(residual, z, .5, .25)
    # Keep the original trainer's graph construction for exact control replay.
    obstacle = upper_tail_mean(auxiliary_error((v-physics.terminal(z)).clamp_min(0), .01), .05)
    more = model(torch.cat((z, tau_more[:, None]), 1)).squeeze(1)
    monotonic = upper_tail_mean(auxiliary_error((more-v).clamp_min(0), .01), .05)
    slope = upper_tail_mean(auxiliary_error(vt[-source_points:]
                            -terminal_slope(z[-source_points:]), .05), .05)
    base = vi+.1*(obstacle+monotonic)+.5*slope
    return base, pde, gap, residual, {'vi': vi, 'obstacle': obstacle,
                                     'monotonic': monotonic, 'slope': slope}


def branch_summary(pde, gap, mask=None):
    a, b = pde.detach(), gap.detach()
    m = (b < -.05) if mask is None else mask.detach()
    masked = m & (a < b)
    def mean(x):
        return float(x.mean()) if x.numel() else None
    return {'uniform_vi_l1': mean(torch.maximum(a, b).abs()),
            'pde_l1': mean(a.abs()), 'continuation_fraction': mean(m.float()),
            'continuation_pde_l1': mean(a[m].abs()),
            'hidden_pde_fraction': mean(masked.float()),
            'hidden_pde_l1': mean(a[masked].abs()),
            'hidden_vi_l1': mean(torch.maximum(a, b)[masked].abs()),
            'reference_mask_current_contact_fraction': mean((b[m] >= 0).float())}
