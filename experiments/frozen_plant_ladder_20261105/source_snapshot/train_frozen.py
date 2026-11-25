"""Bounded exact-terminal HJI comparisons with prespecified acceptance checks."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from config import (R_COLLIDE, IX, IY, IPSI, IUE, IVE, IUI, IVI, IRE, IRI, STATE_LO, STATE_HI)
from equivariant_value import EquivariantValue
from controlled_tests import ExactBoundaryValue, evaluate, horizon_at, sample, value
from value_network import value_and_grads
from vessel_dynamics import (game_hamiltonian, game_vi_residual, terminal, optimal_controls,
                             drift0, _cdirs, _R, FMAX)


# These are engineering screening tolerances, not a safety certificate.
LIMITS = {
    "terminal_max_error": 1e-5,
    "terminal_nuisance_gradient_max": 1e-5,
    "terminal_disk_false_safe_fraction": 0.,
    "initial_slope_uniform_mae": .1,
    "initial_slope_encounter_max_error": .2,
    "small_time_fd_encounter_max_error": .2,
    "vi_uniform_l1": .05,
    "vi_headon_l1": .05,
    "vi_oblique_l1": .05,
    "obstacle_violation_p99": .01,
    "monotonic_violation_p99": .01,
    "value_floor_violation_p99": .01,
    "horizon_disk_false_safe_fraction": 0.,
}
MAX_SHORT_HORIZON = 15.


def staged_horizon_at(step, steps, start_horizon, target_horizon, fraction=.5):
    """Expand from a validated horizon, then hold at the new target."""
    if start_horizon <= 0:
        return horizon_at(step, steps, target_horizon, fraction)
    return min(target_horizon, start_horizon + (target_horizon - start_horizon)
               * step / max(1, fraction * steps))


def time_balanced_vi_residual(z, V, dVdt, gradV, correction, tau, tau0=.1):
    """For V=ell-s*N, (ell-V)/s=N; no cancellation near s=0.

    Dividing by tau everywhere shrinks the obstacle branch relative to the
    unbounded HJI branch as tau grows, so the min() starves the PDE branch of
    gradient at large tau (94% of samples at tau in [3,3.5) in the observed
    3s->4s collapse). Only use the division within tau0 of the boundary,
    where cancellation is a real risk; use the raw gap beyond that.
    """
    raw_gap = terminal(z) - V
    obstacle = torch.where(tau <= tau0, correction, raw_gap)
    return torch.minimum(dVdt + game_hamiltonian(z, gradV), obstacle)


def upper_tail_mean(values, fraction=.05):
    """Differentiable mean over the largest violations in a batch."""
    if not 0 < fraction <= 1:
        raise ValueError("tail fraction must be in (0, 1]")
    count = max(1, math.ceil(values.numel() * fraction))
    return values.flatten().topk(count).values.mean()


def terminal_slope(z):
    """Right derivative with respect to remaining time at s=0, away from r=0."""
    zg = z.detach().requires_grad_(True)
    ell = terminal(zg)
    grad = torch.autograd.grad(ell.sum(), zg)[0]
    return game_hamiltonian(zg, grad).clamp_max(0).detach()


def near_boundary_states(n, device, generator):
    """Held-out style samples near the 1 m collision boundary.

    This is not slope supervision. These states only change where the HJI
    residual is sampled during training when explicitly selected.
    """
    z = sample(n, device, generator)
    radius = 1.01 + 0.59 * torch.rand(n, device=device, generator=generator)
    bearing = 0.35 * (2 * torch.rand(n, device=device, generator=generator) - 1)
    z[:, 0], z[:, 1] = radius * bearing.cos(), radius * bearing.sin()
    z[:, 2] = math.pi + 0.45 * (2 * torch.rand(n, device=device, generator=generator) - 1)
    z[:, 3] = 0.5 + 0.5 * torch.rand(n, device=device, generator=generator)
    z[:, 5] = 0.5 + 0.5 * torch.rand(n, device=device, generator=generator)
    z[:, [4, 6, 7, 8]] = 0.
    return z


def encounter_replay_states(n, device, generator):
    """Residual samples spanning collision-critical and requested 4-8 m encounters."""
    z = sample(n, device, generator)
    near = torch.rand(n, device=device, generator=generator) < .5
    radius = torch.empty(n, device=device)
    radius[near] = 1.01 + .59 * torch.rand(int(near.sum()), device=device, generator=generator)
    radius[~near] = 4. + 4. * torch.rand(int((~near).sum()), device=device, generator=generator)
    bearing = .12 * (2 * torch.rand(n, device=device, generator=generator) - 1)
    z[:, 0], z[:, 1] = radius * bearing.cos(), radius * bearing.sin()
    modes = torch.randint(0, 4, (n,), device=device, generator=generator)
    headings = torch.tensor([math.pi, -math.pi / 2, 0., 0.], device=device)
    evader_speed = torch.tensor([.8, .8, .5, .9], device=device)
    pursuer_speed = torch.tensor([.8, .8, .9, .5], device=device)
    z[:, 2] = headings[modes] + .08 * (2 * torch.rand(n, device=device, generator=generator) - 1)
    z[:, 3], z[:, 5] = evader_speed[modes], pursuer_speed[modes]
    z[:, [4, 6, 7, 8]] = 0.
    return z


def headon_states(n, device, generator):
    """Broad-domain head-on residual samples used only when explicitly requested."""
    z = sample(n, device, generator)
    z[:, 2] = math.pi
    z[:, 3] = z[:, 5] = .8
    z[:, [4, 6, 7, 8]] = 0.
    return z


def orientation_states(n, device, generator):
    """All-relative-heading coverage to train the capture set OFF the head-on
    axis. psi_rel is drawn uniformly over the full circle; half the samples sit
    at broad-domain positions and half hug the 1 m collision boundary at an
    arbitrary bearing, so both the bulk and the boundary are supervised at
    oblique angles. Head-on velocity profile (both surge 0.8) to match the
    capture-set slices we visualise and validate."""
    z = sample(n, device, generator)
    near = torch.rand(n, device=device, generator=generator) < .5
    n_near = int(near.sum())
    if n_near:
        radius = 1.01 + .59 * torch.rand(n_near, device=device, generator=generator)
        bearing = math.pi * (2 * torch.rand(n_near, device=device, generator=generator) - 1)
        znear = z[near]
        znear[:, 0], znear[:, 1] = radius * bearing.cos(), radius * bearing.sin()
        z[near] = znear
    z[:, 2] = math.pi * (2 * torch.rand(n, device=device, generator=generator) - 1)
    z[:, 3] = z[:, 5] = .8
    z[:, [4, 6, 7, 8]] = 0.
    return z


def training_states(n, device, generator, mode, boundary_fraction, replay_fraction=0., headon_fraction=0.,
                    orientation_fraction=0., operational_fraction=0.):
    z = sample(n, device, generator)
    if operational_fraction:
        k = int(round(n*operational_fraction))
        z[n-k:] = operational_states(k, device, generator)
    if mode == "uniform":
        return z
    boundary_n = int(round(n * boundary_fraction))
    replay_n = int(round(n * replay_fraction))
    headon_n = int(round(n * headon_fraction))
    orientation_n = int(round(n * orientation_fraction))
    if not 0 < boundary_n or boundary_n + replay_n + headon_n + orientation_n >= n:
        raise ValueError("targeted fractions must leave uniform training samples")
    z[:boundary_n] = near_boundary_states(boundary_n, device, generator)
    if mode == "encounter_replay_mixture":
        if replay_n < 1:
            raise ValueError("encounter_replay_mixture requires replay samples")
        z[boundary_n:boundary_n + replay_n] = encounter_replay_states(replay_n, device, generator)
        start = boundary_n + replay_n
        if headon_n:
            z[start:start + headon_n] = headon_states(headon_n, device, generator)
            start += headon_n
        if orientation_n:
            z[start:start + orientation_n] = orientation_states(orientation_n, device, generator)
    return z


def value_grads_leaf(model, z, t):
    """Value and gradients that stay differentiable with respect to `z`.

    `value_and_grads` builds its own leaf tensor, so second derivatives cannot
    reach `z`. The costate residual needs them, so the input is assembled from
    a `z` that already requires grad.
    """
    inp = torch.cat([z, t[:, None]], 1)
    V = model(inp).squeeze(1)
    g = torch.autograd.grad(V.sum(), inp, create_graph=True)[0]
    return V, g[:, 9], g[:, :9]


def pde_residual_coupled(z, dVdt, gradV):
    """PDE-branch residual with the drift NOT detached.

    `game_hamiltonian` detaches `drift0(z)`, which is correct for the ordinary
    residual (the drift is a constant with respect to the network) but fatal
    here: d/dz of the drift term is exactly the adjoint coupling
    (df/dz)^T lambda, and that is the mechanism by which the well-determined
    position costates constrain lambda_psi and then lambda_r. Detaching it
    would remove the only reason this term helps.
    """
    a = drift0(z)
    ci0, ci1, ce0, ce1 = _cdirs(gradV)
    return (dVdt + (gradV*a).sum(1)
            + (FMAX*ci0 - _R(ci0, ci1)) + (FMAX*ce0 + _R(ce0, ce1)))


def costate_residual(z, V, dVdt, gradV):
    """Differentiated HJI residual: dR/dz_k = 0 for every k.

    The HJI residual is ONE scalar equation per state, and perturbing the
    costate changes it by delta_lambda . f -- so it constrains only the
    projection of grad V onto the drift. The other eight directions are
    unconstrained pointwise, which is why lambda_r (SNR 0.39) is not determined
    while lambda_x, lambda_y (SNR ~4) are.

    Differentiating the PDE gives nine more equations per state, each with O(1)
    sensitivity to its own costate component regardless of that component's
    magnitude. It is the exact derivative of the PDE, so it introduces no bias
    and needs no teacher.

    Applied only where the PDE branch is active: where the obstacle branch
    `ell - V` binds, V = ell and the costate is already pinned by geometry.
    """
    pde = pde_residual_coupled(z, dVdt, gradV)
    active = (pde <= (terminal(z) - V)).detach().float()
    gz = torch.autograd.grad(pde.sum(), z, create_graph=True)[0]
    return (gz.abs().mean(1) * active).sum() / active.sum().clamp_min(1.0)


def operational_states(n, device, generator, r_lo=1.2, r_hi=8.0):
    """States inside the envelope the vessels actually occupy.

    Uniform sampling of the 9D box spends most of its budget where the policy
    never goes, and ~0.15% of it in a corner where the fitted polynomial is not
    dissipative (|r| ~ 1.1 against a 1.5 box edge). This concentrates samples in
    the annulus and velocity range seen in rollouts, which is also where the yaw
    switching surface lives.
    """
    z = sample(n, device, generator)
    ang = 2*math.pi*torch.rand(n, device=device, generator=generator)
    rad = r_lo + (r_hi-r_lo)*torch.rand(n, device=device, generator=generator)
    z[:, IX] = rad*torch.cos(ang)
    z[:, IY] = rad*torch.sin(ang)
    for i in (IUE, IUI):
        z[:, i] = .2 + 1.0*torch.rand(n, device=device, generator=generator)
    for i in (IVE, IVI):
        z[:, i] = -.3 + .6*torch.rand(n, device=device, generator=generator)
    for i in (IRE, IRI):
        z[:, i] = -.8 + 1.6*torch.rand(n, device=device, generator=generator)
    return z


def analytic_tailchase(n, device, generator, d_lo=1.5, d_hi=9.0):
    """Parallel tail chase: the one family with a closed-form game value.

    Two identical hulls, parallel (psi_rel = 0), evader directly ahead, equal
    surge, zero sway and yaw rate. Neither can close, straight-line is a mutual
    best response, so the saddle value is exactly the initial separation:

        V(z, t) = d - R_COLLIDE   for every t in the horizon

    and every odd costate vanishes, because the state is its own mirror image.
    Coriolis would not change this even if it were present: every Coriolis term
    is quadratic in velocity with at least one factor of v or r, and both are
    zero here. The set is also invariant under straight-line thrust.
    """
    d = d_lo + (d_hi-d_lo)*torch.rand(n, device=device, generator=generator)
    u = .2 + 1.0*torch.rand(n, device=device, generator=generator)
    z = torch.zeros(n, 9, device=device)
    z[:, IX] = d
    z[:, IUE] = u
    z[:, IUI] = u
    return z, d - R_COLLIDE


def encounter_states(device):
    states, labels = [], []
    for name, heading, ue, ui in [("head-on", math.pi, .8, .8), ("crossing", -math.pi/2, .8, .8),
                                   ("overtaking", 0., .5, .9), ("separating", 0., .9, .5)]:
        for distance in [1.1, 2., 4., 8.]:
            states.append([distance, 0., heading, ue, 0., ui, 0., 0., 0.])
            labels.append(f"{name}, X={distance:g}m")
    return torch.tensor(states, device=device), labels


def validate(model, horizon, device):
    metrics = evaluate(model, horizon, device)
    gen = torch.Generator(device=device).manual_seed(81091)
    z = sample(4096, device, gen)
    maxima, nuisance, slope_errors = [], [], []
    for batch in z.split(512):
        v, dt, g = value_and_grads(model, batch, torch.zeros(len(batch), device=device))
        maxima.append((v - terminal(batch)).abs().detach())
        nuisance.append(g[:, 2:].abs().detach().flatten())
        slope_errors.append((-dt.detach() - terminal_slope(batch)).abs())
    metrics["terminal_max_error"] = float(torch.cat(maxima).max())
    metrics["terminal_nuisance_gradient_max"] = float(torch.cat(nuisance).max())
    metrics["initial_slope_uniform_mae"] = float(torch.cat(slope_errors).mean())
    encounter, labels = encounter_states(device)
    _, dt, _ = value_and_grads(model, encounter, torch.zeros(len(encounter), device=device))
    expected = terminal_slope(encounter)
    predicted = -dt.detach()
    with torch.no_grad():
        fd = (value(model, encounter, .001) - value(model, encounter, 0.)) / .001
        metrics["initial_slope_encounter_max_error"] = float((predicted-expected).abs().max())
        metrics["small_time_fd_encounter_max_error"] = float((fd-expected).abs().max())
        v0, vhalf, vend = (value(model, z, h) for h in [0., horizon/2, horizon])
        metrics["obstacle_violation_p99"] = float((vend-terminal(z)).clamp_min(0).quantile(.99))
        violations = torch.cat([(vhalf-v0).clamp_min(0), (vend-vhalf).clamp_min(0)])
        metrics["monotonic_violation_p99"] = float(violations.quantile(.99))
        floor_violations = (-R_COLLIDE - torch.cat([vhalf, vend])).clamp_min(0)
        metrics["value_floor_violation_p99"] = float(floor_violations.quantile(.99))
    oblique = orientation_states(256, device, gen)
    otc = -horizon * torch.rand(256, device=device, generator=gen)
    ov, odt, og = value_and_grads(model, oblique, otc)
    metrics["vi_oblique_l1"] = float(game_vi_residual(oblique, ov, odt, og).abs().mean().detach())
    near = near_boundary_states(512, device, gen)
    _, ndt, _ = value_and_grads(model, near, torch.zeros(len(near), device=device))
    nexpected = terminal_slope(near)
    with torch.no_grad():
        metrics["near_boundary_slope_mae"] = float((-ndt.detach() - nexpected).abs().mean())
        metrics["near_boundary_slope_max_error"] = float((-ndt.detach() - nexpected).abs().max())
        nv0 = value(model, near, 0.)
        nvh = value(model, near, horizon)
        metrics["near_boundary_obstacle_violation_p99"] = float((nvh-terminal(near)).clamp_min(0).quantile(.99))
        metrics["near_boundary_monotonic_violation_p99"] = float((nvh-nv0).clamp_min(0).quantile(.99))
    metrics["terminal_disk_false_safe_fraction"] = 1. - metrics["disk_coverage_t0"]
    metrics["horizon_disk_false_safe_fraction"] = 1. - metrics["disk_coverage_horizon"]
    if not all(math.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("non-finite validation metric")
    checks = {key: {"value": metrics[key], "limit": limit, "pass": metrics[key] <= limit}
              for key, limit in LIMITS.items()}
    probes = [dict(label=label, expected=float(a), predicted=float(b), finite_difference=float(c))
              for label, a, b, c in zip(labels, expected, predicted, fd)]
    return metrics, checks, probes



# --- reference-value validation ------------------------------------------
# The instrument this project never had. For two days every judgement was made
# against structural properties - symmetry, HJI residual, terminal condition,
# monotonicity - and a value function that was essentially V = ell passed all of
# them. This scores the network against actual values, in metres, DURING
# training, so a collapse is visible when it happens rather than at the end.
# (The best checkpoint of the previous run was at step 20000; it trained to
# 60000 and destroyed it.)
_REF = {"states": None, "V": None, "best": None}
_AUTO_LAM = [1.0]      # gradient-norm-balanced weight on L_data
_LR_DROPPED = [False]


def load_reference(path, device):
    import json as _json
    d = _json.loads(Path(path).read_text())
    rows = d["rows"]
    Z = torch.zeros(len(rows), 9, device=device)
    for i, r in enumerate(rows):
        br = math.radians(r["b"])
        Z[i, IX] = r["d"]*math.cos(br); Z[i, IY] = r["d"]*math.sin(br)
        Z[i, IPSI] = math.radians(r["h"])
        Z[i, IUE] = r["u0"]; Z[i, IUI] = r["u0"]
    _REF["states"] = Z
    _REF["rows"] = rows
    _REF["horizon"] = d["horizon_s"]
    # A multi-horizon table carries V at every integer horizon. Without one,
    # scoring a network that is mid-curriculum at horizon 3 against a 15 s
    # table is a category error: the error is large BY CONSTRUCTION, the whole
    # climb is unmeasurable, and fail-fast fires on a healthy run.
    if "V_ref_by_T" in rows[0]:
        _REF["T"] = torch.tensor(d["horizons"], device=device)
        _REF["VT"] = torch.tensor([r["V_ref_by_T"] for r in rows], device=device)
        _REF["V"] = _REF["VT"][:, -1]
    else:
        _REF["T"] = None
        _REF["V"] = torch.tensor([r["V_ref"] for r in rows], device=device)
    return d


def reference_metrics(model, horizon, device):
    """Mean |V_net - V_ref| in metres, and the heading span at d = 5."""
    if _REF["states"] is None:
        return None
    Z = _REF["states"]
    # Score at the horizon the network is ACTUALLY at, against the reference
    # column for that same horizon, so every rung of the ladder is comparable.
    Vref, eval_h, comparable = _REF["V"], float(horizon), None
    if _REF.get("T") is not None:
        j = int((_REF["T"] - float(horizon)).abs().argmin())
        eval_h = float(_REF["T"][j])
        Vref = _REF["VT"][:, j]
        comparable = abs(eval_h - float(horizon)) <= 0.5 + 1e-9
    t = torch.full((len(Z), 1), -eval_h, device=device)
    with torch.no_grad():
        V = model(torch.cat([Z, t], 1)).squeeze(1)
    err = (V - Vref).abs()
    rows = _REF["rows"]
    sel = [i for i, r in enumerate(rows) if r["d"] == 5. and r["b"] == 0 and r["u0"] == 0.8]
    sv = V[sel]
    return dict(mean_abs_err_m=float(err.mean()), p95_err_m=float(err.quantile(.95)),
                max_err_m=float(err.max()), span_d5_m=float(sv.max()-sv.min()),
                span_d5_ref_m=float(Vref[sel].max()-Vref[sel].min()),
                eval_horizon_s=eval_h, net_horizon_s=float(horizon),
                full_horizon=bool(horizon >= .99*_REF["horizon"]),
                comparable=bool(comparable if comparable is not None
                                else horizon >= .99*_REF["horizon"]))



# --- supervised value labels (the published remedy) -----------------------
# The literature documents our exact failure: vanilla DeepReach "converges to
# l(x)" and "did not evolve through the time curriculum", because "pure
# self-supervision remains challenging and unstable" - the nested min-max gives
# a weak residual gradient over most of the state space. Every published fix
# supplies external value labels (DeepReach 10-60k pretrain; ExactBC 50-100k;
# MPC-guided 20k supervised pretrain then L_PDE + lam*L_data). Our own step34
# lineage did the same with rollout capture labels and reached span 3.09; the
# retrain removed them and collapsed to 0.78.
_LAB = {}


def load_labels(path, device):
    d = np.load(path, allow_pickle=False)
    Z = torch.tensor(d["states"], dtype=torch.float32, device=device)
    T = torch.tensor(d["horizons"], dtype=torch.float32, device=device)
    V = torch.tensor(d["values"], dtype=torch.float32, device=device)
    _LAB.update(Z=Z, T=T, V=V, n=len(Z), nt=len(T))
    return len(Z)*len(T)


def label_batch(n, horizon, gen, device):
    """Sample (z, t, V_ref) with t restricted to the current curriculum horizon."""
    i = torch.randint(_LAB["n"], (n,), device=device, generator=gen)
    valid = int((_LAB["T"] <= horizon + 1e-6).sum().clamp(min=1))
    j = torch.randint(valid, (n,), device=device, generator=gen)
    z = _LAB["Z"][i]
    t = -_LAB["T"][j]
    return z, t, _LAB["V"][i, j]


def data_loss(model, n, horizon, gen, device):
    z, t, target = label_batch(n, horizon, gen, device)
    v = model(torch.cat([z, t[:, None]], 1)).squeeze(1)
    return (v - target).abs().mean()



def _grad_norm(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.sqrt(sum((x*x).sum() for x in g if x is not None)).item()


def update_lambda(pde_loss, data_loss_val, params, lam_max):
    """lam <- 0.9*lam + 0.1*||grad L_PDE|| / ||grad L_data||  (MPC-guided paper)."""
    gp, gd = _grad_norm(pde_loss, params), _grad_norm(data_loss_val, params)
    if gd > 1e-12 and np.isfinite(gp) and np.isfinite(gd):
        _AUTO_LAM[0] = float(np.clip(0.9*_AUTO_LAM[0] + 0.1*gp/gd, 1e-6, lam_max))
    return _AUTO_LAM[0]




# --- policy scoring: the value gates are blind to the commanded action -----
# Measured on three checkpoints of this experiment: mean abs error 0.310 /
# 0.317 / 0.318, identical to within 0.01 m, while commanded turn direction
# ranged 84.3% / 71.7% / 58.7%. Tracking "best" on value alone selected a model
# whose policy had collapsed. The oracle is precomputed (the rollouts do not
# depend on the network), so this costs one forward+grad pass per checkpoint.
_YAW = {"states": None}


def load_yaw_oracle(path, device):
    d = np.load(path, allow_pickle=False)
    _YAW["states"] = torch.tensor(d["states"], dtype=torch.float32, device=device)
    _YAW["sign"] = torch.tensor(d["best_sign"].astype(np.float32), device=device)
    _YAW["margin"] = torch.tensor(d["margin"], dtype=torch.float32, device=device)
    _YAW["n"] = len(d["states"])
    return _YAW["n"]


def policy_metrics(model, horizon, device):
    """Fraction of oracle states where the commanded yaw sign is correct.

    Also margin-weighted, which is the honest number: it weights each state by
    how much the two yaw choices actually differ, and on every checkpoint
    measured so far it is LOWER than the raw count, i.e. the errors sit on the
    states that matter most.
    """
    if _YAW["states"] is None:
        return None
    Z = _YAW["states"]
    t = torch.full((len(Z),), -float(horizon), device=device)
    v, _, g = value_and_grads(model, Z, t)
    tau_p, _ = optimal_controls(g.detach())
    cmd = torch.sign(tau_p[:, 1])
    cmd = torch.where(cmd == 0, torch.ones_like(cmd), cmd)
    ok = (cmd == _YAW["sign"]).float()
    w = _YAW["margin"]
    return dict(turn_pct=float(100*ok.mean()),
                turn_pct_margin_weighted=float(100*(w*ok).sum()/w.sum()),
                n=int(_YAW["n"]),
                mean_abs_tau_r=float(tau_p[:, 1].abs().mean()))



# --- region-weighted PDE term (R1b) ---------------------------------------
# Measured, n=446: the HJI curriculum raises bearing-0 (near-symmetric)
# accuracy from 80.0% to 96.7% while dropping close range from 79.4% to 73.5%
# and far range from 89.7% to 74.4%. The residual is INFORMATIVE where the
# restricted-strategy labels are degenerate - at the symmetry set, where a
# fixed-angle evader is least representative - and HARMFUL where the labels are
# good. A global weight cannot do both, so weight the residual by region.
#
# Distance to the symmetry set is the norm of the parity-ODD components, since
# a state on that set is its own mirror image under
# R = diag(1,-1,-1,1,-1,1,-1,-1,-1). Components are normalised by their own
# domain half-range first, because they carry different units (m, rad, m/s,
# rad/s) and an unnormalised norm would be dominated by position.
_ODD = (IY, IPSI, IVE, IVI, IRE, IRI)
_ODD_SCALE = [None]


def symmetry_weight(z, sigma, far):
    """far + (1-far)*exp(-s^2/(2 sigma^2)), s = normalised distance to the symmetry set.

    sigma is in units of the normalised half-range, so sigma=0.15 means "within
    15% of the symmetry set". far is the floor applied far from it.
    """
    # psi needs care: R maps psi -> -psi, so z = Rz requires psi in {0, pi}, i.e.
    # HEAD-ON (psi = pi) IS on the symmetry set. Treating |psi| as the distance
    # put the head-on states at maximum distance - exactly backwards, since
    # head-on is the region this weighting exists to target. |sin psi| vanishes
    # at both 0 and pi and peaks at +-pi/2, which is the correct surrogate.
    if _ODD_SCALE[0] is None:
        lo = torch.tensor(STATE_LO, dtype=z.dtype, device=z.device)
        hi = torch.tensor(STATE_HI, dtype=z.dtype, device=z.device)
        half = ((hi - lo)/2).clamp_min(1e-6)
        idx = [i for i in _ODD if i != IPSI]
        _ODD_SCALE[0] = (half[idx], idx)
    scale, idx = _ODD_SCALE[0]
    d = torch.cat([(z[:, idx]/scale), z[:, IPSI].sin().abs()[:, None]], 1)
    s = d.pow(2).mean(1).sqrt()
    return far + (1. - far)*torch.exp(-s.pow(2)/(2*sigma*sigma))


def ladder_horizon(step, steps, target, frac, rung_s):
    """Advance the horizon in discrete rungs, then consolidate.

    The step34 lineage reached heading span 3.09 by extending the horizon ONE
    SECOND at a time across 16 separate runs with transfer, with dedicated hold
    stages between extensions (step18/20/21/22/33/34 advance nothing). That is a
    backward-propagation schedule: it only ever asks the network to extend one
    second beyond what it already knows. A continuous 0 -> 15 s curriculum asks
    for the whole horizon at once, and measured span 0.362.
    """
    n = max(1, int(round(target/rung_s)))
    curric = max(1, int(frac*steps))
    if step >= curric:
        return target
    return min(target, rung_s*(int(step/curric*n) + 1))


def checkpoint(model, opt, directory, step, horizon, cfg, history, device):
    metrics, checks, probes = validate(model, horizon, device)
    stage = f"joint_{step:05d}"
    path = directory / (stage + ".pt")
    torch.save(dict(net=model.state_dict(), opt=opt.state_dict(), experiment=cfg, stage=stage,
                    horizon=horizon, history=history, metrics=metrics, checks=checks, probes=probes), path)
    result = dict(stage=stage, checkpoint=str(path.resolve()), horizon=horizon,
                  metrics=metrics, checks=checks, probes=probes, passed=all(x["pass"] for x in checks.values()))
    print(json.dumps({"seed": cfg["seed"], "step": step, "horizon": horizon,
                      "passed": result["passed"], "failed": [k for k, v in checks.items() if not v["pass"]],
                      "slope_x4": metrics["slope_x4"], "residual": metrics["vi_uniform_l1"]}), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--horizon", type=float, default=.1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--residual", choices=["original", "time_balanced"], default="original")
    ap.add_argument("--sampling", choices=["uniform", "near_boundary_mixture", "encounter_replay_mixture"], default="uniform")
    ap.add_argument("--boundary-fraction", type=float, default=.5)
    ap.add_argument("--replay-fraction", type=float, default=0.)
    ap.add_argument("--headon-fraction", type=float, default=0.)
    ap.add_argument("--orientation-fraction", type=float, default=0.,
                     help="Fraction of each batch drawn across ALL relative headings "
                          "(bulk + near-boundary) to broaden the capture set off the "
                          "head-on axis; encounter_replay_mixture only.")
    ap.add_argument("--structure-penalty", type=float, default=0.)
    ap.add_argument("--terminal-tau-fraction", type=float, default=0.,
                     help="Fraction of each batch whose remaining time is drawn from a "
                          "narrow window near the terminal instead of Uniform[0,horizon]. "
                          "Supervises the terminal SLOPE across all sampled geometries "
                          "(the crossing/beam capture-set boundary needs this).")
    ap.add_argument("--terminal-tau-window", type=float, default=.3,
                     help="Width of the near-terminal remaining-time window (seconds).")
    ap.add_argument("--capture-labels", type=Path,
                     help="Rollout capture labels (build_capture_labels.py output): a dict "
                          "with z0 (N,9) relative states and min_sep (N,) realised minimum "
                          "separation under the learned closed-loop game. Enables the "
                          "asymmetric boundary-sharpening penalty that drags {V=0} onto the "
                          "realised capture separatrix and kills the false-safe band.")
    ap.add_argument("--capture-weight", type=float, default=0.,
                     help="Weight on the FALSE-SAFE penalty relu(V(z,-horizon)+margin) over "
                          "danger states (min_sep<=R): predict-safe-but-caught is the "
                          "safety-critical error, so this side is weighted heavily.")
    ap.add_argument("--capture-safe-weight", type=float, default=0.,
                     help="Weight on the FALSE-DANGER penalty relu(-(V-margin)) over clearly "
                          "escaped states (min_sep>=R+buffer). Keeps the boundary from "
                          "collapsing everything negative; kept smaller than --capture-weight.")
    ap.add_argument("--capture-buffer", type=float, default=.3,
                     help="Separation buffer (m) above R defining CLEARLY-escaped safe states; "
                          "states in the (R, R+buffer) band are left unconstrained (deadband).")
    ap.add_argument("--capture-margin", type=float, default=.05,
                     help="Signed margin (m) so the {V=0} boundary is pushed firmly onto the "
                          "danger side of the separatrix rather than sitting exactly on it.")
    ap.add_argument("--capture-batch", type=int, default=1024,
                     help="Number of label states drawn per step for the capture penalty.")
    ap.add_argument("--operational-fraction", type=float, default=0.,
                    help="fraction of each batch drawn from the operational envelope "
                         "(annulus 1.2-8 m, u>=0.2, |v|<=0.3, |r|<=0.8) instead of the full box")
    ap.add_argument("--analytic-weight", type=float, default=0.,
                    help="weight on the closed-form parallel-tail-chase supervision "
                         "(V = d - R_COLLIDE, odd costates zero)")
    ap.add_argument("--analytic-batch", type=int, default=256)
    ap.add_argument("--costate-weight", type=float, default=0.,
                    help="weight on the differentiated HJI residual dR/dz_k = 0. This is the "
                         "term that makes the velocity costates identifiable; without it the "
                         "loss pins only the projection of grad V onto the drift.")
    ap.add_argument("--nonneg-correction", action="store_true",
                    help="force N >= 0 via softplus so V <= ell(z) identically and V is "
                         "non-increasing in T. Removes V == ell as a zero-loss fixed point.")
    ap.add_argument("--equivariant", action="store_true",
                    help="wrap the value in EquivariantValue so V(Rz,t) == V(z,t) exactly; "
                         "odd costates then vanish by construction")
    ap.add_argument("--labels", type=Path,
                    help="supervised value labels from build_labels.py")
    ap.add_argument("--pretrain-steps", type=int, default=0,
                    help="supervised-only phase before the PDE curriculum (papers use 20k-100k)")
    ap.add_argument("--data-weight", type=float, default=0.,
                    help="fixed weight on L_data; ignored when --auto-data-weight is set")
    ap.add_argument("--auto-data-weight", action="store_true",
                    help="balance L_data against L_PDE by gradient norms, as the MPC-guided paper "
                         "specifies: lam <- 0.9*lam + 0.1*||grad L_PDE||/||grad L_data||. Costs two "
                         "extra backward passes on the update interval. A FIXED weight of 1.0 let "
                         "the PDE term dominate and drove mean error 0.468 -> 1.642 m.")
    ap.add_argument("--horizon-ladder", action="store_true",
                    help="advance the horizon in discrete rungs instead of continuously")
    ap.add_argument("--rung-seconds", type=float, default=1.0)
    ap.add_argument("--ladder-frac", type=float, default=0.6,
                    help="fraction of training spent climbing; the rest consolidates at target")
    ap.add_argument("--lr-drop-horizon", type=float, default=0.,
                    help="multiply LR by --lr-drop-scale once the horizon reaches this "
                         "(step34 went 1e-4 -> 3e-6 at 7 s)")
    ap.add_argument("--lr-drop-scale", type=float, default=0.15)
    ap.add_argument("--lam-update-every", type=int, default=50)
    ap.add_argument("--lam-max", type=float, default=1e4)
    ap.add_argument("--label-batch", type=int, default=1024)
    ap.add_argument("--pde-symmetry-sigma", type=float, default=0.,
                    help="R1b: weight the VI residual by distance to the symmetry set. "
                         "0 disables (uniform weighting).")
    ap.add_argument("--pde-far-weight", type=float, default=0.1,
                    help="R1b: residual weight floor far from the symmetry set")
    ap.add_argument("--yaw-oracle", type=Path,
                    help="precomputed yaw-sign oracle (build_yaw_oracle.py). Scores the "
                         "POLICY during training and keeps best_by_policy.pt. The value "
                         "gates cannot do this: 0.310/0.317/0.318 m error corresponded to "
                         "84.3%/71.7%/58.7% commanded turn direction.")
    ap.add_argument("--reference", type=Path,
                    help="reference value table (build_reference.py). Scores the network in "
                         "METRES during training and keeps the best checkpoint.")
    ap.add_argument("--fail-fast-step", type=int, default=0,
                    help="if >0, abort when mean reference error exceeds --fail-fast-err at "
                         "or after this step (once the curriculum horizon is reached)")
    ap.add_argument("--fail-fast-err", type=float, default=2.0)
    ap.add_argument("--hold-lr-scale", type=float, default=1.)
    ap.add_argument("--initial-study", type=Path)
    ap.add_argument("--start-horizon", type=float, default=0.)
    ap.add_argument("--hold-only", action="store_true")
    ap.add_argument("--carry-lr", action="store_true",
                     help="Inherit the previous stage's ending lr instead of resetting to "
                          "--lr at the stage boundary (matches the DeepReach paper's single "
                          "continuous schedule; the default reset-to--lr behavior is the "
                          "pattern used by every prior extension stage in this project, "
                          "including the successful 1s->2s and 2s->3s transitions).")
    ap.add_argument("--fresh-optimizer", action="store_true",
                    help="Load only checkpoint weights and start a fresh Adam optimizer.")
    ap.add_argument("--checkpoint-every", type=int, default=250,
                    help="Validate and save at this fixed update interval.")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a new output directory")
    if not 0 < args.horizon <= MAX_SHORT_HORIZON or min(args.steps, args.batch) < 1 or args.lr <= 0:
        ap.error(f"this short-horizon runner is limited to a positive horizon <={MAX_SHORT_HORIZON} s and positive settings")
    if args.structure_penalty < 0 or not 0 < args.hold_lr_scale <= 1:
        ap.error("--structure-penalty must be nonnegative and --hold-lr-scale must be in (0,1]")
    if not 0 <= args.terminal_tau_fraction < 1 or args.terminal_tau_window <= 0:
        ap.error("--terminal-tau-fraction must be in [0,1) and --terminal-tau-window positive")
    if (args.capture_weight or args.capture_safe_weight) and not args.capture_labels:
        ap.error("--capture-weight/--capture-safe-weight require --capture-labels")
    if min(args.capture_weight, args.capture_safe_weight) < 0 or args.capture_buffer < 0 or args.capture_batch < 1:
        ap.error("capture weights/buffer must be nonnegative and --capture-batch positive")
    if args.sampling == "uniform" and (args.boundary_fraction != .5 or args.replay_fraction != 0. or args.headon_fraction != 0.
                                        or args.orientation_fraction != 0.):
        ap.error("targeted fractions are only meaningful with a mixture sampler")
    if args.sampling == "near_boundary_mixture" and (not 0 < args.boundary_fraction < 1 or args.replay_fraction != 0.
                                                       or args.headon_fraction != 0. or args.orientation_fraction != 0.):
        ap.error("near_boundary_mixture requires boundary fraction in (0,1) and zero replay fraction")
    if args.sampling == "encounter_replay_mixture" and not (0 < args.boundary_fraction < 1 and 0 < args.replay_fraction < 1
                                                              and 0 <= args.headon_fraction < 1
                                                              and 0 <= args.orientation_fraction < 1
                                                              and args.boundary_fraction + args.replay_fraction
                                                              + args.headon_fraction + args.orientation_fraction < 1):
        ap.error("targeted mixture fractions must be valid and sum to less than 1")
    if args.hold_only and not args.initial_study:
        ap.error("--hold-only requires --initial-study")
    if not 0 <= args.start_horizon < args.horizon:
        if not (args.hold_only and args.start_horizon == args.horizon):
            ap.error("--start-horizon must be nonnegative and below the target horizon")
    if args.start_horizon and not args.initial_study:
        ap.error("a positive --start-horizon requires --initial-study")
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest = dict(settings=settings, limits=LIMITS, runs=[], pretraining=[], status="running",
                    note="Exact terminal enforcement is a deliberate methodology change; no slope supervision.")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    started = time.monotonic()
    initial_manifest = json.loads((args.initial_study / "manifest.json").read_text()) if args.initial_study else None
    cap_danger_z = cap_safe_z = None
    if args.capture_labels:
        lab = torch.load(args.capture_labels, map_location=args.device, weights_only=False)
        cap_z0 = lab["z0"].to(args.device)
        cap_sep = lab["min_sep"].to(args.device)
        cap_danger_z = cap_z0[cap_sep <= R_COLLIDE]
        cap_safe_z = cap_z0[cap_sep >= R_COLLIDE + args.capture_buffer]
        print(json.dumps({"capture_labels": str(args.capture_labels),
                          "danger_states": int(cap_danger_z.shape[0]),
                          "safe_states": int(cap_safe_z.shape[0]),
                          "label_horizon": float(lab["horizon"])}), flush=True)
    for seed in args.seeds:
        # Per-seed state MUST be reset. These are module-level dicts, so without
        # this the second seed can only save a checkpoint that beats the FIRST
        # seed's best - measured consequence: run_r2cov/seed1 produced no
        # best_by_policy.pt at all, and the two-seed comparison silently did not
        # exist.
        _REF["best"] = None
        _YAW["best"] = None
        torch.manual_seed(seed)
        model = ExactBoundaryValue(nonneg=args.nonneg_correction)
        if args.equivariant:
            model = EquivariantValue(model)
        model = model.to(args.device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        if initial_manifest:
            initial_run = next(run for run in initial_manifest["runs"] if run["seed"] == seed)
            saved = torch.load(initial_run["stages"][-1]["checkpoint"], map_location=args.device, weights_only=False)
            model.load_state_dict(saved["net"])
            if not args.fresh_optimizer:
                opt.load_state_dict(saved["opt"])
            if args.fresh_optimizer or not args.carry_lr:
                for group in opt.param_groups:
                    group["lr"] = args.lr
        if args.labels:
            nlab = load_labels(args.labels, args.device)
            print(json.dumps({"labels_loaded": nlab, "file": str(args.labels)}), flush=True)
        if args.reference:
            load_reference(args.reference, args.device)
        if args.yaw_oracle:
            n_yaw = load_yaw_oracle(args.yaw_oracle, args.device)
            print(json.dumps({"yaw_oracle_states": n_yaw}), flush=True)
        base_lr = opt.param_groups[0]["lr"]
        gen = torch.Generator(device=args.device).manual_seed(seed + 1700)
        cfg = dict(nonneg_correction=bool(args.nonneg_correction),
                   formulation="exact_boundary", name="exact_boundary", seed=seed, hidden=512,
                   layers=3, scale=1., offset=0., lr=args.lr, base_lr=base_lr,
                   batch=args.batch, horizon=args.horizon,
                   start_horizon=args.start_horizon, curric_frac=.5,
                   sampling=args.sampling, boundary_fraction=args.boundary_fraction,
                   replay_fraction=args.replay_fraction,
                   headon_fraction=args.headon_fraction,
                   orientation_fraction=args.orientation_fraction,
                   terminal_tau_fraction=args.terminal_tau_fraction,
                   terminal_tau_window=args.terminal_tau_window,
                   capture_labels=str(args.capture_labels) if args.capture_labels else None,
                   capture_weight=args.capture_weight,
                   capture_safe_weight=args.capture_safe_weight,
                   capture_buffer=args.capture_buffer,
                   capture_margin=args.capture_margin,
                   structure_penalty=args.structure_penalty,
                   initialization="zero final layer; V=ell",
                   residual=args.residual,
                   loss="mean abs " + args.residual + " HJI-VI residual; terminal exact; no slope penalty")
        directory = args.out / f"seed{seed}_exact_boundary"
        directory.mkdir()
        # --- supervised pretraining -------------------------------------
        if args.labels and args.pretrain_steps:
            for pstep in range(1, args.pretrain_steps + 1):
                opt.zero_grad(set_to_none=True)
                dl = data_loss(model, args.label_batch, args.horizon, gen, args.device)
                dl.backward(); opt.step()
                if pstep % 2500 == 0 or pstep == args.pretrain_steps:
                    rm = reference_metrics(model, args.horizon, args.device)
                    print(json.dumps({"seed": seed, "pretrain_step": pstep,
                                      "data_loss": float(dl), "lam": _AUTO_LAM[0],
                                      "reference": rm}), flush=True)
                    if _REF["best"] is None or rm["mean_abs_err_m"] < _REF["best"][1]:
                        _REF["best"] = (-pstep, rm["mean_abs_err_m"])
                        torch.save(dict(net=model.state_dict(), opt=opt.state_dict(),
                                        experiment=cfg, stage=-pstep, horizon=args.horizon,
                                        phase="pretrain", reference=rm),
                                   directory/"best_by_reference.pt")
        history = []
        initial_horizon = args.horizon if args.hold_only else args.start_horizon
        stages = [checkpoint(model, opt, directory, 0, initial_horizon,
                             cfg, history, args.device)]
        milestones = set(range(args.checkpoint_every, args.steps + 1, args.checkpoint_every)) | {args.steps}
        stopped_regression = False
        for step in range(1, args.steps + 1):
            if step == args.steps // 2 + 1 and not args.lr_drop_horizon:
                for group in opt.param_groups:
                    group["lr"] = base_lr * args.hold_lr_scale
            opt.zero_grad(set_to_none=True)
            if args.hold_only:
                horizon = args.horizon
            elif args.horizon_ladder:
                horizon = ladder_horizon(step-1, args.steps, args.horizon,
                                         args.ladder_frac, args.rung_seconds)
            else:
                horizon = staged_horizon_at(step-1, args.steps, args.start_horizon,
                                            args.horizon, .5)
            if args.lr_drop_horizon and horizon >= args.lr_drop_horizon and not _LR_DROPPED[0]:
                _LR_DROPPED[0] = True
                for grp in opt.param_groups:
                    grp["lr"] = base_lr*args.lr_drop_scale
                print(json.dumps({"lr_drop_at_step": step, "horizon": horizon,
                                  "new_lr": base_lr*args.lr_drop_scale}), flush=True)
            z = training_states(args.batch, args.device, gen, args.sampling, args.boundary_fraction,
                                args.replay_fraction, args.headon_fraction, args.orientation_fraction,
                                args.operational_fraction)
            t = -horizon * torch.rand(args.batch, device=args.device, generator=gen)
            if args.terminal_tau_fraction:
                window = min(args.terminal_tau_window, horizon)
                near_terminal = (torch.rand(args.batch, device=args.device, generator=gen)
                                 < args.terminal_tau_fraction)
                t = torch.where(near_terminal,
                                -window * torch.rand(args.batch, device=args.device, generator=gen),
                                t)
            if args.costate_weight:
                z = z.detach().requires_grad_(True)
                v, dt, grad = value_grads_leaf(model, z, t)
            else:
                v, dt, grad = value_and_grads(model, z, t)
            if args.residual == "time_balanced":
                correction = model.net(torch.cat([z, t[:, None]], 1)).squeeze(1)
                residual = time_balanced_vi_residual(z, v, dt, grad, correction, -t)
            else:
                residual = game_vi_residual(z, v, dt, grad)
            if args.pde_symmetry_sigma:
                w = symmetry_weight(z, args.pde_symmetry_sigma, args.pde_far_weight)
                vi_loss = (w*residual.abs()).sum()/w.sum()
            else:
                vi_loss = residual.abs().mean()
            obstacle_tail = torch.zeros((), device=args.device)
            monotonic_tail = torch.zeros((), device=args.device)
            floor_tail = torch.zeros((), device=args.device)
            if args.structure_penalty:
                obstacle_tail = upper_tail_mean((v - terminal(z)).clamp_min(0))
                remaining = -t
                more_remaining = remaining + (horizon - remaining) * torch.rand(
                    args.batch, device=args.device, generator=gen)
                v_more = model(torch.cat((z, -more_remaining[:, None]), 1)).squeeze(1)
                monotonic_tail = upper_tail_mean((v_more - v).clamp_min(0))
                floor_tail = upper_tail_mean(torch.cat([(-R_COLLIDE - v).clamp_min(0),
                                                         (-R_COLLIDE - v_more).clamp_min(0)]))
            capture_false_safe = torch.zeros((), device=args.device)
            capture_false_danger = torch.zeros((), device=args.device)
            if args.capture_weight and cap_danger_z is not None and cap_danger_z.shape[0]:
                idx = torch.randint(cap_danger_z.shape[0], (min(args.capture_batch, cap_danger_z.shape[0]),),
                                    device=args.device, generator=gen)
                zc = cap_danger_z[idx]
                vc = model(torch.cat((zc, torch.full((zc.shape[0], 1), -horizon, device=args.device)), 1)).squeeze(1)
                capture_false_safe = (vc + args.capture_margin).clamp_min(0).mean()
            if args.capture_safe_weight and cap_safe_z is not None and cap_safe_z.shape[0]:
                idx = torch.randint(cap_safe_z.shape[0], (min(args.capture_batch, cap_safe_z.shape[0]),),
                                    device=args.device, generator=gen)
                zc = cap_safe_z[idx]
                vc = model(torch.cat((zc, torch.full((zc.shape[0], 1), -horizon, device=args.device)), 1)).squeeze(1)
                capture_false_danger = (args.capture_margin - vc).clamp_min(0).mean()
            costate_loss = torch.zeros((), device=args.device)
            if args.costate_weight:
                costate_loss = costate_residual(z, v, dt, grad)
            data_term = torch.zeros((), device=args.device)
            if args.labels and (args.data_weight or args.auto_data_weight):
                data_term = data_loss(model, args.label_batch, horizon, gen, args.device)
                if args.auto_data_weight and step % args.lam_update_every == 0:
                    update_lambda(vi_loss, data_term,
                                  [q for q in model.parameters() if q.requires_grad],
                                  args.lam_max)
            analytic_value = torch.zeros((), device=args.device)
            analytic_costate = torch.zeros((), device=args.device)
            if args.analytic_weight:
                za, target = analytic_tailchase(args.analytic_batch, args.device, gen)
                ta = -horizon * torch.rand(args.analytic_batch, device=args.device, generator=gen)
                va, _, ga = value_and_grads(model, za, ta)
                analytic_value = (va - target).abs().mean()
                # the state is its own mirror image, so every odd costate must vanish
                odd = torch.stack([ga[:, IY], ga[:, IPSI], ga[:, IVE], ga[:, IVI],
                                   ga[:, IRE], ga[:, IRI]], 1)
                analytic_costate = odd.abs().mean()
            loss = (vi_loss + args.structure_penalty * (obstacle_tail + monotonic_tail + floor_tail)
                    + args.analytic_weight * (analytic_value + analytic_costate)
                    + args.costate_weight * costate_loss
                    + (_AUTO_LAM[0] if args.auto_data_weight else args.data_weight) * data_term
                    + args.capture_weight * capture_false_safe
                    + args.capture_safe_weight * capture_false_danger)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            if step % 25 == 0 or step == 1:
                history.append(dict(step=step, loss=float(loss.detach()), vi=float(vi_loss.detach()),
                                    obstacle_tail=float(obstacle_tail.detach()),
                                    monotonic_tail=float(monotonic_tail.detach()),
                                    floor_tail=float(floor_tail.detach()),
                                    capture_false_safe=float(capture_false_safe.detach()),
                                    capture_false_danger=float(capture_false_danger.detach()),
                                    grad_norm=float(norm), horizon=horizon,
                                    lr=opt.param_groups[0]["lr"]))
            if step in milestones:
                stage_result = checkpoint(model, opt, directory, step, horizon, cfg, history, args.device)
                stages.append(stage_result)
                rm = reference_metrics(model, horizon, args.device)
                if rm is not None:
                    stage_result["reference"] = rm
                    print(json.dumps({"seed": seed, "step": step,
                                      # the weight ACTUALLY applied, not the auto one,
                                      # so the log cannot misreport the configuration
                                      "lam": (_AUTO_LAM[0] if args.auto_data_weight
                                              else args.data_weight),
                                      "horizon": horizon,
                                      "reference": rm}), flush=True)
                    pm = policy_metrics(model, horizon, args.device)
                    if pm is not None:
                        stage_result["policy"] = pm
                        print(json.dumps({"seed": seed, "step": step,
                                          "horizon": horizon, "policy": pm}), flush=True)
                        # Track the POLICY separately. A model can win on value
                        # while its commanded action collapses, which is exactly
                        # what happened in the first pair of runs.
                        if rm["full_horizon"]:
                            key = pm["turn_pct_margin_weighted"]
                            if _YAW.get("best") is None or key > _YAW["best"][1]:
                                _YAW["best"] = (step, key)
                                torch.save(dict(net=model.state_dict(), opt=opt.state_dict(),
                                                experiment=cfg, stage=step, horizon=horizon,
                                                reference=rm, policy=pm),
                                           directory/"best_by_policy.pt")
                                print(json.dumps({"new_best_by_policy": step,
                                                  "turn_pct": pm["turn_pct"],
                                                  "margin_weighted": key}), flush=True)
                    if rm["full_horizon"]:
                        if _REF["best"] is None or rm["mean_abs_err_m"] < _REF["best"][1]:
                            _REF["best"] = (step, rm["mean_abs_err_m"])
                            torch.save(dict(net=model.state_dict(), opt=opt.state_dict(),
                                            experiment=cfg, stage=step, horizon=horizon,
                                            reference=rm), directory/"best_by_reference.pt")
                            print(json.dumps({"new_best_by_reference": step,
                                              "mean_abs_err_m": rm["mean_abs_err_m"]}), flush=True)
                        if (args.fail_fast_step and step >= args.fail_fast_step
                                and rm["comparable"]
                                and rm["mean_abs_err_m"] > args.fail_fast_err):
                            print(json.dumps({"FAIL_FAST": step,
                                              "mean_abs_err_m": rm["mean_abs_err_m"],
                                              "threshold": args.fail_fast_err}), flush=True)
                            stopped_regression = True
                            break
                if not stage_result["passed"]:
                    print(json.dumps({"curriculum_gate_not_yet_accepted": step,
                                      "failed": [k for k,v in stage_result["checks"].items() if not v["pass"]]}), flush=True)
        manifest["runs"].append(dict(name="exact_boundary", seed=seed, config=cfg, stages=stages))
        if stopped_regression:
            manifest["status"] = "stopped_validation_regression"
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if stopped_regression:
            break
    final_status = manifest.get("status") if manifest.get("status") == "stopped_validation_regression" else "complete"
    manifest.update(status=final_status, elapsed_seconds=time.monotonic()-started,
                    eligible_for_next_horizon=all(r["stages"][-1]["passed"] for r in manifest["runs"]))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"COMPLETE: {manifest['elapsed_seconds']:.1f}s; next-horizon eligible: {manifest['eligible_for_next_horizon']}", flush=True)


if __name__ == "__main__":
    main()
