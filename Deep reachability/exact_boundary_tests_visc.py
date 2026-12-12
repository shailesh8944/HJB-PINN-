"""Bounded exact-terminal HJI comparisons with prespecified acceptance checks."""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from config import R_COLLIDE, IUE, IVE, IUI, IVI, IRE, IRI
from controlled_tests import ExactBoundaryValue, evaluate, horizon_at, sample, value
from value_network import value_and_grads
from vessel_dynamics import game_hamiltonian, game_vi_residual, terminal, drift0

VELOCITY_INDICES = [IUE, IVE, IUI, IVI, IRE, IRI]


def value_grads_laplacian(net, z, t, viscosity_dims=2, hutchinson=1, generator=None):
    """value_and_grads plus an artificial-viscosity Laplacian.

    viscosity_dims=2 -> exact spatial Laplacian d2V/dx2 + d2V/dy2.
    viscosity_dims=9 -> Hutchinson estimate of the FULL-STATE Laplacian over the
    9 state dims (spatial AND the 6 velocity/rate nuisance dims), where the
    under-determined roughness actually lives. Passing dVdt - eps*Lap into the
    VI residual makes the HJI branch V_t + H = eps*Lap(V): the vanishing-
    viscosity equation that selects the unique solution and diffuses islands."""
    inp = torch.cat([z, t.reshape(-1, 1)], 1).requires_grad_(True)
    V = net(inp).squeeze(1)
    g = torch.autograd.grad(V.sum(), inp, create_graph=True)[0]
    if viscosity_dims <= 2:
        vxx = torch.autograd.grad(g[:, 0].sum(), inp, create_graph=True)[0][:, 0]
        vyy = torch.autograd.grad(g[:, 1].sum(), inp, create_graph=True)[0][:, 1]
        lap = vxx + vyy
    else:
        lap = torch.zeros(inp.shape[0], device=inp.device)
        for _ in range(hutchinson):
            r = torch.zeros_like(inp)
            r[:, :9] = (torch.randint(0, 2, (inp.shape[0], 9), device=inp.device,
                                       generator=generator).float() * 2 - 1)
            gr = (g * r).sum()
            hvp = torch.autograd.grad(gr, inp, create_graph=True)[0]
            lap = lap + (hvp * r).sum(1)
        lap = lap / hutchinson
    return V, g[:, 9], g[:, :9], lap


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
MAX_SHORT_HORIZON = 10.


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
                    orientation_fraction=0.):
    z = sample(n, device, generator)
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
    ap.add_argument("--slope-anchor-weight", type=float, default=0.,
                    help="eikonal boundary-slope anchor: penalize (|grad_xy V|-target)^2 "
                         "in a band around V=0 at the operational horizon, sharpening the set boundary")
    ap.add_argument("--slope-anchor-band", type=float, default=.3,
                    help="value band (m) around V=0 over which the slope anchor is applied")
    ap.add_argument("--slope-anchor-target", type=float, default=1.,
                    help="target spatial-gradient magnitude at the boundary (1.0 = signed-distance-like)")
    ap.add_argument("--viscosity", type=float, default=0.,
                    help="artificial-viscosity coefficient eps: HJI branch becomes "
                         "V_t + H - eps*Lap(V); selects the unique viscosity solution "
                         "and diffuses away spurious islands")
    ap.add_argument("--viscosity-dims", type=int, choices=[2, 9], default=2,
                    help="2 = spatial Laplacian; 9 = full-state Hutchinson Laplacian "
                         "(includes the velocity/nuisance dims where the roughness lives)")
    ap.add_argument("--nuisance-weight", type=float, default=0.,
                    help="drift-scaled penalty on velocity-state gradients "
                         "mean((gradV[:,vel]*drift0(z)[:,vel])^2), near-field weighted")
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
        torch.manual_seed(seed)
        model = ExactBoundaryValue().to(args.device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        if initial_manifest:
            initial_run = next(run for run in initial_manifest["runs"] if run["seed"] == seed)
            saved = torch.load(initial_run["stages"][-1]["checkpoint"], map_location=args.device, weights_only=False)
            model.load_state_dict(saved["net"])
            opt.load_state_dict(saved["opt"])
            if not args.carry_lr:
                for group in opt.param_groups:
                    group["lr"] = args.lr
        base_lr = opt.param_groups[0]["lr"]
        gen = torch.Generator(device=args.device).manual_seed(seed + 1700)
        cfg = dict(formulation="exact_boundary", name="exact_boundary", seed=seed, hidden=512,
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
        history = []
        initial_horizon = args.horizon if args.hold_only else args.start_horizon
        stages = [checkpoint(model, opt, directory, 0, initial_horizon,
                             cfg, history, args.device)]
        milestones = {min(50, args.steps), args.steps//4, args.steps//2, args.steps}
        for step in range(1, args.steps + 1):
            if step == args.steps // 2 + 1:
                for group in opt.param_groups:
                    group["lr"] = base_lr * args.hold_lr_scale
            opt.zero_grad(set_to_none=True)
            horizon = (args.horizon if args.hold_only else
                       staged_horizon_at(step-1, args.steps, args.start_horizon, args.horizon, .5))
            z = training_states(args.batch, args.device, gen, args.sampling, args.boundary_fraction,
                                args.replay_fraction, args.headon_fraction, args.orientation_fraction)
            t = -horizon * torch.rand(args.batch, device=args.device, generator=gen)
            if args.terminal_tau_fraction:
                window = min(args.terminal_tau_window, horizon)
                near_terminal = (torch.rand(args.batch, device=args.device, generator=gen)
                                 < args.terminal_tau_fraction)
                t = torch.where(near_terminal,
                                -window * torch.rand(args.batch, device=args.device, generator=gen),
                                t)
            if args.viscosity:
                v, dt, grad, lap = value_grads_laplacian(model, z, t, args.viscosity_dims,
                                                         generator=gen)
                dt_eff = dt - args.viscosity * lap            # V_t - eps*Lap  ->  branch = V_t + H - eps*Lap
            else:
                v, dt, grad = value_and_grads(model, z, t)
                dt_eff = dt
            if args.residual == "time_balanced":
                correction = model.net(torch.cat([z, t[:, None]], 1)).squeeze(1)
                residual = time_balanced_vi_residual(z, v, dt_eff, grad, correction, -t)
            else:
                residual = game_vi_residual(z, v, dt_eff, grad)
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
            slope_anchor = torch.zeros((), device=args.device)
            if args.slope_anchor_weight:
                # Anchor the boundary slope on states that STRADDLE V=0 by
                # construction (capture-label danger just inside, safe just
                # outside), so the band is densely populated at the boundary;
                # fall back to the generic batch when labels are absent.
                if cap_danger_z is not None and cap_safe_z is not None and cap_danger_z.shape[0] and cap_safe_z.shape[0]:
                    half = args.capture_batch // 2
                    di = torch.randint(cap_danger_z.shape[0], (min(half, cap_danger_z.shape[0]),), device=args.device, generator=gen)
                    si = torch.randint(cap_safe_z.shape[0], (min(half, cap_safe_z.shape[0]),), device=args.device, generator=gen)
                    z_anchor = torch.cat([cap_danger_z[di], cap_safe_z[si]], 0)
                else:
                    z_anchor = z
                t_full = torch.full((z_anchor.shape[0],), -horizon, device=args.device)
                v_h, _, grad_h = value_and_grads(model, z_anchor, t_full)
                grad_xy_mag = torch.linalg.vector_norm(grad_h[:, :2], dim=1)
                band = torch.exp(-(v_h / args.slope_anchor_band) ** 2)
                slope_anchor = (band * (grad_xy_mag - args.slope_anchor_target) ** 2).mean()
            nuisance = torch.zeros((), device=args.device)
            if args.nuisance_weight:
                # suppress the velocity-gradient channel's contribution to H
                # (gradV[:,vel] * drift0[:,vel]) that the under-determined
                # null space exploits; near-field weighted.
                drift = drift0(z).detach()
                vel_h = grad[:, VELOCITY_INDICES] * drift[:, VELOCITY_INDICES]
                nf = torch.exp(-(torch.linalg.vector_norm(z[:, :2], dim=1) / 6.0) ** 2)
                nuisance = (nf[:, None] * vel_h ** 2).mean()
            loss = (vi_loss + args.structure_penalty * (obstacle_tail + monotonic_tail + floor_tail)
                    + args.capture_weight * capture_false_safe
                    + args.capture_safe_weight * capture_false_danger
                    + args.slope_anchor_weight * slope_anchor
                    + args.nuisance_weight * nuisance)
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
                                    slope_anchor=float(slope_anchor.detach()),
                                    grad_norm=float(norm), horizon=horizon,
                                    lr=opt.param_groups[0]["lr"]))
            if step in milestones:
                stages.append(checkpoint(model, opt, directory, step, horizon, cfg, history, args.device))
        manifest["runs"].append(dict(name="exact_boundary", seed=seed, config=cfg, stages=stages))
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    manifest.update(status="complete", elapsed_seconds=time.monotonic()-started,
                    eligible_for_next_horizon=all(r["stages"][-1]["passed"] for r in manifest["runs"]))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"COMPLETE: {manifest['elapsed_seconds']:.1f}s; next-horizon eligible: {manifest['eligible_for_next_horizon']}", flush=True)


if __name__ == "__main__":
    main()
