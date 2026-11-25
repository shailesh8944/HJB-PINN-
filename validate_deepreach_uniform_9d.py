"""Held-out gates for the exact-boundary, uniform 9D DeepReach baseline."""

import argparse
import json
import math
from pathlib import Path

import torch

import train_overnight as physics
from train_deepreach_uniform_9d import (
    PeriodicDeepReachValue,
    STATE_HI,
    STATE_LO,
    UniformDeepReachValue,
    uniform_states,
    value_and_grads,
)


UPPER_LIMITS = {
    "terminal_max_error": 1e-5,
    "terminal_nuisance_gradient_max": 1e-5,
    "terminal_disk_false_safe_fraction": 0.0,
    "initial_slope_uniform_mae": 0.1,
    "initial_slope_encounter_max_error": 0.2,
    "small_time_fd_encounter_max_error": 0.2,
    "vi_uniform_l1": 0.05,
    "vi_headon_l1": 0.05,
    "vi_oblique_l1": 0.05,
    "obstacle_violation_p99": 0.01,
    "monotonic_violation_p99": 0.01,
    "value_floor_violation_p99": 0.01,
    "horizon_disk_false_safe_fraction": 0.0,
}


def value(model, z, tau):
    if not torch.is_tensor(tau):
        tau = torch.full((len(z),), float(tau), device=z.device)
    return model(torch.cat((z, tau[:, None]), dim=1)).squeeze(1)


def terminal_slope(z):
    """Right derivative V_tau at tau=0 implied by the HJI-VI."""
    zg = z.detach().requires_grad_(True)
    ell = physics.terminal(zg)
    grad = torch.autograd.grad(ell.sum(), zg)[0]
    return physics.game_hamiltonian(zg, grad).clamp_max(0).detach()


def encounter_states(device):
    states = []
    for heading, ue, ui in [(math.pi, 0.8, 0.8), (-math.pi / 2, 0.8, 0.8),
                            (0.0, 0.5, 0.9), (0.0, 0.9, 0.5)]:
        for distance in (2.0, 4.0, 8.0):
            states.append([distance, 0.0, heading, ue, 0.0, ui, 0.0, 0.0, 0.0])
    return torch.tensor(states, device=device)


def residual_l1(model, z, tau, batch=512):
    values = []
    for zb, tb in zip(z.split(batch), tau.split(batch)):
        v, vt, grad = value_and_grads(model, zb, tb)
        residual = torch.maximum(vt - physics.game_hamiltonian(zb, grad),
                                 v - physics.terminal(zb))
        values.append(residual.detach().abs())
    return float(torch.cat(values).mean())


def evaluate(model, horizon, device, validation_seed=81091):
    generator = torch.Generator(device=device).manual_seed(validation_seed)
    z = uniform_states(4096, device, generator)

    head = uniform_states(2048, device, generator)
    head[:, 2] = math.pi
    head[:, 3] = head[:, 5] = 0.8
    head[:, [4, 6, 7, 8]] = 0.0

    oblique = uniform_states(2048, device, generator)
    oblique[:, 2] = math.pi * (2 * torch.rand(2048, device=device, generator=generator) - 1)
    oblique[:, 3] = oblique[:, 5] = 0.8
    oblique[:, [4, 6, 7, 8]] = 0.0

    terminal_errors, nuisance, slope_errors = [], [], []
    for batch in z.split(512):
        v, vt, grad = value_and_grads(model, batch, torch.zeros(len(batch), device=device))
        terminal_errors.append((v - physics.terminal(batch)).detach().abs())
        nuisance.append(grad[:, 2:].detach().abs().flatten())
        slope_errors.append((vt.detach() - terminal_slope(batch)).abs())

    encounter = encounter_states(device)
    _, encounter_vt, _ = value_and_grads(
        model, encounter, torch.zeros(len(encounter), device=device))
    expected = terminal_slope(encounter)

    disk = head[:1024].clone()
    angle = 2 * math.pi * torch.rand(len(disk), device=device, generator=generator)
    radius = 0.95 * torch.sqrt(torch.rand(len(disk), device=device, generator=generator))
    disk[:, 0], disk[:, 1] = radius * angle.cos(), radius * angle.sin()

    with torch.no_grad():
        v0 = value(model, z, 0.0)
        vhalf = value(model, z, horizon / 2.0)
        vend = value(model, z, horizon)
        finite_difference = (value(model, encounter, 0.001) - value(model, encounter, 0.0)) / 0.001
        disk0 = value(model, disk, 0.0)
        diskh = value(model, disk, horizon)

        periodic_plus = z.clone()
        periodic_minus = z.clone()
        periodic_plus[:, 2] = math.pi
        periodic_minus[:, 2] = -math.pi
        periodic_tau = torch.linspace(0.0, horizon, len(z), device=device)
        periodic_error = (value(model, periodic_plus, periodic_tau) -
                          value(model, periodic_minus, periodic_tau)).abs()

    uniform_tau = horizon * torch.rand(len(z), device=device, generator=generator)
    head_tau = horizon * torch.rand(len(head), device=device, generator=generator)
    oblique_tau = horizon * torch.rand(len(oblique), device=device, generator=generator)

    edge_state = torch.tensor(
        [[STATE_HI[0], 0.0, math.pi, 0.8, 0.0, 0.8, 0.0, 0.0, 0.0]],
        device=device)

    metrics = {
        "terminal_max_error": float(torch.cat(terminal_errors).max()),
        "terminal_nuisance_gradient_max": float(torch.cat(nuisance).max()),
        "terminal_disk_false_safe_fraction": float((disk0 > 0).float().mean()),
        "initial_slope_uniform_mae": float(torch.cat(slope_errors).mean()),
        "initial_slope_encounter_max_error": float((encounter_vt.detach() - expected).abs().max()),
        "small_time_fd_encounter_max_error": float((finite_difference - expected).abs().max()),
        "vi_uniform_l1": residual_l1(model, z, uniform_tau),
        "vi_headon_l1": residual_l1(model, head, head_tau),
        "vi_oblique_l1": residual_l1(model, oblique, oblique_tau),
        "obstacle_violation_p99": float((vend - physics.terminal(z)).clamp_min(0).quantile(0.99)),
        "monotonic_violation_p99": float(torch.cat(((vhalf - v0).clamp_min(0),
                                                     (vend - vhalf).clamp_min(0))).quantile(0.99)),
        "value_floor_violation_p99": float((-physics.R_COLLIDE - torch.cat((vhalf, vend))).clamp_min(0).quantile(0.99)),
        "horizon_disk_false_safe_fraction": float((diskh > 0).float().mean()),
        "headon_domain_edge_value": float(value(model, edge_state, horizon).detach()),
        "periodic_heading_max_error": float(periodic_error.max()),
    }
    checks = {name: {"value": metrics[name], "limit": limit,
                     "pass": metrics[name] <= limit}
              for name, limit in UPPER_LIMITS.items()}
    checks["headon_boundary_clear_of_domain_edge"] = {
        "value": metrics["headon_domain_edge_value"], "limit": 0.0,
        "comparison": ">", "pass": metrics["headon_domain_edge_value"] > 0.0,
    }
    if getattr(model, "heading_encoding", None) == "cos_sin":
        checks["periodic_heading_max_error"] = {
            "value": metrics["periodic_heading_max_error"], "limit": 1e-5,
            "pass": metrics["periodic_heading_max_error"] <= 1e-5,
        }
    return metrics, checks


def load_checkpoint(path, device):
    saved = torch.load(path, map_location=device, weights_only=False)
    cfg = saved["config"]
    arch = cfg["architecture"]
    ansatz = arch.get("value_ansatz")
    extra = {}
    if ansatz == "exact_initial_slope_v1":
        from deepreach_first_order_9d import FirstOrderDeepReachValue
        if arch.get("heading_encoding") != "cos_sin":
            raise ValueError("exact initial slope model requires periodic heading")
        model_class = FirstOrderDeepReachValue
        extra["blend_time"] = arch["blend_time_seconds"]
    elif ansatz is None:
        model_class = (PeriodicDeepReachValue if arch.get("heading_encoding") == "cos_sin"
                       else UniformDeepReachValue)
    else:
        raise ValueError(f"unknown value ansatz: {ansatz}")
    model = model_class(
        hidden=arch["hidden"], sine_layers=arch["sine_hidden_layers"],
        value_scale=arch["value_scale"], horizon=cfg["horizon_seconds"], **extra)
    model.load_state_dict(saved["net"])
    return model.to(device).eval(), saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--horizon", type=float)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--validation-seed", type=int, default=81091)
    args = parser.parse_args()
    model, saved = load_checkpoint(args.checkpoint, args.device)
    horizon = args.horizon if args.horizon is not None else saved.get("active_horizon")
    if horizon is None:
        horizon = saved["config"]["horizon_seconds"] * saved["step"] / saved["config"]["steps"]
    metrics, checks = evaluate(model, float(horizon), args.device, args.validation_seed)
    result = {
        "checkpoint": str(args.checkpoint.resolve()), "horizon": float(horizon),
        "validation_seed": args.validation_seed,
        "passed": all(item["pass"] for item in checks.values()),
        "failed": [name for name, item in checks.items() if not item["pass"]],
        "metrics": metrics, "checks": checks,
    }
    output = args.out or args.checkpoint.with_suffix(".validation.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("checkpoint", "horizon", "passed", "failed")}, indent=2))


if __name__ == "__main__":
    main()
