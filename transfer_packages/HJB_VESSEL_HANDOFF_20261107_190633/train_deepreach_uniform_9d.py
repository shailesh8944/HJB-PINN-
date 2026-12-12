"""Uniform-sampling DeepReach baseline for the full 9D ASV game.

This deliberately mirrors the exact-boundary DeepReach reference used by
hji_verification/train_deepreach.py: uniformly resampled coordinates, source-
time points, a four-hidden-layer SIREN, and the L1 max-form HJI-VI residual.
It contains no hard-example, trajectory, head-on, or importance sampling.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from torch import nn

import train_overnight as physics


STATE_LO = [-15.0, -15.0, -math.pi, -0.2, -0.6, -0.2, -0.6, -1.5, -1.5]
STATE_HI = [15.0, 15.0, math.pi, 1.2, 0.6, 1.2, 0.6, 1.5, 1.5]


class Sine(nn.Module):
    def __init__(self, w0=30.0):
        super().__init__()
        self.w0 = w0

    def forward(self, x):
        return torch.sin(self.w0 * x)


class UniformDeepReachValue(nn.Module):
    """V(z,tau)=ell(z)+value_scale*tau*N(tau/T, normalized z)."""

    def __init__(self, hidden=512, sine_layers=4, value_scale=25.0, horizon=20.0):
        super().__init__()
        lo, hi = torch.tensor(STATE_LO), torch.tensor(STATE_HI)
        self.register_buffer("state_mid", (lo + hi) / 2.0)
        self.register_buffer("state_half", (hi - lo) / 2.0)
        self.horizon = float(horizon)
        self.value_scale = float(value_scale)

        modules = [nn.Linear(10, hidden), Sine(30.0)]
        for _ in range(sine_layers - 1):
            modules += [nn.Linear(hidden, hidden), Sine(30.0)]
        modules += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*modules)

        with torch.no_grad():
            linear = [module for module in self.net if isinstance(module, nn.Linear)]
            linear[0].weight.uniform_(-1.0 / 10.0, 1.0 / 10.0)
            for layer in linear[1:]:
                bound = math.sqrt(6.0 / layer.weight.shape[1]) / 30.0
                layer.weight.uniform_(-bound, bound)

    def forward(self, inp):
        z, tau = inp[:, :9], inp[:, 9:10]
        normalized_z = (z - self.state_mid) / self.state_half
        raw = self.net(torch.cat((tau / self.horizon, normalized_z), dim=1))
        return physics.terminal(z)[:, None] + self.value_scale * tau * raw


class PeriodicDeepReachValue(nn.Module):
    """Exact-terminal value model with a periodic relative-heading encoding.

    The physical states psi=-pi and psi=+pi are identical.  Encoding heading
    as (cos(psi), sin(psi)) makes that identity exact instead of asking the
    network to learn it from measure-zero boundary samples.
    """

    heading_encoding = "cos_sin"

    def __init__(self, hidden=512, sine_layers=4, value_scale=25.0, horizon=20.0):
        super().__init__()
        lo, hi = torch.tensor(STATE_LO), torch.tensor(STATE_HI)
        keep = torch.tensor([0, 1, 3, 4, 5, 6, 7, 8])
        self.register_buffer("state_mid", ((lo + hi) / 2.0)[keep])
        self.register_buffer("state_half", ((hi - lo) / 2.0)[keep])
        self.horizon = float(horizon)
        self.value_scale = float(value_scale)

        # tau + eight non-heading states + cos(psi) + sin(psi)
        inputs = 11
        modules = [nn.Linear(inputs, hidden), Sine(30.0)]
        for _ in range(sine_layers - 1):
            modules += [nn.Linear(hidden, hidden), Sine(30.0)]
        modules += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*modules)

        with torch.no_grad():
            linear = [module for module in self.net if isinstance(module, nn.Linear)]
            linear[0].weight.uniform_(-1.0 / inputs, 1.0 / inputs)
            for layer in linear[1:]:
                bound = math.sqrt(6.0 / layer.weight.shape[1]) / 30.0
                layer.weight.uniform_(-bound, bound)

    def forward(self, inp):
        z, tau = inp[:, :9], inp[:, 9:10]
        non_heading = torch.cat((z[:, :2], z[:, 3:]), dim=1)
        normalized = (non_heading - self.state_mid) / self.state_half
        psi = z[:, 2:3]
        features = torch.cat((tau / self.horizon, normalized,
                              torch.cos(psi), torch.sin(psi)), dim=1)
        raw = self.net(features)
        return physics.terminal(z)[:, None] + self.value_scale * tau * raw


def value_and_grads(model, z, tau):
    inp = torch.cat((z, tau[:, None]), dim=1).requires_grad_(True)
    value = model(inp).squeeze(1)
    grad = torch.autograd.grad(value.sum(), inp, create_graph=True)[0]
    return value, grad[:, 9], grad[:, :9]


def uniform_states(n, device, generator):
    lo = torch.tensor(STATE_LO, device=device)
    hi = torch.tensor(STATE_HI, device=device)
    return lo + (hi - lo) * torch.rand(n, 9, device=device, generator=generator)


def auxiliary_error(values, beta):
    """Optional smooth L1 training penalty; beta=0 preserves raw L1.

    The validator always measures unsmoothed errors independently.
    """
    if beta < 0:
        raise ValueError("smoothing beta must be nonnegative")
    if beta == 0:
        return values.abs()
    return torch.nn.functional.smooth_l1_loss(
        values, torch.zeros_like(values), beta=beta, reduction="none")


def uniform_regime_vi_loss(residual, z, slow_yaw_weight=None, slow_yaw_max=0.25):
    """Optionally balance VI loss across slow-yaw and other uniform states.

    This changes objective weights, not the uniform state/time draws. It is an
    experimental loss, not the unweighted published DeepReach baseline. An
    empty group in a small batch falls back to the ordinary mean; no resampling.
    """
    if slow_yaw_weight is None:
        return residual.abs().mean()
    if not 0 < slow_yaw_weight < 1 or slow_yaw_max <= 0:
        raise ValueError('invalid yaw regime loss weights or threshold')
    slow = (z[:, 7].abs() < slow_yaw_max) & (z[:, 8].abs() < slow_yaw_max)
    if not bool(slow.any()) or not bool((~slow).any()):
        return residual.abs().mean()
    return (slow_yaw_weight * residual[slow].abs().mean()
            + (1.0 - slow_yaw_weight) * residual[~slow].abs().mean())


def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def latest_checkpoint(out):
    checkpoints = sorted(out.glob("seed*_step*.pt"))
    return checkpoints[-1] if checkpoints else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/hji_9d_deepreach_uniform_seed0_100k"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--points", type=int, default=65_000)
    parser.add_argument("--source-points", type=int, default=1_000)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--sine-layers", type=int, default=4)
    parser.add_argument("--value-scale", type=float, default=25.0)
    parser.add_argument("--horizon", type=float, default=physics.T_HORIZON)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=5_000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--resume", nargs="?", const="latest")
    args = parser.parse_args()

    if not 0 <= args.source_points < args.points:
        parser.error("source-points must lie in [0, points)")
    if args.steps < 1 or args.horizon <= 0:
        parser.error("steps and horizon must be positive")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    model = UniformDeepReachValue(
        hidden=args.hidden,
        sine_layers=args.sine_layers,
        value_scale=args.value_scale,
        horizon=args.horizon,
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    config = {
        "method": "DeepReach-public-exact-uniform-9D-ASV",
        "purpose": "baseline matching the validated 3D ASV DeepReach formulation",
        "analytical_or_grid_training_labels": False,
        "seed": args.seed,
        "steps": args.steps,
        "points": args.points,
        "source_points": args.source_points,
        "lr": args.lr,
        "horizon_seconds": args.horizon,
        "time_coordinate": "positive remaining horizon tau",
        "state_lo": STATE_LO,
        "state_hi": STATE_HI,
        "architecture": {
            "inputs": ["tau_over_horizon", "nine_normalized_states"],
            "hidden": args.hidden,
            "sine_hidden_layers": args.sine_layers,
            "w0": 30.0,
            "value_scale": args.value_scale,
            "exact_terminal": "V(z,0)=ell(z)",
        },
        "loss": "sum(abs(max(V_tau-H, V-ell)))",
        "sampling": "uniform state and time; fixed source-time subset",
        "curriculum": "active horizon increases linearly from 0 to T",
        "targeted_sampling": False,
        "tail_or_structure_losses": False,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    start_step = 1
    history = []
    if args.resume:
        resume_path = latest_checkpoint(args.out) if args.resume == "latest" else Path(args.resume)
        if resume_path is None or not resume_path.exists():
            parser.error("no checkpoint is available to resume")
        saved = torch.load(resume_path, map_location=args.device, weights_only=False)
        model.load_state_dict(saved["net"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved.get("history", [])
        start_step = int(saved["step"]) + 1
        if "generator_state" in saved:
            generator.set_state(saved["generator_state"])
        print(json.dumps({"resumed": str(resume_path), "next_step": start_step}), flush=True)

    started = time.monotonic()
    for step in range(start_step, args.steps + 1):
        active_horizon = args.horizon * step / args.steps
        z = uniform_states(args.points, args.device, generator)
        tau = active_horizon * torch.rand(args.points, device=args.device, generator=generator)
        if args.source_points:
            tau[-args.source_points:] = 0.0

        optimizer.zero_grad(set_to_none=True)
        value, dvdtau, grad = value_and_grads(model, z, tau)
        residual = torch.maximum(
            dvdtau - physics.game_hamiltonian(z, grad),
            value - physics.terminal(z),
        )
        loss = residual.abs().sum()
        loss.backward()
        optimizer.step()

        should_record = (
            step == start_step
            or step % 25 == 0
            or step % args.log_every == 0
            or step % args.checkpoint_every == 0
            or step == args.steps
        )
        if should_record:
            elapsed = time.monotonic() - started
            completed = step - start_step + 1
            rate = completed / max(elapsed, 1e-9)
            history.append({
                "step": step,
                "vi_mean": float(residual.detach().abs().mean()),
                "vi_p95": float(residual.detach().abs().quantile(0.95)),
                "active_horizon_seconds": active_horizon,
                "steps_per_second": rate,
                "eta_hours": (args.steps - step) / max(rate, 1e-9) / 3600.0,
            })
        if step == start_step or step % args.log_every == 0:
            print(json.dumps(history[-1]), flush=True)

        if step % args.checkpoint_every == 0 or step == args.steps:
            checkpoint = args.out / f"seed{args.seed}_step{step:06d}.pt"
            atomic_save({
                "net": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "generator_state": generator.get_state(),
                "step": step,
                "history": history,
                "config": config,
            }, checkpoint)
            (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n")

    config["elapsed_seconds_this_process"] = time.monotonic() - started
    config["final_checkpoint"] = str(checkpoint.resolve())
    (args.out / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
