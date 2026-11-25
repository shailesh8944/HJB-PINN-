"""Repair a failed uniform DeepReach gate at a fixed horizon.

State and time samples remain uniform.  The added worst-tail terms enforce two
inequalities required by the reach tube: V <= ell and V(z,tau_more) <=
V(z,tau).  They contain no trajectory labels or targeted state samples.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch

import train_overnight as physics
from train_deepreach_uniform_9d import auxiliary_error, uniform_states, value_and_grads, uniform_regime_vi_loss
from train_deepreach_uniform_gated_9d import save_checkpoint
from validate_deepreach_uniform_9d import evaluate, load_checkpoint, terminal_slope


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def upper_tail_mean(values, fraction):
    if not 0 < fraction <= 1:
        raise ValueError("tail fraction must lie in (0, 1]")
    count = max(1, math.ceil(values.numel() * fraction))
    return values.flatten().topk(count).values.mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--horizon", type=float, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--updates", type=int, default=20_000)
    parser.add_argument("--validate-every", type=int, default=2_500)
    parser.add_argument("--points", type=int, default=65_000)
    parser.add_argument("--source-points", type=int, default=1_000)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--structure-weight", type=float, default=0.5)
    parser.add_argument("--slope-weight", type=float, default=0.5)
    parser.add_argument("--tail-fraction", type=float, default=0.05)
    parser.add_argument("--slow-yaw-weight", type=float, default=None)
    parser.add_argument("--slow-yaw-max", type=float, default=0.25)
    parser.add_argument("--structure-huber-beta", type=float, default=0.0)
    parser.add_argument("--slope-huber-beta", type=float, default=0.0)
    parser.add_argument("--resume-optimizer", action="store_true",
                        help="preserve Adam moments when continuing an unchanged loss")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--reason", default="fixed-horizon structured recovery",
                        help="recorded justification for this immutable continuation")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")
    if not args.checkpoint.exists():
        parser.error("checkpoint does not exist")
    if not 0 <= args.source_points < args.points:
        parser.error("source-points must lie in [0, points)")
    if args.structure_weight <= 0 or args.slope_weight < 0 or not 0 < args.tail_fraction <= 1:
        parser.error("invalid structure, slope, or tail setting")
    if args.slope_weight and not args.source_points:
        parser.error("slope-weight requires source-points")
    if args.structure_huber_beta < 0 or args.slope_huber_beta < 0:
        parser.error("smoothing betas must be nonnegative")
    if args.slow_yaw_weight is not None and (not 0 < args.slow_yaw_weight < 1 or args.slow_yaw_max <= 0):
        parser.error("regime weighting requires 0 < weight < 1 and positive yaw threshold")
    args.out.mkdir(parents=True)

    model, saved = load_checkpoint(args.checkpoint, args.device)
    model.train()
    # Fresh moments are appropriate for a changed objective. An unchanged
    # continuation can explicitly preserve the saved Adam state.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.resume_optimizer:
        source_config = saved["config"]
        required = {"structure_weight": args.structure_weight,
                    "terminal_slope_weight": args.slope_weight,
                    "tail_fraction": args.tail_fraction,
                    "structure_huber_beta": args.structure_huber_beta,
                    "slope_huber_beta": args.slope_huber_beta}
        for key, value in required.items():
            source_value = source_config.get(key, 0.0 if key.endswith("huber_beta") else None)
            if source_value != value:
                parser.error(f"cannot resume optimizer with changed {key}")
        regime = source_config.get("vi_regime_balance")
        if ((regime is None) != (args.slow_yaw_weight is None) or
            (regime is not None and (regime["slow_yaw_weight"] != args.slow_yaw_weight or
                                    regime["slow_yaw_abs_max"] != args.slow_yaw_max))):
            parser.error("cannot resume optimizer with changed VI regime weighting")
        optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
    generator = torch.Generator(device=args.device)
    generator.set_state(saved["generator_state"].cpu().to(torch.uint8))
    config = copy.deepcopy(saved["config"])
    config.update({
        "method": "DeepReach-public-exact-uniform-9D-ASV-gated-structured",
        "sampling": "uniform state and time only; fixed source-time subset",
        "targeted_sampling": False,
        "points": args.points,
        "source_points": args.source_points,
        "lr": args.lr,
        "continuation_updates": args.updates,
        "continuation_horizon": args.horizon,
        "continuation_source_checkpoint": str(args.checkpoint.resolve()),
        "physics_module": str(Path(physics.__file__).resolve()),
        "physics_sha256": hashlib.sha256(Path(physics.__file__).read_bytes()).hexdigest(),
        "structure_weight": args.structure_weight,
        "terminal_slope_weight": args.slope_weight,
        "tail_fraction": args.tail_fraction,
        "structure_huber_beta": args.structure_huber_beta,
        "slope_huber_beta": args.slope_huber_beta,
        "vi_regime_balance": ({"slow_yaw_abs_max": args.slow_yaw_max,
                               "slow_yaw_weight": args.slow_yaw_weight,
                               "other_weight": 1 - args.slow_yaw_weight}
                              if args.slow_yaw_weight is not None else None),
        "loss": "mean(abs(max(V_tau-H,V-ell))) + structure*(worst-tail obstacle + worst-tail time monotonicity) + slope*worst-tail zero-time slope error",
    })
    if args.slow_yaw_weight is not None:
        config["method"] = "DeepReach-exact-uniform-sampling-regime-weighted-9D-ASV-hold"
        config["loss"] = config["loss"].replace("mean(abs(max(V_tau-H,V-ell)))", "regime_weighted_mean(abs(max(V_tau-H,V-ell)))")
    if args.structure_huber_beta or args.slope_huber_beta:
        config["loss"] += "; auxiliary penalties use optional smooth L1 before tail selection (see recorded betas); raw validation unchanged"
    seed = int(saved.get("seed", 0))
    global_step = int(saved["step"])
    history = []
    manifest = {
        "status": "running",
        "source_checkpoint": str(args.checkpoint.resolve()),
        "horizon": args.horizon,
        "maximum_extra_updates": args.updates,
        "validate_every": args.validate_every,
        "checkpoints": [],
        "sampling": "uniform only; fixed-horizon continuation",
        "intervention": {
            "reason": args.reason,
            "fresh_optimizer": not args.resume_optimizer,
            "lr": args.lr,
            "points": args.points,
            "source_points": args.source_points,
            "physics_sha256": config["physics_sha256"],
            "structure_weight": args.structure_weight,
            "slope_weight": args.slope_weight,
            "tail_fraction": args.tail_fraction,
            "slow_yaw_weight": args.slow_yaw_weight,
            "slow_yaw_max": args.slow_yaw_max,
            "structure_huber_beta": args.structure_huber_beta,
            "slope_huber_beta": args.slope_huber_beta,
        },
    }
    write_json(args.out / "manifest.json", manifest)
    write_json(args.out / "config.json", config)
    started = time.monotonic()

    for step in range(1, args.updates + 1):
        z = uniform_states(args.points, args.device, generator)
        tau = args.horizon * torch.rand(args.points, device=args.device, generator=generator)
        if args.source_points:
            tau[-args.source_points:] = 0.0

        optimizer.zero_grad(set_to_none=True)
        v, vt, grad = value_and_grads(model, z, tau)
        residual = torch.maximum(vt - physics.game_hamiltonian(z, grad),
                                 v - physics.terminal(z))
        vi_loss = uniform_regime_vi_loss(residual, z, args.slow_yaw_weight, args.slow_yaw_max)
        obstacle_tail = upper_tail_mean(auxiliary_error(
            (v - physics.terminal(z)).clamp_min(0), args.structure_huber_beta),
                                        args.tail_fraction)
        tau_more = tau + (args.horizon - tau) * torch.rand(
            args.points, device=args.device, generator=generator)
        v_more = model(torch.cat((z, tau_more[:, None]), dim=1)).squeeze(1)
        monotonic_tail = upper_tail_mean(auxiliary_error(
            (v_more - v).clamp_min(0), args.structure_huber_beta),
                                         args.tail_fraction)
        slope_tail = torch.zeros((), device=args.device)
        if args.slope_weight:
            slope_target = terminal_slope(z[-args.source_points:])
            slope_tail = upper_tail_mean(
                auxiliary_error(vt[-args.source_points:] - slope_target,
                                args.slope_huber_beta), args.tail_fraction)
        loss = (vi_loss + args.structure_weight * (obstacle_tail + monotonic_tail)
                + args.slope_weight * slope_tail)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        global_step += 1

        if step == 1 or step % args.log_every == 0:
            record = {
                "extra_step": step, "global_step": global_step,
                "horizon": args.horizon, "loss": float(loss.detach()),
                "vi_mean": float(residual.detach().abs().mean()),
                "vi_training_loss": float(vi_loss.detach()),
                "vi_p95": float(residual.detach().abs().quantile(0.95)),
                "obstacle_tail": float(obstacle_tail.detach()),
                "monotonic_tail": float(monotonic_tail.detach()),
                "terminal_slope_tail": float(slope_tail.detach()),
                "grad_norm": float(grad_norm),
                "steps_per_second": step / max(time.monotonic() - started, 1e-9),
            }
            history.append(record)
            print(json.dumps(record), flush=True)

        if step % args.validate_every == 0 or step == args.updates:
            checkpoint = args.out / f"seed{seed}_{args.horizon:04.1f}s_slope_structured_{step:05d}.pt"
            save_checkpoint(checkpoint, model, optimizer, generator, config, seed,
                            global_step, step, args.horizon, history)
            model.eval()
            metrics, checks = evaluate(model, args.horizon, args.device)
            model.train()
            result = {
                "checkpoint": str(checkpoint.resolve()), "extra_step": step,
                "passed": all(item["pass"] for item in checks.values()),
                "failed": [name for name, item in checks.items() if not item["pass"]],
                "metrics": metrics, "checks": checks,
            }
            write_json(checkpoint.with_suffix(".validation.json"), result)
            manifest["checkpoints"].append(result)
            print(json.dumps({"extra_step": step, "passed": result["passed"],
                              "failed": result["failed"]}), flush=True)
            if result["passed"]:
                manifest["status"] = "passed"
                manifest["accepted_checkpoint"] = result["checkpoint"]
                write_json(args.out / "manifest.json", manifest)
                return
            write_json(args.out / "manifest.json", manifest)

    manifest["status"] = "blocked_after_structured_hold"
    write_json(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
