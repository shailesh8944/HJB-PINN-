"""Train uniform 9D DeepReach through validated 0.5-second horizon gates.

Each stage spends half its updates expanding from the last accepted horizon and
half holding at the proposed horizon. Both seeds must pass every held-out gate;
otherwise the process records the failure and exits without starting the next
stage.
"""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch

import train_overnight as physics
from train_deepreach_uniform_9d import (
    PeriodicDeepReachValue,
    UniformDeepReachValue,
    auxiliary_error,
    uniform_states,
    uniform_regime_vi_loss,
    value_and_grads,
)
from validate_deepreach_uniform_9d import evaluate, terminal_slope


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def upper_tail_mean(values, fraction):
    count = max(1, math.ceil(values.numel() * fraction))
    return values.flatten().topk(count).values.mean()


def save_checkpoint(path, model, optimizer, generator, config, seed, global_step,
                    local_step, active_horizon, history):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "net": model.state_dict(), "optimizer": optimizer.state_dict(),
        "generator_state": generator.get_state(), "config": config,
        "seed": seed, "step": global_step, "local_step": local_step,
        "active_horizon": active_horizon, "history": history,
    }, temporary)
    os.replace(temporary, path)


def model_and_optimizer(args, seed, previous):
    torch.manual_seed(seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model_class = PeriodicDeepReachValue if args.periodic_heading else UniformDeepReachValue
    model = model_class(
        hidden=args.hidden, sine_layers=args.sine_layers,
        value_scale=args.value_scale, horizon=args.network_horizon).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    generator = torch.Generator(device=args.device).manual_seed(seed + 24011)
    global_step = 0
    if previous:
        saved = torch.load(previous, map_location=args.device, weights_only=False)
        model.load_state_dict(saved["net"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["generator_state"].cpu().to(torch.uint8))
        global_step = int(saved["step"])
    return model, optimizer, generator, global_step


def train_seed_stage(args, config, seed, start_horizon, target_horizon, previous, directory):
    model, optimizer, generator, global_step = model_and_optimizer(args, seed, previous)
    arrival_step = args.stage_steps // 2
    history = []
    checkpoints = []
    started = time.monotonic()

    for local_step in range(1, args.stage_steps + 1):
        progress = min(1.0, local_step / arrival_step)
        active_horizon = start_horizon + (target_horizon - start_horizon) * progress
        z = uniform_states(args.points, args.device, generator)
        tau = active_horizon * torch.rand(
            args.points, device=args.device, generator=generator)
        if args.source_points:
            tau[-args.source_points:] = 0.0

        optimizer.zero_grad(set_to_none=True)
        v, vt, grad = value_and_grads(model, z, tau)
        residual = torch.maximum(vt - physics.game_hamiltonian(z, grad),
                                 v - physics.terminal(z))
        obstacle_tail = torch.zeros((), device=args.device)
        monotonic_tail = torch.zeros((), device=args.device)
        slope_tail = torch.zeros((), device=args.device)
        if args.structure_weight:
            obstacle_tail = upper_tail_mean(
                auxiliary_error((v - physics.terminal(z)).clamp_min(0),
                                args.structure_huber_beta), args.tail_fraction)
            tau_more = tau + (active_horizon - tau) * torch.rand(
                args.points, device=args.device, generator=generator)
            v_more = model(torch.cat((z, tau_more[:, None]), dim=1)).squeeze(1)
            monotonic_tail = upper_tail_mean(
                auxiliary_error((v_more - v).clamp_min(0),
                                args.structure_huber_beta), args.tail_fraction)
            if args.slope_weight:
                slope_target = terminal_slope(z[-args.source_points:])
                slope_tail = upper_tail_mean(
                    auxiliary_error(vt[-args.source_points:] - slope_target,
                                    args.slope_huber_beta), args.tail_fraction)
            loss = (uniform_regime_vi_loss(residual, z, args.slow_yaw_weight, args.slow_yaw_max) + args.structure_weight *
                    (obstacle_tail + monotonic_tail) + args.slope_weight * slope_tail)
        else:
            loss = residual.abs().sum()
        loss.backward()
        if args.structure_weight:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        global_step += 1

        if local_step == 1 or local_step % args.log_every == 0:
            elapsed = time.monotonic() - started
            record = {
                "seed": seed, "target_horizon": target_horizon,
                "local_step": local_step, "global_step": global_step,
                "active_horizon": active_horizon,
                "phase": "curriculum" if local_step <= arrival_step else "hold",
                "vi_mean": float(residual.detach().abs().mean()),
                "vi_p95": float(residual.detach().abs().quantile(0.95)),
                "obstacle_tail": float(obstacle_tail.detach()),
                "monotonic_tail": float(monotonic_tail.detach()),
                "terminal_slope_tail": float(slope_tail.detach()),
                "steps_per_second": local_step / max(elapsed, 1e-9),
            }
            history.append(record)
            print(json.dumps(record), flush=True)

        if local_step in (arrival_step, args.stage_steps):
            label = "arrival" if local_step == arrival_step else "hold"
            checkpoint = directory / f"seed{seed}_{target_horizon:04.1f}s_{label}.pt"
            save_checkpoint(checkpoint, model, optimizer, generator, config, seed,
                            global_step, local_step, active_horizon, history)
            model.eval()
            metrics, checks = evaluate(model, target_horizon, args.device)
            model.train()
            result = {
                "phase": label, "checkpoint": str(checkpoint.resolve()),
                "horizon": target_horizon,
                "passed": all(item["pass"] for item in checks.values()),
                "failed": [name for name, item in checks.items() if not item["pass"]],
                "metrics": metrics, "checks": checks,
            }
            write_json(checkpoint.with_suffix(".validation.json"), result)
            checkpoints.append(result)
            print(json.dumps({"seed": seed, "horizon": target_horizon,
                              "phase": label, "passed": result["passed"],
                              "failed": result["failed"]}), flush=True)
    return checkpoints


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--maximum-horizon", type=float, default=20.0)
    parser.add_argument("--network-horizon", type=float,
                        help="time normalization used by the SIREN; inferred from an initial checkpoint")
    parser.add_argument("--horizon-increment", type=float, default=0.5)
    parser.add_argument("--stage-steps", type=int, default=5_000)
    parser.add_argument("--points", type=int, default=65_000)
    parser.add_argument("--source-points", type=int, default=1_000)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--sine-layers", type=int, default=4)
    parser.add_argument("--value-scale", type=float, default=25.0)
    parser.add_argument("--periodic-heading", action="store_true",
                        help="encode relative heading as cos(psi), sin(psi)")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--structure-weight", type=float, default=0.0)
    parser.add_argument("--slope-weight", type=float, default=0.0)
    parser.add_argument("--tail-fraction", type=float, default=0.05)
    parser.add_argument("--slow-yaw-weight", type=float, default=None,
                        help="optional VI loss weight for both |yaw rates| below slow-yaw-max; sampling stays uniform")
    parser.add_argument("--slow-yaw-max", type=float, default=0.25)
    parser.add_argument("--structure-huber-beta", type=float, default=0.0)
    parser.add_argument("--slope-huber-beta", type=float, default=0.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--start-horizon", type=float, default=0.0)
    parser.add_argument("--initial-checkpoint", type=Path)
    args = parser.parse_args()
    if args.stage_steps < 2 or args.stage_steps % 2:
        parser.error("stage-steps must be an even integer of at least two")
    if not 0 < args.horizon_increment <= args.maximum_horizon:
        parser.error("invalid horizon increment")
    if not 0 <= args.start_horizon < args.maximum_horizon:
        parser.error("start-horizon must lie in [0, maximum-horizon)")
    if args.start_horizon and (not args.initial_checkpoint or len(args.seeds) != 1):
        parser.error("a nonzero start-horizon requires one seed and --initial-checkpoint")
    if args.initial_checkpoint and not args.initial_checkpoint.exists():
        parser.error("initial checkpoint does not exist")
    if args.network_horizon is None:
        if args.initial_checkpoint:
            source = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=False)
            args.network_horizon = float(source["config"]["horizon_seconds"])
        else:
            args.network_horizon = args.maximum_horizon
    if args.network_horizon <= 0:
        parser.error("network-horizon must be positive")
    if not 0 <= args.source_points < args.points:
        parser.error("source-points must lie in [0, points)")
    if args.structure_weight < 0 or args.slope_weight < 0 or not 0 < args.tail_fraction <= 1:
        parser.error("invalid structure weight or tail fraction")
    if args.slope_weight and not args.source_points:
        parser.error("slope-weight requires source-points")
    if args.structure_huber_beta < 0 or args.slope_huber_beta < 0:
        parser.error("smoothing betas must be nonnegative")
    if (args.structure_huber_beta or args.slope_huber_beta) and not args.structure_weight:
        parser.error("smoothing requires the structured mean loss")
    if args.slope_huber_beta and not args.slope_weight:
        parser.error("slope smoothing requires a slope penalty")
    if args.slow_yaw_weight is not None and (not 0 < args.slow_yaw_weight < 1 or args.slow_yaw_max <= 0 or not args.structure_weight):
        parser.error("regime weighting requires 0 < weight < 1, positive yaw threshold and structured mean loss")
    if args.out.exists():
        parser.error("choose a new output directory; gated runs are immutable")
    args.out.mkdir(parents=True)

    config = {
        "method": ("DeepReach-public-exact-uniform-9D-ASV-gated-periodic"
                   if args.periodic_heading else
                   "DeepReach-public-exact-uniform-9D-ASV-gated"),
        "sampling": "uniform only",
        "targeted_sampling": False,
        "vi_regime_balance": ({"slow_yaw_abs_max": args.slow_yaw_max,
                               "slow_yaw_weight": args.slow_yaw_weight,
                               "other_weight": 1 - args.slow_yaw_weight}
                              if args.slow_yaw_weight is not None else None),
        "physics_module": str(Path(physics.__file__).resolve()),
        "physics_sha256": hashlib.sha256(Path(physics.__file__).read_bytes()).hexdigest(),
        "seeds": args.seeds,
        "start_horizon": args.start_horizon,
        "initial_checkpoint": str(args.initial_checkpoint.resolve()) if args.initial_checkpoint else None,
        "maximum_horizon": args.maximum_horizon,
        "horizon_increment": args.horizon_increment,
        "stage_steps": args.stage_steps,
        "curriculum_steps_per_stage": args.stage_steps // 2,
        "hold_steps_per_stage": args.stage_steps // 2,
        "points": args.points, "source_points": args.source_points,
        "lr": args.lr,
        "structure_weight": args.structure_weight,
        "terminal_slope_weight": args.slope_weight,
        "tail_fraction": args.tail_fraction,
        "structure_huber_beta": args.structure_huber_beta,
        "slope_huber_beta": args.slope_huber_beta,
        "horizon_seconds": args.network_horizon,
        "training_maximum_horizon": args.maximum_horizon,
        "architecture": {
            "hidden": args.hidden, "sine_hidden_layers": args.sine_layers,
            "value_scale": args.value_scale, "w0": 30.0,
            "exact_terminal": "V(z,0)=ell(z)",
            "heading_encoding": "cos_sin" if args.periodic_heading else "raw_normalized",
        },
        "loss": ("mean(abs(max(V_tau-H,V-ell))) + structure_weight*"
                 "(worst-tail obstacle + worst-tail time monotonicity) + "
                 "slope_weight*worst-tail zero-time slope error"
                 if args.structure_weight else
                 "sum(abs(max(V_tau-H, V-ell)))"),
        "promotion_rule": "all configured seeds must pass all held-out checks after the full-horizon hold",
    }
    if args.slow_yaw_weight is not None:
        config["method"] = "DeepReach-exact-uniform-sampling-regime-weighted-9D-ASV-gated"
        config["loss"] = config["loss"].replace("mean(abs(max(V_tau-H,V-ell)))", "regime_weighted_mean(abs(max(V_tau-H,V-ell)))")
    if args.structure_huber_beta or args.slope_huber_beta:
        config["loss"] += "; auxiliary penalties use optional smooth L1 before tail selection (see recorded betas); raw validation unchanged"
    manifest = {"config": config, "status": "running", "stages": []}
    write_json(args.out / "manifest.json", manifest)

    previous = {seed: args.initial_checkpoint for seed in args.seeds}
    count = round(args.maximum_horizon / args.horizon_increment)
    first_stage = round(args.start_horizon / args.horizon_increment) + 1
    for stage_index in range(first_stage, count + 1):
        target = round(stage_index * args.horizon_increment, 10)
        start = round(target - args.horizon_increment, 10)
        stage = {"start_horizon": start, "target_horizon": target, "seeds": []}
        for seed in args.seeds:
            results = train_seed_stage(args, config, seed, start, target,
                                       previous[seed], args.out)
            stage["seeds"].append({"seed": seed, "checkpoints": results})
            previous[seed] = Path(results[-1]["checkpoint"])
        stage["passed"] = all(
            seed_result["checkpoints"][-1]["passed"] for seed_result in stage["seeds"])
        manifest["stages"].append(stage)
        if not stage["passed"]:
            manifest["status"] = "blocked_at_gate"
            manifest["blocked_horizon"] = target
            write_json(args.out / "manifest.json", manifest)
            print(json.dumps({"status": manifest["status"],
                              "blocked_horizon": target}), flush=True)
            return
        manifest["last_accepted_horizon"] = target
        write_json(args.out / "manifest.json", manifest)

    manifest["status"] = "complete"
    write_json(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
