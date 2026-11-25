"""Continue a failed uniform DeepReach gate without advancing its horizon."""

import argparse
import json
import os
import time
from pathlib import Path

import torch

import train_overnight as physics
from train_deepreach_uniform_9d import uniform_states, value_and_grads
from train_deepreach_uniform_gated_9d import save_checkpoint
from validate_deepreach_uniform_9d import evaluate, load_checkpoint


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--horizon", type=float, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--updates", type=int, default=10_000)
    parser.add_argument("--validate-every", type=int, default=2_500)
    parser.add_argument("--points", type=int, default=65_000)
    parser.add_argument("--source-points", type=int, default=1_000)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")
    args.out.mkdir(parents=True)

    model, saved = load_checkpoint(args.checkpoint, args.device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    optimizer.load_state_dict(saved["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = args.lr
    generator = torch.Generator(device=args.device)
    generator.set_state(saved["generator_state"].cpu().to(torch.uint8))
    config = saved["config"]
    seed = int(saved.get("seed", 0))
    global_step = int(saved["step"])
    history = []
    manifest = {
        "status": "running", "source_checkpoint": str(args.checkpoint.resolve()),
        "horizon": args.horizon, "maximum_extra_updates": args.updates,
        "validate_every": args.validate_every, "checkpoints": [],
        "sampling": "uniform only; fixed-horizon continuation",
    }
    write_json(args.out / "manifest.json", manifest)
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
        residual.abs().sum().backward()
        optimizer.step()
        global_step += 1
        if step == 1 or step % args.log_every == 0:
            record = {
                "extra_step": step, "global_step": global_step,
                "horizon": args.horizon,
                "vi_mean": float(residual.detach().abs().mean()),
                "vi_p95": float(residual.detach().abs().quantile(0.95)),
                "steps_per_second": step / max(time.monotonic() - started, 1e-9),
            }
            history.append(record)
            print(json.dumps(record), flush=True)
        if step % args.validate_every == 0 or step == args.updates:
            checkpoint = args.out / f"seed{seed}_{args.horizon:04.1f}s_extra_{step:05d}.pt"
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
    manifest["status"] = "blocked_after_extra_hold"
    write_json(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
