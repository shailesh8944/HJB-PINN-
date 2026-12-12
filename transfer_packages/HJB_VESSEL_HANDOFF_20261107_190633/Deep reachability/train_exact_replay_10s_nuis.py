"""Resumable 10 s exact-boundary HJI training with encounter replay.

Variant of train_exact_replay_10s.py that adds a drift-scaled, near-field
nuisance-gradient penalty. The circle-collapse diagnosis (circle_diagnosis_
20261018) showed the value function fakes a zero Hamiltonian by inflating the
velocity-state gradients (dominantly dV/du_e): at a head-on state the spatial
closing term (-1.72) is cancelled by a +2.50 surge-gradient drift term, so
V_tau ~ 0 and the BRT stays frozen at the collision circle. This penalty
charges the per-sample contribution of the six velocity-state gradients to H,
i.e. (gradV[:, vel] * drift0(z)[:, vel])**2, weighted toward the near field,
so the optimizer can no longer hide error in those amplified channels and is
forced to propagate the value in time. Weight is intentionally small so the
physically-real (small) velocity dependence survives.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from config import T_HORIZON, IUE, IVE, IUI, IVI, IRE, IRI, R_COLLIDE
from controlled_tests import ExactBoundaryValue, horizon_at
from exact_boundary_tests import (LIMITS, checkpoint, time_balanced_vi_residual,
                                  training_states, upper_tail_mean)
from value_network import value_and_grads
from vessel_dynamics import terminal, drift0

VELOCITY_INDICES = [IUE, IVE, IUI, IVI, IRE, IRI]


def write_manifest(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def save_training_checkpoint(model, opt, generator, directory, step, horizon, cfg, history, device):
    stage = checkpoint(model, opt, directory, step, horizon, cfg, history, device)
    saved = torch.load(stage["checkpoint"], map_location="cpu", weights_only=False)
    saved["generator_state"] = generator.get_state().cpu()
    torch.save(saved, stage["checkpoint"])
    return stage


def latest_stage(run):
    return max(run["stages"], key=lambda item: int(item["stage"].split("_")[-1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--checkpoint-every", type=int, default=5000)
    ap.add_argument("--nuisance-weight", type=float, default=1e-2,
                    help="weight on the drift-scaled velocity-gradient penalty")
    ap.add_argument("--nuisance-radius", type=float, default=6.0,
                    help="near-field length scale (m) for the Gaussian spatial weight")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if T_HORIZON != 10.:
        ap.error("config.T_HORIZON must be 10 seconds")
    if min(args.steps, args.batch, args.checkpoint_every) < 1 or args.lr <= 0:
        ap.error("steps, batch, checkpoint interval, and learning rate must be positive")
    manifest_path = args.out / "manifest.json"
    if args.resume:
        if not manifest_path.exists():
            ap.error("--resume requires an existing manifest")
        manifest = json.loads(manifest_path.read_text())
    else:
        if args.out.exists():
            ap.error("choose a new output directory or pass --resume")
        args.out.mkdir(parents=True)
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        settings.update(horizon=T_HORIZON, residual="time_balanced",
                        sampling="encounter_replay_mixture", boundary_fraction=.25,
                        replay_fraction=.25, headon_fraction=.10,
                        structure_penalty=.5, curriculum_fraction=.5,
                        hold_lr_scale=.3,
                        nuisance_weight=args.nuisance_weight,
                        nuisance_radius=args.nuisance_radius,
                        nuisance_penalty="drift-scaled near-field velocity-gradient "
                                         "(gradV[:,vel]*drift0(z)[:,vel])**2")
        manifest = dict(settings=settings, limits=LIMITS, runs=[], pretraining=[], status="running",
                        note="Experimental 10 s continuation; requires staged-gate review.")
        write_manifest(manifest_path, manifest)

    torch.set_num_threads(4)
    started = time.monotonic()
    for seed in args.seeds:
        existing = next((run for run in manifest["runs"] if run["seed"] == seed), None)
        cfg = dict(formulation="exact_boundary", name="exact_replay_10s", seed=seed,
                   hidden=512, layers=3, scale=1., offset=0., lr=args.lr,
                   batch=args.batch, horizon=T_HORIZON, curric_frac=.5,
                   sampling="encounter_replay_mixture", boundary_fraction=.25,
                   replay_fraction=.25, headon_fraction=.10,
                   structure_penalty=.5, hold_lr_scale=.3,
                   initialization="zero final layer; V=ell",
                   residual="time_balanced",
                   nuisance_weight=args.nuisance_weight,
                   nuisance_radius=args.nuisance_radius,
                   loss="mean absolute balanced HJI-VI residual; no slope supervision; "
                        "+ drift-scaled near-field velocity-gradient penalty")
        model = ExactBoundaryValue().to(args.device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        generator = torch.Generator(device=args.device).manual_seed(seed + 1700)
        history, stages, start_step = [], [], 0
        if existing and existing["stages"]:
            previous = latest_stage(existing)
            saved = torch.load(previous["checkpoint"], map_location=args.device, weights_only=False)
            model.load_state_dict(saved["net"]); opt.load_state_dict(saved["opt"])
            generator.set_state(saved["generator_state"].cpu().to(torch.uint8))
            history = saved.get("history", [])
            stages = existing["stages"]
            start_step = int(previous["stage"].split("_")[-1])
        elif existing:
            manifest["runs"].remove(existing)
            existing = None
        if start_step >= args.steps:
            continue
        if start_step >= args.steps // 2:
            for group in opt.param_groups:
                group["lr"] = args.lr * .3
        directory = args.out / f"seed{seed}_exact_replay"
        directory.mkdir(exist_ok=True)
        if not stages:
            stages.append(save_training_checkpoint(model, opt, generator, directory,
                                                    0, 0., cfg, history, args.device))
        run = existing or dict(name="exact_replay_10s", seed=seed, config=cfg, stages=stages)
        if not existing:
            manifest["runs"].append(run)
        for step in range(start_step + 1, args.steps + 1):
            if step == args.steps // 2 + 1:
                for group in opt.param_groups:
                    group["lr"] = args.lr * .3
            opt.zero_grad(set_to_none=True)
            horizon = horizon_at(step - 1, args.steps, T_HORIZON, .5)
            z = training_states(args.batch, args.device, generator, "encounter_replay_mixture",
                                .25, .25, .10)
            t = -horizon * torch.rand(args.batch, device=args.device, generator=generator)
            v, dt, grad = value_and_grads(model, z, t)
            correction = model.net(torch.cat([z, t[:, None]], 1)).squeeze(1)
            vi_loss = time_balanced_vi_residual(z, v, dt, grad, correction, -t).abs().mean()
            obstacle_tail = upper_tail_mean((v - terminal(z)).clamp_min(0))
            remaining = -t
            more_remaining = remaining + (horizon - remaining) * torch.rand(
                args.batch, device=args.device, generator=generator)
            v_more = model(torch.cat((z, -more_remaining[:, None]), 1)).squeeze(1)
            monotonic_tail = upper_tail_mean((v_more - v).clamp_min(0))
            # Drift-scaled near-field velocity-gradient (nuisance) penalty.
            # drift0 is detached (it is the control-independent dynamics, not a
            # learned quantity); grad keeps its graph so the penalty flows into
            # the network's velocity-state gradients. The per-channel term equals
            # each velocity gradient's contribution to the Hamiltonian, so we
            # suppress the H-cancellation directly rather than the bare gradient.
            drift = drift0(z).detach()
            velocity_h_contrib = grad[:, VELOCITY_INDICES] * drift[:, VELOCITY_INDICES]
            radius = torch.linalg.vector_norm(z[:, :2], dim=1)
            near_field = torch.exp(-(radius / args.nuisance_radius) ** 2)
            nuisance_penalty = (near_field[:, None] * velocity_h_contrib ** 2).mean()
            loss = (vi_loss + .5 * (obstacle_tail + monotonic_tail)
                    + args.nuisance_weight * nuisance_penalty)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            if step % 25 == 0 or step == start_step + 1:
                history.append(dict(step=step, loss=float(loss.detach()), vi=float(vi_loss.detach()),
                                    obstacle_tail=float(obstacle_tail.detach()),
                                    monotonic_tail=float(monotonic_tail.detach()),
                                    nuisance=float(nuisance_penalty.detach()),
                                    grad_norm=float(norm), horizon=horizon,
                                    lr=opt.param_groups[0]["lr"]))
            if step % args.checkpoint_every == 0 or step == args.steps:
                stage = save_training_checkpoint(model, opt, generator, directory, step, horizon,
                                                 cfg, history, args.device)
                run["stages"].append(stage)
                manifest.update(status="running", last_checkpoint=dict(seed=seed, step=step))
                write_manifest(manifest_path, manifest)
        write_manifest(manifest_path, manifest)
    manifest.update(status="complete", elapsed_seconds=manifest.get("elapsed_seconds", 0.) + time.monotonic() - started,
                    eligible_for_review=all(run["stages"][-1]["passed"] for run in manifest["runs"]))
    write_manifest(manifest_path, manifest)
    print(f"COMPLETE: eligible_for_review={manifest['eligible_for_review']}", flush=True)


if __name__ == "__main__":
    main()
