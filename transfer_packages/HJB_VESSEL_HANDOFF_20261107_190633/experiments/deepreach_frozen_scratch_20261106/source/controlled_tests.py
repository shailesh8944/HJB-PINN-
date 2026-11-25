"""Paired, bounded HJI training experiments; production training is untouched."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from config import STATE_LO, STATE_HI, T_HORIZON
from value_network import SIREN, value_and_grads
from vessel_dynamics import game_vi_residual, terminal


class PhysicalValue(nn.Module):
    """An affine output parameterization with all derivatives in physical units."""
    def __init__(self, hidden=512, layers=3, scale=1.0, offset=0.0):
        super().__init__()
        self.net = SIREN(STATE_LO + [-T_HORIZON], STATE_HI + [0.0], hidden, layers)
        self.scale, self.offset = scale, offset

    def forward(self, x):
        return self.offset + self.scale * self.net(x)


class _NonNegCorrection(torch.nn.Module):
    """softplus(raw) >= 0, so the correction can only push V DOWN.

    V = ell + t*N with t = -T <= 0. Forcing N >= 0 gives V = ell - T*N <= ell
    identically, which is a theorem, not a preference: V(z,T) is a min over
    t in [0,T] of ell along the trajectory and t = 0 is always available, so
    V <= ell(z) everywhere. It also makes V non-increasing in T whenever N does
    not fall faster than 1/T.

    Why this matters: V == ell is a SPURIOUS EXACT SOLUTION of the variational
    inequality min(dV/dt + H, ell - V). At V = ell the second argument is 0, so
    the min is 0 wherever the PDE term is non-negative -- zero loss and zero
    gradient. The network parks there and never propagates backward in time.
    Measured on frozen_plant_costate_20261103 seed 0: V spans only 0.26-0.36 m
    across ALL relative headings where the truth spans 3-8 m, and V rises 0.377 m
    ABOVE ell at T = 2 s. Restricting the correction's sign removes the escape
    route; the only motion left is the correct one.
    """
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return torch.nn.functional.softplus(self.inner(x))


class ExactBoundaryValue(PhysicalValue):
    """V(z,t)=ell(z)+t*N(z,t); t is the negative remaining-time coordinate."""
    def __init__(self, hidden=512, layers=3, nonneg=False):
        super().__init__(hidden, layers)
        with torch.no_grad():
            self.net.net[-1].weight.zero_()
            self.net.net[-1].bias.zero_()
            if nonneg:
                # softplus(b) = N0; start the correction small but strictly
                # positive so there is gradient to grow from.
                self.net.net[-1].bias.fill_(-4.0)      # softplus(-4) ~ 0.018
        if nonneg:
            self.net = _NonNegCorrection(self.net)

    def forward(self, x):
        return terminal(x[:, :9])[:, None] + x[:, 9:10] * self.net(x)


def reparameterize(model, scale, offset):
    result = copy.deepcopy(model)
    last = result.net.net[-1]
    with torch.no_grad():
        last.weight.mul_(model.scale / scale)
        last.bias.copy_((model.offset + model.scale * last.bias - offset) / scale)
    result.scale, result.offset = scale, offset
    return result


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if "experiment" in ck:
        cfg = ck["experiment"]
        if cfg.get("formulation") == "exact_boundary":
            # A non-negative correction wraps the SIREN in _NonNegCorrection, which
            # prefixes every parameter with "net.inner.". Detect that from the saved
            # state so a checkpoint reloads into the architecture it was trained in.
            nonneg = cfg.get("nonneg_correction")
            if nonneg is None:
                nonneg = any(k.startswith("net.inner.") for k in ck["net"])
            model = ExactBoundaryValue(cfg["hidden"], cfg["layers"], nonneg=bool(nonneg))
        else:
            model = PhysicalValue(cfg["hidden"], cfg["layers"], cfg["scale"], cfg["offset"])
        model.load_state_dict(ck["net"])
    else:
        state = ck["net"]
        hidden = state["net.0.weight"].shape[0]
        layers = sum(k.startswith("net.") and k.endswith(".weight") for k in state) - 1
        model = PhysicalValue(hidden, layers)
        model.net.load_state_dict(state)
    return model.to(device).eval(), ck


def sample(n, device, generator):
    lo = torch.tensor(STATE_LO, device=device)
    hi = torch.tensor(STATE_HI, device=device)
    return lo + (hi - lo) * torch.rand(n, 9, device=device, generator=generator)


def horizon_at(step, steps, horizon, fraction):
    return min(horizon, 0.001 + horizon * step / max(1, fraction * steps))


def value(model, z, seconds):
    return model(torch.cat((z, torch.full_like(z[:, :1], -seconds)), 1)).squeeze(1)


def evaluate(model, horizon, device):
    gen = torch.Generator(device=device).manual_seed(1907)
    z = sample(2048, device, gen)
    head = z.clone()
    head[:, 2] = math.pi
    head[:, 3] = head[:, 5] = 0.8
    head[:, [4, 6, 7, 8]] = 0
    disk = head[:1024].clone()
    theta = 2 * math.pi * torch.rand(len(disk), device=device, generator=gen)
    radius = 0.95 * torch.sqrt(torch.rand(len(disk), device=device, generator=gen))
    disk[:, 0], disk[:, 1] = radius * theta.cos(), radius * theta.sin()
    with torch.no_grad():
        result = {
            "terminal_uniform_l1": float((value(model, z, 0) - terminal(z)).abs().mean()),
            "terminal_headon_l1": float((value(model, head, 0) - terminal(head)).abs().mean()),
            "disk_coverage_t0": float((value(model, disk, 0) <= 0).float().mean()),
            "disk_coverage_horizon": float((value(model, disk, horizon) <= 0).float().mean()),
            "time_change_l1": float((value(model, head, horizon) - value(model, head, 0)).abs().mean()),
            "obstacle_violation": float((value(model, z, horizon) - terminal(z)).clamp_min(0).mean()),
            "monotonic_violation": float((value(model, head, horizon) - value(model, head, 0)).clamp_min(0).mean()),
        }
    probe = torch.tensor([[4., 0., math.pi, .8, 0., .8, 0., 0., 0.]], device=device)
    v, dt, g = value_and_grads(model, probe, torch.zeros(1, device=device))
    result.update(value_x4_t0=float(v.detach()[0]), slope_x4=float(-dt.detach()[0]),
                  terminal_due_x4=float(g.detach()[0, 3]))
    tc = -horizon * torch.rand(256, device=device, generator=gen)
    v, dt, g = value_and_grads(model, z[:256], tc)
    result["vi_uniform_l1"] = float(game_vi_residual(z[:256], v, dt, g).abs().mean().detach())
    v, dt, g = value_and_grads(model, head[:256], tc)
    result["vi_headon_l1"] = float(game_vi_residual(head[:256], v, dt, g).abs().mean().detach())
    if not all(math.isfinite(x) for x in result.values()):
        raise FloatingPointError("non-finite validation")
    return result


def save_stage(model, opt, directory, stage, cfg, history, horizon, device):
    metrics = evaluate(model, horizon, device)
    path = directory / f"{stage}.pt"
    torch.save(dict(net=model.state_dict(), opt=opt.state_dict(), experiment=cfg,
                    stage=stage, horizon=horizon, metrics=metrics, history=history), path)
    print(json.dumps(dict(stage=str(path), metrics=metrics)), flush=True)
    return dict(stage=stage, checkpoint=str(path.resolve()), horizon=horizon, metrics=metrics)


def calibrate(model, batch, device, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    z, zb = sample(batch, device, gen), sample(batch, device, gen)
    v, dt, g = value_and_grads(model, z, -0.001 * torch.rand(batch, device=device, generator=gen))
    a = (value(model, zb, 0) - terminal(zb)).abs().mean()
    b = game_vi_residual(z, v, dt, g).abs().mean()
    return float((a / b.clamp_min(1e-12)).detach())


def pretrain(model, cfg, args, directory, device):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 300)
    history, stages = [], []
    for step in range(1, args.pretrain_steps + 1):
        opt.zero_grad(set_to_none=True)
        z = sample(args.batch, device, gen)
        physical_loss = (value(model, z, 0) - terminal(z)).abs().mean()
        (physical_loss / model.scale).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1:
            history.append(dict(step=step, terminal=float(physical_loss.detach()), grad_norm=float(norm)))
        if step in {args.pretrain_steps // 2, args.pretrain_steps}:
            stages.append(save_stage(model, opt, directory, f"pretrain_{step:05d}", cfg, history, 0., device))
    return model, opt, stages


def joint(model, opt, cfg, args, directory, device):
    for group in opt.param_groups:
        group["lr"] = cfg["lr"]
    gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 700)
    history = []
    stages = [save_stage(model, opt, directory, "joint_00000", cfg, history, 0., device)]
    milestones = {min(50, args.joint_steps), args.joint_steps // 4, args.joint_steps // 2, args.joint_steps}
    for step in range(1, args.joint_steps + 1):
        opt.zero_grad(set_to_none=True)
        h = horizon_at(step - 1, args.joint_steps, args.horizon, cfg["curric_frac"])
        z, zb = sample(args.batch, device, gen), sample(args.batch, device, gen)
        tc = -h * torch.rand(args.batch, device=device, generator=gen)
        v, dt, g = value_and_grads(model, z, tc)
        pde = game_vi_residual(z, v, dt, g).abs().mean()
        bc = (value(model, zb, 0) - terminal(zb)).abs().mean()
        loss = (bc + cfg["pde_weight"] * pde) / model.scale
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 25 == 0 or step == 1:
            history.append(dict(step=step, terminal=float(bc.detach()), vi=float(pde.detach()),
                                horizon=h, grad_norm=float(norm)))
        if step in milestones:
            stages.append(save_stage(model, opt, directory, f"joint_{step:05d}", cfg, history, h, device))
    return stages


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--pretrain-steps", type=int, default=4000)
    ap.add_argument("--joint-steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--horizon", type=float, default=2.)
    args = ap.parse_args()
    if min(args.batch, args.hidden, args.layers, args.pretrain_steps, args.joint_steps) < 1:
        ap.error("counts must be positive")
    if not 0 < args.horizon <= T_HORIZON:
        ap.error(f"horizon must be in (0, {T_HORIZON:g}]")
    if args.out.exists():
        ap.error("use a new output directory; existing experiments are never overwritten")
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    manifest = dict(settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    runs=[], pretraining=[], status="running")
    started = time.monotonic()
    for seed in args.seeds:
        torch.manual_seed(seed)
        initial = PhysicalValue(args.hidden, args.layers).to(args.device)
        weight = calibrate(initial, args.batch, args.device, seed + 100)
        for scale, offset, name in [(1., 0., "raw"), (20., 10., "scaled")]:
            model = reparameterize(initial, scale, offset)
            cfg = dict(seed=seed, scale=scale, offset=offset, hidden=args.hidden, layers=args.layers,
                       pde_weight=weight, lr=args.lr, batch=args.batch, horizon=args.horizon,
                       sampling="uniform", initialization="matched physical value", name=name)
            directory = args.out / f"seed{seed}_{name}_pretrain"
            directory.mkdir()
            model, opt, stages = pretrain(model, cfg, args, directory, args.device)
            manifest["pretraining"].append(dict(name=name, seed=seed, stages=stages))
            variants = [(name + "_baseline", args.lr, 1.), (name + "_gentle", args.lr / 10, 1.)]
            if name == "scaled":
                variants.append((name + "_gentle_hold", args.lr / 10, .5))
            for variant, lr, fraction in variants:
                branch = copy.deepcopy(model)
                branch_opt = torch.optim.Adam(branch.parameters(), lr=lr)
                branch_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
                branch_cfg = dict(cfg, name=variant, lr=lr, curric_frac=fraction)
                directory = args.out / f"seed{seed}_{variant}"
                directory.mkdir()
                stages = joint(branch, branch_opt, branch_cfg, args, directory, args.device)
                manifest["runs"].append(dict(name=variant, seed=seed, config=branch_cfg, stages=stages))
                (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    manifest.update(status="complete", elapsed_seconds=time.monotonic() - started)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"COMPLETE: {manifest['elapsed_seconds']:.1f}s; {args.out}", flush=True)


if __name__ == "__main__":
    main()
