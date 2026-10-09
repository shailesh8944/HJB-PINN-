"""Visualize the staged horizon extension: (1) how the head-on backward-reachable
tube grows with each horizon stage, and (2) how the training losses evolve.

Reads the seed-0 final checkpoint of each chained run in the nocoriolis lineage.
Produces two PNGs in output/nocoriolis_recheck/figures/.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from controlled_tests import load_model, value
from vessel_dynamics import terminal
from config import R_COLLIDE

ROOT = Path("output/nocoriolis_recheck")
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cpu"

# Chained lineage in horizon order: (label, run directory).
LINEAGE = [
    ("3s (base)", "step22_3s_balanced_hold"),
    ("4s", "step26_4s_headon05_carrylr"),
    ("5s", "step27_5s_headon05_carrylr"),
    ("6s", "step28_6s_headon05_carrylr"),
    ("7s", "step29b_7s_lr3e6"),
    ("8s", "step30_8s_lr3e6"),
    ("9s", "step31_9s_lr3e6"),
    ("10s", "step32_10s_lr3e6"),
]


def seed0_final(run_dir):
    """Return (checkpoint_path, horizon) for seed 0's last stage, or None."""
    man = ROOT / run_dir / "manifest.json"
    if not man.exists():
        return None
    m = json.loads(man.read_text())
    run = next((r for r in m["runs"] if r["seed"] == 0), None)
    if not run or not run["stages"]:
        return None
    st = run["stages"][-1]
    return st["checkpoint"], st["horizon"]


def headon_grid(n=220, extent=6.0):
    xs = torch.linspace(-extent, extent, n)
    ys = torch.linspace(-extent, extent, n)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    z = torch.zeros(n * n, 9)
    z[:, 0] = gx.reshape(-1)
    z[:, 1] = gy.reshape(-1)
    z[:, 2] = math.pi          # head-on heading
    z[:, 3] = z[:, 5] = 0.8    # both surge speeds 0.8
    return z, gx, gy, xs, ys


def render_tubes(stages):
    n = len(stages)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows), squeeze=False)
    z, gx, gy, xs, ys = headon_grid()
    cell_area = float((xs[1] - xs[0]) * (ys[1] - ys[0]))
    for i, (label, path, horizon) in enumerate(stages):
        ax = axes[i // cols][i % cols]
        model, _ = load_model(path, DEVICE)
        with torch.no_grad():
            V = torch.cat([value(model, b, horizon) for b in z.split(8192)])
        Vg = V.reshape(gx.shape).numpy()
        vmax = float(np.abs(Vg).max())
        ax.contourf(xs, ys, Vg, levels=40, cmap="RdBu", vmin=-vmax, vmax=vmax)
        ax.contour(xs, ys, Vg, levels=[0.0], colors="k", linewidths=2.0)
        disk = plt.Circle((0, 0), R_COLLIDE, fill=False, ec="lime", lw=1.5, ls="--")
        ax.add_patch(disk)
        area = float((Vg <= 0).sum()) * cell_area
        ax.set_title(f"{label}  (capture area={area:.1f} m$^2$)")
        ax.set_xlabel("relative X [m]")
        ax.set_ylabel("relative Y [m]")
        ax.set_aspect("equal")
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle("Head-on backward-reachable tube (V≤0 at t=horizon) per stage",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = OUT / "tube_stages.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def render_losses(stages):
    n = len(stages)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows), squeeze=False)
    for i, (label, path, horizon) in enumerate(stages):
        ax = axes[i // cols][i % cols]
        _, ck = load_model(path, DEVICE)
        hist = ck.get("history", [])
        if not hist:
            ax.set_title(f"{label}: no history"); ax.axis("off"); continue
        steps = np.array([h["step"] for h in hist])
        total = np.array([h["loss"] for h in hist])
        vi = np.array([h["vi"] for h in hist])

        def smooth(a, k=21):
            if len(a) < k:
                return a
            return np.convolve(a, np.ones(k) / k, mode="same")

        ax.semilogy(steps, total, color="tab:blue", alpha=0.2, lw=0.7)
        ax.semilogy(steps, vi, color="tab:orange", alpha=0.2, lw=0.7)
        ax.semilogy(steps, smooth(total), color="tab:blue", lw=1.6, label="total loss")
        ax.semilogy(steps, smooth(vi), color="tab:orange", lw=1.6, label="VI residual")
        ax.set_title(f"{label}  (final VI={hist[-1]['vi']:.3f})")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle("Training losses per horizon-extension stage", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p = OUT / "loss_stages.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def main():
    stages = []
    for label, run_dir in LINEAGE:
        info = seed0_final(run_dir)
        if info is None:
            continue
        path, horizon = info
        stages.append((label, path, horizon))
    if not stages:
        raise SystemExit("no completed stages found")
    print("stages:", [(s[0], round(s[2], 1)) for s in stages])
    print("tube  ->", render_tubes(stages))
    print("loss  ->", render_losses(stages))


if __name__ == "__main__":
    main()
