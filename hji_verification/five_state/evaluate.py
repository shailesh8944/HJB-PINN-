"""Plot training diagnostics and fixed-yaw-rate slices of a 5-D checkpoint."""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from kcs_nomoto import BETA, HORIZON, NOMOTO_K_PER_S, RUDDER_MAX_DEG
from model import DeepReach5D


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = DeepReach5D().to(device)
    model.load_state_dict(checkpoint["net"])
    model.eval()
    return model, checkpoint


@torch.inference_mode()
def evaluate_slice(model, x_grid, y_grid, psi, q_e, q_p, tau, device, batch=65536):
    flat_x = torch.as_tensor(x_grid.ravel(), dtype=torch.float32)
    flat_y = torch.as_tensor(y_grid.ravel(), dtype=torch.float32)
    values = []
    for start in range(0, flat_x.numel(), batch):
        stop = min(start + batch, flat_x.numel())
        n = stop - start
        state_time = torch.stack(
            (
                flat_x[start:stop],
                flat_y[start:stop],
                torch.full((n,), psi),
                torch.full((n,), q_e),
                torch.full((n,), q_p),
                torch.full((n,), tau),
            ),
            dim=1,
        ).to(device)
        values.append(model(state_time).squeeze(1).cpu())
    return torch.cat(values).numpy().reshape(x_grid.shape)


def plot_history(checkpoint, output):
    history = checkpoint["history"]
    steps = np.asarray([row["step"] for row in history])
    mean = np.asarray([row["vi_mean"] for row in history])
    p95 = np.asarray([row["vi_p95"] for row in history])
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.plot(steps, mean, label="mean |VI residual|", linewidth=2)
    ax.plot(steps, p95, label="95th percentile |VI residual|", linewidth=2)
    ax.set(xlabel="training step", ylabel="residual", title="Five-state DeepReach training diagnostic")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_slices(model, output, tau, device, resolution):
    headings = [-135, -90, -45, 0, 45, 90, 135]
    rate_pairs = [(0.0, 0.0), (-0.5, 0.5), (0.5, -0.5)]
    x = np.linspace(-1.5, 4.0, resolution)
    y = np.linspace(-2.5, 2.5, resolution)
    xx, yy = np.meshgrid(x, y)
    fig, axes = plt.subplots(3, 7, figsize=(20, 8.2), sharex=True, sharey=True, constrained_layout=True)
    max_rate = NOMOTO_K_PER_S * RUDDER_MAX_DEG
    circle = plt.Circle((0, 0), BETA, fill=False, color="0.5", linestyle=":", linewidth=1)
    for row, (q_e, q_p) in enumerate(rate_pairs):
        for col, degrees in enumerate(headings):
            ax = axes[row, col]
            value = evaluate_slice(model, xx, yy, math.radians(degrees), q_e, q_p, tau, device)
            if value.min() <= 0 <= value.max():
                ax.contour(xx, yy, value, levels=[0], colors=["#d62728"], linewidths=2)
            ax.add_patch(plt.Circle(circle.center, circle.radius, fill=False, color="0.5", linestyle=":", linewidth=1))
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.2)
            if row == 0:
                ax.set_title(f"$\\psi={degrees}^\\circ$")
            if col == 0:
                ax.set_ylabel(
                    f"$y/R$\n$q_e={q_e:+.1f}, q_p={q_p:+.1f}$\n"
                    f"({q_e*max_rate:+.2f}, {q_p*max_rate:+.2f}) deg/s"
                )
            if row == 2:
                ax.set_xlabel("$x/R$")
    fig.suptitle(
        f"Preliminary five-state KCS DeepReach zero level set, $\\tau={tau:g}$\n"
        "red: learned boundary; dotted circle: collision target",
        fontsize=14,
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tau", type=float, default=HORIZON)
    parser.add_argument("--resolution", type=int, default=220)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    out = args.out or args.checkpoint.parent
    out.mkdir(parents=True, exist_ok=True)
    model, checkpoint = load_checkpoint(args.checkpoint, args.device)
    plot_history(checkpoint, out / "training_history.png")
    plot_slices(model, out / "zero_level_slices.png", args.tau, args.device, args.resolution)
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "step": checkpoint["step"],
        "last_history": checkpoint["history"][-1],
        "tau": args.tau,
        "slice_rate_pairs": [[0.0, 0.0], [-0.5, 0.5], [0.5, -0.5]],
        "physical_max_yaw_rate_deg_s": NOMOTO_K_PER_S * RUDDER_MAX_DEG,
    }
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
