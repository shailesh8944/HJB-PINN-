"""Training-history figures for the write-up.

(1) curriculum: VI-residual and horizon vs cumulative training step across the
    whole warm-started curriculum (1s -> 2s -> ... -> 10s -> all-orient -> sharpen).
    Shows how the horizon is grown in stages while the HJI-VI residual is driven
    back down after every expansion.
(2) sharpening: loss decomposition of the final boundary-sharpening run (total,
    HJI-VI residual, false-safe penalty, false-danger penalty) for both seeds.

usage: python3 plot_training.py
"""
import json
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "output/nocoriolis_recheck"
OUT = os.path.join(BASE, "figures")
os.makedirs(OUT, exist_ok=True)

# (stage dir, label, horizon) in curriculum order, traced via warm-start links.
CHAIN = [
    ("step16_1s_floorfix", "1s", 1.0, 18000),
    ("step17_2s_floorfix", "2s", 2.0, 30000),
    ("step18_2s_headon_hold", "2s hold", 2.0, 10000),
    ("step19_3s_floorfix", "3s", 3.0, 30000),
    ("step20_3s_headon_hold", "3s hold", 3.0, 10000),
    ("step21_3s_uniform_hold", "3s unif", 3.0, 10000),
    ("step22_3s_balanced_hold", "3s bal", 3.0, 10000),
    ("step26_4s_headon05_carrylr", "4s", 4.0, 30000),
    ("step27_5s_headon05_carrylr", "5s", 5.0, 30000),
    ("step28_6s_headon05_carrylr", "6s", 6.0, 30000),
    ("step29b_7s_lr3e6", "7s", 7.0, 30000),
    ("step30_8s_lr3e6", "8s", 8.0, 30000),
    ("step31_9s_lr3e6", "9s", 9.0, 30000),
    ("step32_10s_lr3e6", "10s", 10.0, 30000),
    ("step33_10s_allorient", "10s all-orient", 10.0, 30000),
    ("step34_10s_sharpen", "10s sharpen", 10.0, 30000),
]


def load_history(stage_dir, steps, seed=0):
    ckpt = os.path.join(BASE, stage_dir, f"seed{seed}_exact_boundary",
                        f"joint_{steps:05d}.pt")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    return ck["history"]


def plot_curriculum():
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax2 = ax.twinx()
    offset = 0
    boundaries = []
    for stage_dir, label, horizon, steps in CHAIN:
        try:
            h = load_history(stage_dir, steps)
        except FileNotFoundError:
            continue
        st = np.array([e["step"] for e in h]) + offset
        vi = np.array([e["vi"] for e in h])
        ax.plot(st, vi, lw=1.1, color="tab:blue")
        ax2.plot([st[0], st[-1]], [horizon, horizon], lw=6, alpha=.18,
                 color="tab:orange", solid_capstyle="butt")
        boundaries.append((offset, label))
        offset = st[-1]
    for x, label in boundaries:
        ax.axvline(x, color="0.8", lw=.7, zorder=0)
        ax.text(x, ax.get_ylim()[1] * .96, label, rotation=90, va="top",
                ha="right", fontsize=7.5, color="0.35")
    ax.axhline(0.05, color="tab:red", ls="--", lw=1, label="VI accept limit 0.05")
    ax.set_yscale("log")
    ax.set_xlabel("cumulative training step (warm-started stages)")
    ax.set_ylabel("mean |HJI-VI residual|  (log)", color="tab:blue")
    ax2.set_ylabel("horizon H [s]", color="tab:orange")
    ax2.set_ylim(0, 11)
    ax.set_title("Curriculum training: horizon grown 1s->10s in warm-started stages;\n"
                 "HJI-VI residual driven back below the acceptance limit after each expansion")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    p = os.path.join(OUT, "training_curriculum.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    print("saved", p)


def plot_sharpening():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for seed, ax in zip((0, 1), axes):
        h = load_history("step34_10s_sharpen", 30000, seed=seed)
        st = np.array([e["step"] for e in h])
        for key, lab, col in [("loss", "total loss", "k"),
                              ("vi", "HJI-VI residual", "tab:blue"),
                              ("capture_false_safe", "false-safe penalty", "tab:red"),
                              ("capture_false_danger", "false-danger penalty", "tab:green")]:
            y = np.array([e.get(key, 0.0) for e in h])
            ax.plot(st, np.clip(y, 1e-5, None), lw=1.2, label=lab, color=col)
        ax.axhline(0.05, color="0.5", ls="--", lw=.8)
        ax.set_yscale("log")
        ax.set_xlabel("training step")
        ax.set_title(f"seed {seed}")
        ax.grid(alpha=.25, which="both")
    axes[0].set_ylabel("loss component (log)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Boundary-sharpening run (step34): false-safe penalty collapses to ~0 "
                 "while the HJI-VI residual stays under the 0.05 limit", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(OUT, "step34_sharpening_loss.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    plot_curriculum()
    plot_sharpening()
