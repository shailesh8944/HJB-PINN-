"""Plot capturable areas together with fixed evader/pursuer headings."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from evaluate import barrier  # noqa: E402
from kcs_problem import HORIZON, STATE_HI, STATE_LO  # noqa: E402
from model import DeepReachReferenceValue  # noqa: E402


def closed_barrier_polygon(theta):
    """Join the two Merz branches and active capture-circle arc."""
    raw = barrier(theta)
    separators = np.where(np.isnan(raw[:, 0]))[0]
    segments = []
    for segment in np.split(raw, separators):
        segment = segment[np.isfinite(segment).all(axis=1)]
        if len(segment):
            segments.append(segment)
    right, left, circle = segments
    return np.vstack((right, circle[::-1], left[::-1]))


def add_heading_inset(ax, theta):
    """Add heading arrows without assigning a particular (x,y) state."""
    inset = ax.inset_axes([0.055, 0.70, 0.27, 0.24])
    inset.set_xlim(-0.15, 1.05); inset.set_ylim(-0.8, 0.8)
    inset.annotate("", (0.92, 0), (0, 0),
                   arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#1f77b4"))
    d = np.array([np.cos(theta), np.sin(theta)])
    inset.annotate("", 0.75*d, (0, 0),
                   arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#d62728"))
    inset.text(0.92, -0.18, "E", color="#1f77b4", ha="center", fontsize=7, weight="bold")
    inset.text(*(0.86*d), "P", color="#d62728", ha="center", va="center", fontsize=7, weight="bold")
    inset.axis("off")


def main():
    checkpoint_path = HERE / "results" / "validated_3state" / "seed0_step100000.pt"
    output = HERE / "results" / "validated_3state" / "capturability_with_headings.png"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = DeepReachReferenceValue()
    model.load_state_dict(checkpoint["net"])
    model.eval()

    xs = np.linspace(STATE_LO[0], STATE_HI[0], 321)
    ys = np.linspace(STATE_LO[1], STATE_HI[1], 321)
    xx, yy = np.meshgrid(xs, ys)
    angles = np.deg2rad([-135, -90, -45, 0, 45, 90, 135])

    fig, axes = plt.subplots(1, 7, figsize=(20, 4.2), sharex=True, sharey=True, constrained_layout=True)
    for ax, theta in zip(axes, angles):
        polygon = closed_barrier_polygon(float(theta))
        ax.fill(polygon[:, 0], polygon[:, 1], color="#f7a6a6", alpha=0.58, zorder=1)

        states = torch.tensor(
            np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, theta))),
            dtype=torch.float32,
        )
        with torch.no_grad():
            values = model(
                torch.cat((states, torch.full((len(states), 1), HORIZON)), dim=1)
            ).numpy().reshape(xx.shape)
        ax.contour(xx, yy, values, levels=[0], colors=["#d62728"], linewidths=2.0, zorder=3)
        analytical = barrier(float(theta))
        ax.plot(analytical[:, 0], analytical[:, 1], "k--", lw=1.5, zorder=4)

        ax.scatter([0], [0], color="#1f77b4", s=25, zorder=5)
        ax.text(0.08, 0.08, "E", color="#1f77b4", fontsize=8, weight="bold", zorder=5)
        add_heading_inset(ax, float(theta))
        ax.set_title(rf"$\theta={np.rad2deg(theta):.0f}^\circ$", fontsize=12)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-0.75, 3.15); ax.set_ylim(-1.25, 1.25)
        ax.grid(alpha=0.20)
        ax.set_xlabel("$x/R$")

    axes[0].set_ylabel("$y/R$")
    legend = [
        Patch(facecolor="#f7a6a6", alpha=0.58, label="Analytical capturable area ($V\\leq0$)"),
        Line2D([0], [0], color="black", ls="--", lw=1.5, label="Analytical Merz boundary"),
        Line2D([0], [0], color="#d62728", lw=2, label="DeepReach $V=0$ boundary"),
        Line2D([0], [0], color="#1f77b4", lw=2, label="Evader heading E"),
        Line2D([0], [0], color="#d62728", lw=2, label="Pursuer heading P"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "KCS capturability at horizon 2.5 in the evader-fixed frame\n"
        "Shaded states are pursuer positions from which capture can be forced; inset arrows show fixed headings",
        fontsize=14,
    )
    fig.savefig(output, dpi=220, bbox_inches="tight")
    print(output)


if __name__ == "__main__":
    main()
