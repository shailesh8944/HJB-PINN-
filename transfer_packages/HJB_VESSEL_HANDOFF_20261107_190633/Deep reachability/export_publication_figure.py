"""Export the reduced-model Merz comparison at publication resolution."""

from pathlib import Path
import argparse
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, "/mnt/newvolume/HJB-PINN1/asv3_state")
sys.path.insert(0, "/home/dcf/deepreach-experiments")

from evaluate import barrier
from train_exactbc_v2 import DeepReachPeriodicValue
from validate_baseline import (
    HORIZON,
    REFERENCE_STATE_HI,
    REFERENCE_STATE_LO,
    predict,
)


ROOT = Path(__file__).parent
CHECKPOINT = Path("/home/dcf/deepreach-experiments/exactbc_v2_200k_seed0/seed0_step200000.pt")
OUT = ROOT / "figures"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--prefix", default="merz_3state_publication")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = DeepReachPeriodicValue()
    model.load_state_dict(checkpoint["net"])
    model.to(device).eval()

    grid_n = 501
    xs = np.linspace(REFERENCE_STATE_LO[0], REFERENCE_STATE_HI[0], grid_n)
    ys = np.linspace(REFERENCE_STATE_LO[1], REFERENCE_STATE_HI[1], grid_n)
    X, Y = np.meshgrid(xs, ys)
    headings = np.arange(-165, 166, 15)

    fig, axes = plt.subplots(5, 5, figsize=(15, 15), sharex=True, sharey=True)
    for ax, degrees in zip(axes.flat, headings):
        theta = math.radians(float(degrees))
        states = np.column_stack(
            (X.ravel(), Y.ravel(), np.full(X.size, theta))
        ).astype("float32")
        values = predict(model, states, HORIZON, device).reshape(X.shape)
        ax.contour(X, Y, values, levels=[0], colors=["#d62728"], linewidths=1.35)
        analytical = barrier(theta)
        ax.plot(analytical[:, 0], analytical[:, 1], "k--", linewidth=1.15)
        ax.set_title(f"{degrees}{chr(176)}", fontsize=10, pad=5)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2, linewidth=0.6)

    for ax in list(axes.flat)[len(headings):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("$y/R$")
    for ax in axes[-1, :3]:
        ax.set_xlabel("$x/R$")
    fig.suptitle(
        "10 s ASV validation: analytical Merz (black dashed), PINN (red)",
        fontsize=15,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98], pad=1.0, w_pad=0.8, h_pad=1.0)

    fig.savefig(OUT / f"{args.prefix}.pdf", bbox_inches="tight")
    fig.savefig(
        OUT / f"{args.prefix}.png",
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )
    if args.prefix == "merz_3state_publication":
        fig.savefig(OUT / "merz_3state.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
