"""Report the network's predicted head-on {V<=0} extent along the +X axis and
compare it against the realised closed-loop capture radius from the labels.

The false-safe band is (realised capture radius) - (network {V<=0} radius): the
distance over which the value predicts SAFE but the pursuer actually captures.
Sharpening should shrink this toward zero (network boundary moving out to ~3.6m).

usage: python3 measure_boundary.py [checkpoint.pt]
"""
import sys
import math

import torch

from config import R_COLLIDE
from controlled_tests import load_model, value

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_CKPT = ("output/nocoriolis_recheck/step33_10s_allorient/"
                "seed0_exact_boundary/joint_30000.pt")


def headon_axis_values(model, horizon, xmax=6.0, n=1200, speed=0.8):
    """V(z,-horizon) along +X for the head-on slice (psi_rel=pi, surge 0.8)."""
    xs = torch.linspace(0.02, xmax, n, device=DEVICE)
    z = torch.zeros(n, 9, device=DEVICE)
    z[:, 0] = xs
    z[:, 2] = math.pi
    z[:, 3] = z[:, 5] = speed
    with torch.no_grad():
        V = value(model, z, horizon)
    return xs, V


def outer_zero_crossing(xs, V):
    """Largest radius where V<=0 (outer edge of the head-on capture set)."""
    danger = V <= 0
    if not danger.any():
        return 0.0
    return float(xs[danger].max())


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CKPT
    model, ck = load_model(ckpt, DEVICE)
    horizon = float(ck["horizon"])
    xs, V = headon_axis_values(model, horizon)
    edge = outer_zero_crossing(xs, V)
    print(f"checkpoint: {ckpt}")
    print(f"horizon={horizon:.0f}s  head-on network {{V<=0}} outer radius = {edge:.2f} m")
    print(f"realised closed-loop capture radius (labels) ~ 3.68 m")
    print(f"=> false-safe band ~ {max(0.0, 3.68 - edge):.2f} m")
    # a few sample values around the realised boundary
    for r in [2.0, 2.4, 2.8, 3.2, 3.6]:
        i = int((r - 0.02) / (6.0 - 0.02) * (len(xs) - 1))
        print(f"  V(X={r:.1f}) = {float(V[i]):+.3f}  ({'danger' if V[i] <= 0 else 'safe'})")


if __name__ == "__main__":
    main()
