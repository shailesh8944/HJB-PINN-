"""Generate rollout-based capture labels to sharpen the value's zero level set.

For a grid/sample of relative initial states we play the learned closed-loop game
(both controls read off the value gradient at the shrinking remaining time) and
record the realised minimum separation.  A state is DANGER if it collides
(min_sep<=R) and SAFE if it clearly clears (min_sep>=R+buffer).  The training
loss then pushes V(z,horizon)<=0 on danger states and >=0 on clear states, i.e.
it drags the predicted {V=0} boundary onto the realised capture separatrix,
attacking the false-safe band that the HJI-VI residual alone leaves behind.

The learned closed-loop boundary was verified (best_response_evader.py) to match
the best-response-evader boundary, so these cheap labels are as trustworthy as
the expensive CEM ones.

usage: python3 build_capture_labels.py [checkpoint.pt] [out.pt] [n]
"""
import sys
import math

import torch

from config import R_COLLIDE, M11, M22, M23, DELTA
from controlled_tests import load_model
from vessel_dynamics import optimal_controls
from value_network import value_and_grads
from best_response_evader import rel_state_batched, deriv_batched

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_CKPT = ("output/nocoriolis_recheck/step33_10s_allorient/"
                "seed0_exact_boundary/joint_30000.pt")


def sample_initial(n, gen):
    """Relative initial states across all headings: evader placed at radius in
    [1.05, 6] m and arbitrary bearing, both surge 0.8, other velocities zero."""
    radius = 1.05 + 4.95 * torch.rand(n, device=DEVICE, generator=gen)
    bearing = math.pi * (2 * torch.rand(n, device=DEVICE, generator=gen) - 1)
    heading = math.pi * (2 * torch.rand(n, device=DEVICE, generator=gen) - 1)
    z0 = torch.zeros(n, 9, device=DEVICE)
    z0[:, 0], z0[:, 1] = radius * bearing.cos(), radius * bearing.sin()
    z0[:, 2] = heading
    z0[:, 3] = z0[:, 5] = 0.8
    return z0


def abs_from_rel(z0):
    """Absolute pursuer (origin, heading 0) and evader states realising z0."""
    K = z0.shape[0]
    pur = torch.zeros(K, 6, device=DEVICE)
    pur[:, 3], pur[:, 4], pur[:, 5] = z0[:, 5], z0[:, 6], z0[:, 8]   # ui,vi,ri
    eva = torch.zeros(K, 6, device=DEVICE)
    eva[:, 0], eva[:, 1] = z0[:, 0], z0[:, 1]                        # X,Y (psi_i=0)
    eva[:, 2] = z0[:, 2]                                             # psi_rel
    eva[:, 3], eva[:, 4], eva[:, 5] = z0[:, 3], z0[:, 4], z0[:, 7]   # ue,ve,re
    return pur, eva


def realised_min_sep(model, horizon, z0, dt=0.05):
    pur, eva = abs_from_rel(z0)
    K = z0.shape[0]
    min_sep = torch.sqrt(z0[:, 0]**2 + z0[:, 1]**2 + 1e-12)
    steps = int(round(horizon / dt))
    for k in range(steps):
        z = rel_state_batched(pur, eva)
        t_in = torch.full((K,), -(horizon - k * dt), device=DEVICE)
        _, _, gradV = value_and_grads(model, z, t_in)
        ti, te = optimal_controls(gradV.detach())
        pur = (pur + dt * deriv_batched(pur, ti[:, 0], ti[:, 1])).detach()
        eva = (eva + dt * deriv_batched(eva, te[:, 0], te[:, 1])).detach()
        sep = torch.sqrt((eva[:, 0] - pur[:, 0])**2 + (eva[:, 1] - pur[:, 1])**2 + 1e-12)
        min_sep = torch.minimum(min_sep, sep)
    return min_sep


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CKPT
    out = sys.argv[2] if len(sys.argv) > 2 else \
        "output/nocoriolis_recheck/capture_labels_step33.pt"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 60000
    model, ck = load_model(ckpt, DEVICE)
    horizon = float(ck["horizon"])
    gen = torch.Generator(device=DEVICE).manual_seed(20260924)
    z0 = sample_initial(n, gen)
    ms = torch.cat([realised_min_sep(model, horizon, z0[i:i+8192])
                    for i in range(0, n, 8192)])
    danger = ms <= R_COLLIDE
    torch.save(dict(z0=z0.cpu(), min_sep=ms.cpu(), horizon=horizon,
                    source=ckpt), out)
    print(f"labels: {n} states  danger_frac={float(danger.float().mean()):.3f}  -> {out}")
    # sanity: head-on axis boundary from these labels
    hx = z0[:, 1].abs() < 0.15
    ax = z0[hx]; ams = ms[hx]
    onaxis = (ax[:, 2].abs() > math.pi - 0.15)          # heading ~pi (head-on)
    xr = torch.sqrt(ax[onaxis, 0]**2 + ax[onaxis, 1]**2)
    caught = ams[onaxis] <= R_COLLIDE
    if caught.any():
        print(f"head-on: max caught radius={float(xr[caught].max()):.2f} m, "
              f"min escaped radius={float(xr[~caught].min()) if (~caught).any() else float('nan'):.2f} m")


if __name__ == "__main__":
    main()
