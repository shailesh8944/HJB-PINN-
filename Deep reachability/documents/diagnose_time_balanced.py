"""Empirical check: does dividing the obstacle branch by tau (time_balanced
residual) systematically shrink it relative to the HJI branch as tau grows,
and does that correlate with the horizon-scaling collapse seen in
output/nocoriolis_recheck/step23_4s?

Read-only diagnostic. Loads existing checkpoints; trains nothing.
"""
import torch

from controlled_tests import load_model, sample
from value_network import value_and_grads
from vessel_dynamics import game_hamiltonian, terminal

device = "cpu"
torch.set_num_threads(4)

CKPTS = [
    ("start (horizon=3.0, healthy)", "output/nocoriolis_recheck/step23_4s/seed0_exact_boundary/joint_00000.pt"),
    ("step50 (horizon~3.003)", "output/nocoriolis_recheck/step23_4s/seed0_exact_boundary/joint_00050.pt"),
    ("step7500 (horizon~3.5)", "output/nocoriolis_recheck/step23_4s/seed0_exact_boundary/joint_07500.pt"),
    ("step15000 (horizon~4.0, collapsed)", "output/nocoriolis_recheck/step23_4s/seed0_exact_boundary/joint_15000.pt"),
]

gen = torch.Generator(device=device).manual_seed(12345)
n = 40000
z = sample(n, device, gen)

tau_bins = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5),
            (2.5, 3.0), (3.0, 3.5), (3.5, 4.0)]

for label, path in CKPTS:
    model, ck = load_model(path, device)
    horizon = ck["horizon"]
    print(f"\n=== {label} | checkpoint horizon={horizon:.4f} ===")
    tau = horizon * torch.rand(n, generator=gen)
    t = -tau
    v, dt, grad = value_and_grads(model, z, t)
    with torch.no_grad():
        H = game_hamiltonian(z, grad)
        A = dt + H                      # HJI branch
        raw_gap = terminal(z) - v       # ell - V, unscaled obstacle branch
        N = model.net(torch.cat([z, t[:, None]], 1)).squeeze(1)  # correction = raw_gap/tau exactly

        # sanity-check the exact algebraic identity N == raw_gap/tau for tau>0
        identity_err = (N - raw_gap / tau.clamp_min(1e-6)).abs()
        print(f"  identity check |N-(ell-V)/tau| max over tau>0.01: "
              f"{identity_err[tau > 0.01].max().item():.3e} (should be ~0, confirms algebra)")

        residual_tb = torch.minimum(A, N)
        residual_orig = torch.minimum(A, raw_gap)
        picks_N = (N < A)

        print(f"  {'tau range':>12} | {'mean|A|':>9} | {'mean|raw_gap|':>13} | "
              f"{'mean|N|':>9} | {'N wins %':>8} | {'mean|resid_tb|':>14} | {'mean|resid_orig|':>16}")
        for lo, hi in tau_bins:
            if hi > horizon + 1e-6:
                continue
            mask = (tau >= lo) & (tau < hi)
            if mask.sum() < 10:
                continue
            print(f"  [{lo:4.1f},{hi:4.1f}) | {A[mask].abs().mean().item():9.4f} | "
                  f"{raw_gap[mask].abs().mean().item():13.4f} | "
                  f"{N[mask].abs().mean().item():9.4f} | "
                  f"{100*picks_N[mask].float().mean().item():7.2f}% | "
                  f"{residual_tb[mask].abs().mean().item():14.4f} | "
                  f"{residual_orig[mask].abs().mean().item():16.4f}")
