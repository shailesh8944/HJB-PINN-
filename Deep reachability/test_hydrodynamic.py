import math
import torch

from config import STATE_LO, STATE_HI
from hydrodynamics import nu_dot0


def test_hydrodynamics(n_random=100_000, seed=42):
    torch.manual_seed(seed)

    print("=" * 60)
    print("HYDRODYNAMICS SANITY TEST")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Verify equilibrium at zero velocity
    # ---------------------------------------------------------
    zero = torch.tensor([0.0])

    du0, dv0, dr0 = nu_dot0(zero, zero, zero)

    print("\n1. ZERO-VELOCITY TEST")
    print(f"du = {du0.item():.6e}")
    print(f"dv = {dv0.item():.6e}")
    print(f"dr = {dr0.item():.6e}")

    zero_ok = torch.allclose(
        torch.stack([du0, dv0, dr0]),
        torch.zeros(3, 1),
        atol=1e-10
    )

    print("PASS" if zero_ok else "FAIL")

    # ---------------------------------------------------------
    # 2. Extract velocity bounds from the HJI state bounds
    #
    # z = [X, Y, psi, ue, ve, ui, vi, re, ri]
    #
    # Both vessels use the same hydrodynamic model, so use the
    # combined min/max velocity ranges.
    # ---------------------------------------------------------
    u_min = min(STATE_LO[3], STATE_LO[5])
    u_max = max(STATE_HI[3], STATE_HI[5])

    v_min = min(STATE_LO[4], STATE_LO[6])
    v_max = max(STATE_HI[4], STATE_HI[6])

    r_min = min(STATE_LO[7], STATE_LO[8])
    r_max = max(STATE_HI[7], STATE_HI[8])

    print("\n2. TRAINING-DOMAIN VELOCITY BOUNDS")
    print(f"u: [{u_min}, {u_max}] m/s")
    print(f"v: [{v_min}, {v_max}] m/s")
    print(f"r: [{r_min}, {r_max}] rad/s")

    # ---------------------------------------------------------
    # 3. Randomly sample the full hydrodynamic training domain
    # ---------------------------------------------------------
    u = u_min + (u_max - u_min) * torch.rand(n_random)
    v = v_min + (v_max - v_min) * torch.rand(n_random)
    r = r_min + (r_max - r_min) * torch.rand(n_random)

    du, dv, dr = nu_dot0(u, v, r)

    # ---------------------------------------------------------
    # 4. Check NaN / Inf
    # ---------------------------------------------------------
    finite = (
        torch.isfinite(du)
        & torch.isfinite(dv)
        & torch.isfinite(dr)
    )

    bad = ~finite
    n_bad = bad.sum().item()

    print("\n3. FINITE-VALUE TEST")

    if n_bad == 0:
        print(f"PASS: all {n_random:,} samples are finite.")
    else:
        print(f"FAIL: {n_bad} non-finite samples found.")

        idx = torch.where(bad)[0][:10]

        for i in idx:
            print(
                f"u={u[i].item(): .4f}, "
                f"v={v[i].item(): .4f}, "
                f"r={r[i].item(): .4f} -> "
                f"du={du[i].item()}, "
                f"dv={dv[i].item()}, "
                f"dr={dr[i].item()}"
            )

    # ---------------------------------------------------------
    # 5. Maximum component accelerations
    # ---------------------------------------------------------
    print("\n4. MAXIMUM COMPONENT ACCELERATIONS")

    for name, acceleration in [
        ("du", du),
        ("dv", dv),
        ("dr", dr),
    ]:
        idx = torch.argmax(torch.abs(acceleration))

        print(
            f"{name}: max |{name}| = "
            f"{abs(acceleration[idx].item()):.6f}"
        )

        print(
            f"    at u={u[idx].item():.4f}, "
            f"v={v[idx].item():.4f}, "
            f"r={r[idx].item():.4f}"
        )

        print(
            f"    signed value = "
            f"{acceleration[idx].item():.6f}"
        )

    # ---------------------------------------------------------
    # 6. Total acceleration magnitude
    #
    # Note:
    # du,dv have units m/s² while dr has units rad/s².
    # This norm is mainly a numerical diagnostic.
    # ---------------------------------------------------------
    acc_norm = torch.sqrt(
        du**2 + dv**2 + dr**2
    )

    idx = torch.argmax(acc_norm)

    print("\n5. LARGEST COMBINED NUMERICAL ACCELERATION")

    print(f"|a| = {acc_norm[idx].item():.6f}")

    print(
        f"at u={u[idx].item():.4f}, "
        f"v={v[idx].item():.4f}, "
        f"r={r[idx].item():.4f}"
    )

    print(
        f"du={du[idx].item():.6f}, "
        f"dv={dv[idx].item():.6f}, "
        f"dr={dr[idx].item():.6f}"
    )

    # ---------------------------------------------------------
    # 7. Simple instability check:
    #
    # For uncontrolled motion, velocity-energy proxy
    #
    #       u*du + v*dv + r*dr
    #
    # > 0 means the acceleration is locally increasing this
    # simple velocity norm.
    #
    # This is only a diagnostic because the physical kinetic
    # energy should strictly use the mass matrix.
    # ---------------------------------------------------------
    growth = u * du + v * dv + r * dr

    growing = growth > 1e-8
    n_growing = growing.sum().item()

    print("\n6. LOCAL GROWTH / INSTABILITY SCREEN")

    print(
        f"{n_growing:,} / {n_random:,} "
        f"({100*n_growing/n_random:.3f}%) samples "
        "have u*du + v*dv + r*dr > 0."
    )

    if n_growing:
        idx = torch.argmax(growth)

        print("\nWorst growth case:")

        print(
            f"u={u[idx].item():.4f}, "
            f"v={v[idx].item():.4f}, "
            f"r={r[idx].item():.4f}"
        )

        print(
            f"du={du[idx].item():.6f}, "
            f"dv={dv[idx].item():.6f}, "
            f"dr={dr[idx].item():.6f}"
        )

        print(
            f"growth measure = "
            f"{growth[idx].item():.6f}"
        )

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    test_hydrodynamics()