import torch

from config import (
    STATE_LO,
    STATE_HI,
    M11,
    M22,
    M33,
    M23,
    M32,
)

from hydrodynamics import nu_dot0


def kinetic_energy_rate(u, v, r, du, dv, dr):
    """
    Compute:

        dE/dt = nu^T M nu_dot

    where:

        nu = [u, v, r]^T

    and the effective mass matrix is:

        [ M11   0     0   ]
        [  0   M22   M23  ]
        [  0   M32   M33  ]
    """

    momentum_u = M11 * du

    momentum_v = (
        M22 * dv
        + M23 * dr
    )

    momentum_r = (
        M32 * dv
        + M33 * dr
    )

    edot = (
        u * momentum_u
        + v * momentum_v
        + r * momentum_r
    )

    return edot


def random_domain_test(
    n_random=100_000,
    seed=42,
):

    print("\n" + "=" * 70)
    print("RANDOM FULL-DOMAIN HYDRODYNAMICS TEST")
    print("=" * 70)

    torch.manual_seed(seed)

    # ---------------------------------------------------------
    # Velocity bounds
    #
    # State:
    # [X, Y, psi, ue, ve, ui, vi, re, ri]
    # ---------------------------------------------------------

    u_min = min(
        STATE_LO[3],
        STATE_LO[5],
    )

    u_max = max(
        STATE_HI[3],
        STATE_HI[5],
    )

    v_min = min(
        STATE_LO[4],
        STATE_LO[6],
    )

    v_max = max(
        STATE_HI[4],
        STATE_HI[6],
    )

    r_min = min(
        STATE_LO[7],
        STATE_LO[8],
    )

    r_max = max(
        STATE_HI[7],
        STATE_HI[8],
    )

    print("\nTraining-domain velocity bounds:")

    print(
        f"u: [{u_min:.3f}, {u_max:.3f}] m/s"
    )

    print(
        f"v: [{v_min:.3f}, {v_max:.3f}] m/s"
    )

    print(
        f"r: [{r_min:.3f}, {r_max:.3f}] rad/s"
    )

    # ---------------------------------------------------------
    # 1. Zero-velocity test
    # ---------------------------------------------------------

    zero = torch.tensor([0.0])

    du0, dv0, dr0 = nu_dot0(
        zero,
        zero,
        zero,
    )

    print("\n1. ZERO-VELOCITY TEST")

    print(
        f"du = {du0.item():.6e}"
    )

    print(
        f"dv = {dv0.item():.6e}"
    )

    print(
        f"dr = {dr0.item():.6e}"
    )

    zero_result = torch.stack([
        du0,
        dv0,
        dr0,
    ])

    zero_ok = torch.allclose(
        zero_result,
        torch.zeros_like(zero_result),
        atol=1e-10,
    )

    if zero_ok:
        print("PASS")
    else:
        print("FAIL")

    # ---------------------------------------------------------
    # 2. Generate random domain samples
    # ---------------------------------------------------------

    u = (
        u_min
        + (u_max - u_min)
        * torch.rand(n_random)
    )

    v = (
        v_min
        + (v_max - v_min)
        * torch.rand(n_random)
    )

    r = (
        r_min
        + (r_max - r_min)
        * torch.rand(n_random)
    )

    du, dv, dr = nu_dot0(
        u,
        v,
        r,
    )

    # ---------------------------------------------------------
    # 3. NaN / Inf check
    # ---------------------------------------------------------

    finite = (
        torch.isfinite(du)
        & torch.isfinite(dv)
        & torch.isfinite(dr)
    )

    bad = ~finite

    n_bad = bad.sum().item()

    print("\n2. FINITE-VALUE TEST")

    if n_bad == 0:

        print(
            f"PASS: all {n_random:,} "
            "samples are finite."
        )

    else:

        print(
            f"FAIL: {n_bad:,} "
            "non-finite samples found."
        )

        indices = torch.where(bad)[0][:10]

        for idx in indices:

            print(
                f"u={u[idx].item():.6f}, "
                f"v={v[idx].item():.6f}, "
                f"r={r[idx].item():.6f}, "
                f"du={du[idx].item()}, "
                f"dv={dv[idx].item()}, "
                f"dr={dr[idx].item()}"
            )

    # ---------------------------------------------------------
    # 4. Maximum acceleration components
    # ---------------------------------------------------------

    print(
        "\n3. MAXIMUM COMPONENT ACCELERATIONS"
    )

    for name, acceleration in [
        ("du", du),
        ("dv", dv),
        ("dr", dr),
    ]:

        idx = torch.argmax(
            torch.abs(acceleration)
        )

        print(
            f"\n{name}:"
        )

        print(
            f"max |{name}| = "
            f"{abs(acceleration[idx].item()):.6f}"
        )

        print(
            f"at "
            f"u={u[idx].item():.6f}, "
            f"v={v[idx].item():.6f}, "
            f"r={r[idx].item():.6f}"
        )

        print(
            f"signed value = "
            f"{acceleration[idx].item():.6f}"
        )

    # ---------------------------------------------------------
    # 5. Kinetic energy rate
    # ---------------------------------------------------------

    edot = kinetic_energy_rate(
        u,
        v,
        r,
        du,
        dv,
        dr,
    )

    positive = edot > 1e-8

    n_positive = positive.sum().item()

    print(
        "\n4. KINETIC ENERGY DISSIPATION TEST"
    )

    print(
        f"Positive dE/dt cases: "
        f"{n_positive:,} / {n_random:,} "
        f"({100*n_positive/n_random:.4f}%)"
    )

    print(
        f"Minimum dE/dt = "
        f"{edot.min().item():.6f}"
    )

    print(
        f"Maximum dE/dt = "
        f"{edot.max().item():.6f}"
    )

    if n_positive > 0:

        idx = torch.argmax(edot)

        print(
            "\nWorst positive-energy case:"
        )

        print(
            f"u={u[idx].item():.6f}, "
            f"v={v[idx].item():.6f}, "
            f"r={r[idx].item():.6f}"
        )

        print(
            f"du={du[idx].item():.6f}, "
            f"dv={dv[idx].item():.6f}, "
            f"dr={dr[idx].item():.6f}"
        )

        print(
            f"dE/dt = "
            f"{edot[idx].item():.6f}"
        )

    # ---------------------------------------------------------
    # 6. Positive energy region
    # ---------------------------------------------------------

    if positive.any():

        up = u[positive]
        vp = v[positive]
        rp = r[positive]
        ep = edot[positive]

        print(
            "\n5. POSITIVE-ENERGY REGION"
        )

        print(
            f"u range: "
            f"[{up.min().item():.4f}, "
            f"{up.max().item():.4f}]"
        )

        print(
            f"v range: "
            f"[{vp.min().item():.4f}, "
            f"{vp.max().item():.4f}]"
        )

        print(
            f"r range: "
            f"[{rp.min().item():.4f}, "
            f"{rp.max().item():.4f}]"
        )

        print(
            f"Mean positive dE/dt = "
            f"{ep.mean().item():.6f}"
        )

        print(
            f"95th percentile positive dE/dt = "
            f"{torch.quantile(ep, 0.95).item():.6f}"
        )

    # ---------------------------------------------------------
    # 7. Forward vs reverse surge
    # ---------------------------------------------------------

    print(
        "\n6. FORWARD / REVERSE SURGE ANALYSIS"
    )

    masks = [
        (
            "Forward surge u >= 0",
            u >= 0,
        ),
        (
            "Reverse surge u < 0",
            u < 0,
        ),
    ]

    for name, mask in masks:

        total = mask.sum().item()

        positive_here = (
            positive & mask
        ).sum().item()

        percentage = (
            100
            * positive_here
            / max(total, 1)
        )

        print(
            f"{name}: "
            f"{positive_here:,}/{total:,} "
            f"({percentage:.4f}%)"
        )

    # ---------------------------------------------------------
    # 8. Yaw-acceleration threshold check
    # ---------------------------------------------------------

    print(
        "\n7. YAW ACCELERATION THRESHOLD CHECK"
    )

    abs_dr = torch.abs(dr)

    for threshold in [
        5.0,
        10.0,
        20.0,
    ]:

        count = (
            abs_dr > threshold
        ).sum().item()

        percentage = (
            100
            * count
            / n_random
        )

        print(
            f"|dr| > {threshold:4.1f} rad/s^2: "
            f"{count:,}/{n_random:,} "
            f"({percentage:.4f}%)"
        )

    idx = torch.argmax(abs_dr)

    print(
        "\nWorst yaw-acceleration point:"
    )

    print(
        f"u={u[idx].item():.6f}, "
        f"v={v[idx].item():.6f}, "
        f"r={r[idx].item():.6f}"
    )

    print(
        f"du={du[idx].item():.6f}, "
        f"dv={dv[idx].item():.6f}, "
        f"dr={dr[idx].item():.6f}"
    )


def structured_grid_test():

    print(
        "\n\n"
        + "=" * 70
    )

    print(
        "STRUCTURED ENERGY GRID TEST"
    )

    print(
        "=" * 70
    )

    # Surge values to inspect
    u_values = [
        -0.2,
        0.0,
        0.2,
        0.4,
        0.6,
        0.8,
        1.0,
        1.2,
    ]

    # Structured v-r grid
    v_vals = torch.linspace(
        -0.6,
        0.6,
        241,
    )

    r_vals = torch.linspace(
        -1.5,
        1.5,
        301,
    )

    V, R = torch.meshgrid(
        v_vals,
        r_vals,
        indexing="ij",
    )

    for u0 in u_values:

        U = torch.full_like(
            V,
            u0,
        )

        du, dv, dr = nu_dot0(
            U,
            V,
            R,
        )

        E = kinetic_energy_rate(
            U,
            V,
            R,
            du,
            dv,
            dr,
        )

        positive = E > 1e-8

        count = positive.sum().item()

        total = E.numel()

        percentage = (
            100
            * count
            / total
        )

        print(
            "\n"
            + "-" * 60
        )

        print(
            f"u = {u0:.2f} m/s"
        )

        print(
            f"Positive points: "
            f"{count:,}/{total:,} "
            f"({percentage:.4f}%)"
        )

        print(
            f"Min dE/dt = "
            f"{E.min().item():.6f}"
        )

        print(
            f"Max dE/dt = "
            f"{E.max().item():.6f}"
        )

        if count > 0:

            flat_idx = torch.argmax(E)

            i = (
                flat_idx
                // E.shape[1]
            )

            j = (
                flat_idx
                % E.shape[1]
            )

            print(
                "Worst positive-energy point:"
            )

            print(
                f"v={V[i, j].item():.6f}, "
                f"r={R[i, j].item():.6f}"
            )

            print(
                f"du={du[i, j].item():.6f}, "
                f"dv={dv[i, j].item():.6f}, "
                f"dr={dr[i, j].item():.6f}"
            )

            print(
                f"dE/dt="
                f"{E[i, j].item():.6f}"
            )

        # -----------------------------------------------------
        # Largest yaw acceleration for this surge speed
        # -----------------------------------------------------

        abs_dr = torch.abs(dr)

        flat_idx = torch.argmax(
            abs_dr
        )

        i = (
            flat_idx
            // dr.shape[1]
        )

        j = (
            flat_idx
            % dr.shape[1]
        )

        print(
            "\nMaximum yaw acceleration:"
        )

        print(
            f"|dr| = "
            f"{abs_dr[i, j].item():.6f} rad/s^2"
        )

        print(
            f"at "
            f"v={V[i, j].item():.6f}, "
            f"r={R[i, j].item():.6f}"
        )

        print(
            f"signed dr = "
            f"{dr[i, j].item():.6f}"
        )

        # -----------------------------------------------------
        # Count high yaw acceleration regions
        # -----------------------------------------------------

        for threshold in [
            5.0,
            10.0,
            20.0,
        ]:

            yaw_count = (
                abs_dr > threshold
            ).sum().item()

            yaw_percentage = (
                100
                * yaw_count
                / total
            )

            print(
                f"|dr| > {threshold:4.1f}: "
                f"{yaw_count:,}/{total:,} "
                f"({yaw_percentage:.4f}%)"
            )


if __name__ == "__main__":

    random_domain_test(
        n_random=100_000,
        seed=42,
    )

    structured_grid_test()