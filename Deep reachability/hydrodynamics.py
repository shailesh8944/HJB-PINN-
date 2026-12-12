"""Hydrodynamic damping model (theta_anneal identification), shared by both
vessels. Pure function of body-frame velocities (u,v,r) -> damping
forces/moment and the resulting (control-independent) body acceleration."""
from config import M11, M22, M33, M23, M32, DELTA, DAMP_SIGN, MASS

# theta_anneal damping (dimensional), identical for both vessels
TA = dict(
    Dx_u=28.5721, Dx_u2=-15.982, Dx_v2=73.3826, Dx_r2=20.4587, Dx_vr=16.4984,
    Dx_u3=55.7021, Dx_uv2=-36.2765, Dx_ur2=-44.7408, Dx_uvr=-82.1422, Dx_absu_u=-44.2545,
    Dy_v=32.837, Dy_r=-6.80627, Dy_uv=-28.4202, Dy_ur=-16.6802, Dy_v3=66.2334,
    Dy_r3=8.26366, Dy_u2v=2.75094, Dy_u2r=-1.0423, Dy_v2r=148.983, Dy_vr2=-4.43673,
    Dy_absv_v=-8.63508, Dy_u_absv=0.0,        # parity-breaking, zeroed 2026-11-03
    Dn_v=6.74496, Dn_r=0.974895, Dn_uv=-11.1648, Dn_ur=-9.47937, Dn_v3=43.9947,
    Dn_r3=16.8805, Dn_u2v=13.2957, Dn_u2r=9.21704, Dn_v2r=62.4145, Dn_vr2=-8.60609,
    Dn_absr_r=-6.27807, Dn_u_absr=0.0,        # parity-breaking, zeroed 2026-11-03
)


def damping(u, v, r, c=TA):
    au, av, ar = u.abs(), v.abs(), r.abs()
    X = (c["Dx_u"]*u + c["Dx_u2"]*u*u + c["Dx_v2"]*v*v + c["Dx_r2"]*r*r + c["Dx_vr"]*v*r
         + c["Dx_u3"]*u**3 + c["Dx_uv2"]*u*v*v + c["Dx_ur2"]*u*r*r + c["Dx_uvr"]*u*v*r
         + c["Dx_absu_u"]*au*u)
    # The u*abs(v) sway and u*abs(r) yaw terms below break port/starboard
    # reflection symmetry. Retain fitted coefficients pending identification
    # review; see Documents/THRUSTER_SIGN_AND_POLYNOMIAL_FINDINGS.md.
    Y = (c["Dy_v"]*v + c["Dy_r"]*r + c["Dy_uv"]*u*v + c["Dy_ur"]*u*r + c["Dy_v3"]*v**3
         + c["Dy_r3"]*r**3 + c["Dy_u2v"]*u*u*v + c["Dy_u2r"]*u*u*r + c["Dy_v2r"]*v*v*r
         + c["Dy_vr2"]*v*r*r + c["Dy_absv_v"]*av*v + c["Dy_u_absv"]*u*av)
    N = (c["Dn_v"]*v + c["Dn_r"]*r + c["Dn_uv"]*u*v + c["Dn_ur"]*u*r + c["Dn_v3"]*v**3
         + c["Dn_r3"]*r**3 + c["Dn_u2v"]*u*u*v + c["Dn_u2r"]*u*u*r + c["Dn_v2r"]*v*v*r
         + c["Dn_vr2"]*v*r*r + c["Dn_absr_r"]*ar*r + c["Dn_u_absr"]*u*ar)
    return X, Y, N


def nu_dot0(u, v, r):
    """Control-independent body acceleration (tau=0), coupled sway-yaw.
    Matches the TRUE identified force equations (7)-(9): the Coriolis/
    centripetal terms embedded there use the PHYSICAL rigid-body mass m
    (config.MASS) and x_G, NOT the effective (rigid+added) mass:
        f1 (surge): ... + m v r + m x_G r^2
        f2 (sway) : ... - m u r
        f3 (yaw)  : ... - m x_G u r
    With the body origin at the centre of mass (x_G = 0) the x_G terms vanish,
    so the control-independent RHS (tau=0, D subtracted) is
        b_u = -X_D + m v r      (surge)
        b_v = -Y_D - m u r      (sway)
        b_r = -N_D              (yaw: NO Coriolis moment)
    The identified theta_anneal polynomial is damping D(v)v only; the physical
    Coriolis coupling is the rigid-body m v r / m u r above. Building C(v) from
    the effective mass matrix (standard-Fossen general form) instead would
    inject a phantom (M11-M22)uv yaw moment that is absent from (7)-(9) and
    drives the turning circle into an unphysical spiral. The effective matrix M
    (rigid + added mass) is still used only for the inversion (denominator)."""
    # FROZEN PLANT 2026-11-03: no separate Coriolis term.
    # theta_anneal was identified as the TOTAL velocity-dependent reaction
    # (Documents/PROBLEM_STATEMENT.md:31-41), so adding C(nu)nu would
    # double-count the vr/ur/uv coupling already carried by Dx_vr, Dy_ur,
    # Dn_uv, Dx_uvr, Dy_v2r and friends. The rigid-body terms +m*v*r and
    # -m*u*r that used to sit here were exactly that double count: they
    # produced an unstable equilibrium at tau_r = -0.205940 N.m with
    # eigenvalues 0.070445 +/- 0.517277i. With them removed the sweep gives
    # 0/15 unstable equilibria. See
    # experiments/full9d_dynamics_foundation_20261103/candidate_plant_stability.json
    # and COLLABORATION/DECISIONS.md (2026-11-03 Coriolis convention: NONE).
    # Pre-fix behaviour is archived at
    # physics_snapshots/legacy_deployment_rigidbody_coriolis/.
    X, Y, N = damping(u, v, r, TA)
    b_u = DAMP_SIGN * X
    b_v = DAMP_SIGN * Y
    b_r = DAMP_SIGN * N
    du = b_u / M11
    dv = (M33 * b_v - M23 * b_r) / DELTA
    dr = (-M32 * b_v + M22 * b_r) / DELTA
    return du, dv, dr
