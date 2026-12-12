"""Inputs: physics constants, state layout, and domain bounds for the
Sookshma two-player HJI reachability trainer. Single source of truth --
change values here, nothing else needs to change."""
import math

G          = 9.80665
MASS       = 20.0

# COUPLED effective mass matrix (body origin at centre of mass), identical to
# config/vessel_config.yaml and src/dynamics.py:
#   M = [[M11, 0,   0   ],
#        [ 0,  M22, M23 ],
#        [ 0,  M32, M33 ]]
# M11 = m - X_ud = 21.72 ; M22 = m - Y_vd = 29.214 ;
# M33 = Izz - N_rd = 2.44(CAD) + 0.4232 = 2.8632 ;
# Let me pull the `added_mass` block from the config so I can show exactly how each entry is built.

# These are the **effective mass matrix** entries — rigid-body inertia **plus** hydrodynamic added mass. Here's the full chain (all defined in `config/vessel_config.yaml`, lines 22–50).

# ## Step 1 — Rigid body (given / CAD)
# - `m = 20.0 kg` (given)
# - `Izz = 2.44 kg·m²` (SolidWorks CAD, about the CoG)
# - `x_G = 0` (port–starboard symmetric)

# ## Step 2 — Added mass (non-dimensional → dimensional)
# The reference vessel's **non-dimensional** hydrodynamic derivatives (from `hyd.yml`) are dimensionalized with the **prime/bis system**, using `ρ = 1000 kg/m³`, `L = 1.0 m` (LBP). The scale factor is `0.5·ρ·Lⁿ`, and since `L=1`, every factor is `0.5·1000 = 500`:

# | Derivative | non-dim | × factor | dimensional |
# |---|---|---|---|
# | `X_u̇` | −0.00344 | `0.5ρL³ = 500` | **−1.7200 kg** |
# | `Y_v̇` | −0.018428 | `0.5ρL³ = 500` | **−9.2140 kg** |
# | `Y_ṙ` | −0.0015252 | `0.5ρL⁴ = 500` | **−0.7626 kg·m** |
# | `N_v̇` | −0.0015228 | `0.5ρL⁴ = 500` | **−0.7614 kg·m** |
# | `N_ṙ` | −0.0008464 | `0.5ρL⁵ = 500` | **−0.4232 kg·m²** |

# ## Step 3 — Assemble `M = M_rigid + M_added`
# The Fossen effective mass matrix is
# ```
# M = [[ m − X_u̇ ,     0    ,      0     ],
#      [    0    ,  m − Y_v̇ ,  − Y_ṙ     ],
#      [    0    ,  − N_v̇  ,  Izz − N_ṙ  ]]
# ```
# Plugging in:

# | Entry | Formula | Value |
# |---|---|---|
# | **M11** | `m − X_u̇ = 20 − (−1.72)` | **21.7200 kg** |
# | **M22** | `m − Y_v̇ = 20 − (−9.214)` | **29.2140 kg** |
# | **M33** | `Izz − N_ṙ = 2.44 − (−0.4232)` | **2.8632 kg·m²** |
# | **M23** | `−Y_ṙ = −(−0.7626)` | **0.7626 kg·m** |
# | **M32** | `−N_v̇ = −(−0.7614)` | **0.7614 kg·m** |


M11, M22, M33 = 21.7200, 29.2140, 2.8632
M23, M32   = 0.7620, 0.7620                     # reciprocity enforced 2026-11-03 (was 0.7626, 0.7614)
DELTA      = M22 * M33 - M23 * M32               # determinant of the sway-yaw 2x2 block
ARM        = 0.21                                # thruster lateral arm [m] (CAD: y = +/-0.21)
FMAX       = 1.82 * G                            # 17.848 N per thruster (static)
ALPHA_U    = FMAX / math.sqrt(2.0)               # inscribed-ellipse semi-axes
ALPHA_R    = ARM * FMAX / math.sqrt(2.0)
SIG0, SIG1 = ALPHA_U ** 2, ALPHA_R ** 2
EPS_H      = 1.0e-6                              # rounds the Hamiltonian norm corner
R_COLLIDE  = 1.0                                 # collision radius [m]
T_HORIZON  = 15.0   # 15 s, not 10: best-response sims show V still falling at T=10
                    # (5 m head-on 0.548 -> 0.387; 8 m head-on 1.866 -> 1.229) and
                    # converged by 15 (20 s buys ~0.2 m for 33% more propagation).
                    # This is a TRAINING-DOMAIN bound - it sets the SIREN input
                    # normalisation for t - not a plant constant. All physics
                    # constants below are unchanged from the frozen plant.
DAMP_SIGN  = -1.0                                # D(v)v subtracted

# state indices: zeta = [X, Y, psi_rel, u_e, v_e, u_i, v_i, r_e, r_i]
IX, IY, IPSI, IUE, IVE, IUI, IVI, IRE, IRI = range(9)

# training-domain bounds for the 9 states (time bound t in [-T_HORIZON, 0] is
# appended separately wherever a 10-vector [state, t] is needed)
STATE_LO = [-15.0, -15.0, -math.pi, -0.2, -0.6, -0.2, -0.6, -1.5, -1.5]
STATE_HI = [ 15.0,  15.0,  math.pi,  1.2,  0.6,  1.2,  0.6,  1.5,  1.5]
