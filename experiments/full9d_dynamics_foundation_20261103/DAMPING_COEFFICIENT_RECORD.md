# Damping coefficient record and parity audit

Recorded 2026-11-03. Source: `config/vessel_config.yaml.PRE_FROZEN_PLANT_20261103`
(the pre-fix backup, so `theta_anneal` still carries its fitted values).

## 1. The two identified sets

| Coefficient | theta_boot | theta_anneal | Delta |
|---|---:|---:|---:|
| Dx_u | +11.5192 | +28.5721 | +17.0529 |
| Dx_u2 | -3.83362 | -15.982 | -12.1483 |
| Dx_v2 | +8.17809 | +73.3826 | +65.2045 |
| Dx_r2 | +19.4607 | +20.4587 | +0.998043 |
| Dx_vr | -3.19916 | +16.4984 | +19.6976 |
| Dx_u3 | +16.2078 | +55.7021 | +39.4943 |
| Dx_uv2 | +3.52425 | -36.2765 | -39.8008 |
| Dx_ur2 | -2.11642 | -44.7408 | -42.6244 |
| Dx_uvr | -4.86907 | -82.1422 | -77.2731 |
| Dx_absu_u | -3.83439 | -44.2545 | -40.4201 |
| Dy_v | +18.027 | +32.837 | +14.81 |
| Dy_r | -5.34915 | -6.80627 | -1.45712 |
| Dy_uv | -1.05214 | -28.4202 | -27.368 |
| Dy_ur | -13.133 | -16.6802 | -3.54722 |
| Dy_v3 | -0.434985 | +66.2334 | +66.6684 |
| Dy_r3 | +2.37795 | +8.26366 | +5.88571 |
| Dy_u2v | -1.54682 | +2.75094 | +4.29776 |
| Dy_u2r | -4.97602 | -1.0423 | +3.93372 |
| Dy_v2r | +0.780671 | +148.983 | +148.202 |
| Dy_vr2 | +0.035958 | -4.43673 | -4.47269 |
| Dy_absv_v | -2.81088 | -8.63508 | -5.8242 |
| **Dy_u_absv** | **+6.02319** | **+5.81447** | **-0.208713** |
| Dn_v | -0.267026 | +6.74496 | +7.01199 |
| Dn_r | +0.897836 | +0.974895 | +0.0770589 |
| Dn_uv | +4.87489 | -11.1648 | -16.0396 |
| Dn_ur | -6.90021 | -9.47937 | -2.57916 |
| Dn_v3 | +3.8117 | +43.9947 | +40.183 |
| Dn_r3 | +12.0142 | +16.8805 | +4.86631 |
| Dn_u2v | +7.10504 | +13.2957 | +6.19065 |
| Dn_u2r | +6.98591 | +9.21704 | +2.23113 |
| Dn_v2r | +2.10544 | +62.4145 | +60.309 |
| Dn_vr2 | -1.36558 | -8.60609 | -7.24051 |
| Dn_absr_r | -4.28969 | -6.27807 | -1.98838 |
| **Dn_u_absr** | **-0.271698** | **-0.209728** | **+0.06197** |
| `||theta||` | 43.37 | 240.88 | |

**Verification:** all 34 pairs match the config to 1e-4. `Delta = anneal - boot`
confirmed. `||theta||` recomputed: 43.37 and 240.88 (table shows 240.9 —
rounding). The only flag was `Dy_v2r`'s delta, which is rounding in the printed
table (148.983 - 0.780671 = 148.2023, shown as 148.202). **The table is correct.**

## 2. Parity audit — all 34 regressors, not a spot check

Under the port/starboard reflection `(u,v,r) -> (u,-v,-r)`: `u`, `|u|`, `|v|`,
`|r|` are **even**; `v`, `r` are **odd**. For a symmetric hull the surge force
`X_D` must be **even**, and the sway force `Y_D` and yaw moment `N_D` must be
**odd**.

Every monomial was checked:

- surge: 10/10 admissible
- sway: 11/12 admissible
- yaw: 11/12 admissible

**Exactly 2 of 34 are inadmissible:**

| coefficient | monomial | parity | required | theta_boot | theta_anneal |
|---|---|---:|---:|---:|---:|
| `Dy_u_absv` | `u·\|v\|` | **+1 (even)** | -1 (odd) | +6.02319 | +5.81447 |
| `Dn_u_absr` | `u·\|r\|` | **+1 (even)** | -1 (odd) | -0.27170 | -0.20973 |

These are precisely the two zeroed in the frozen plant. The claim is now verified
across the complete basis, not inferred from two examples. Note the companion
terms are correctly formed: `Dy_absv_v·|v|v` and `Dn_absr_r·|r|r` are both odd,
so only the `u·|v|` and `u·|r|` pair is malformed.

## 3. However: these are the MOST reliably identified terms in the model

Relative disagreement between the two independent fits,
`|anneal - boot| / max(|anneal|,|boot|)`:

| rank | coefficient | theta_boot | theta_anneal | rel. diff |
|---:|---|---:|---:|---:|
| **1** | **Dy_u_absv** | +6.02319 | +5.81447 | **0.035** |
| 2 | Dx_r2 | +19.46070 | +20.45870 | 0.049 |
| 3 | Dn_r | +0.89784 | +0.97489 | 0.079 |
| 4 | Dy_ur | -13.13300 | -16.68020 | 0.213 |
| 5 | Dy_r | -5.34915 | -6.80627 | 0.214 |
| **6** | **Dn_u_absr** | -0.27170 | -0.20973 | **0.228** |
| ... | | | | |
| 32 | Dx_vr | -3.19916 | +16.49840 | 1.194 (sign flip) |
| 33 | Dn_uv | +4.87489 | -11.16480 | 1.437 (sign flip) |
| 34 | Dy_u2v | -1.54682 | +2.75094 | 1.562 (sign flip) |

Median disagreement across the basis: **0.775**. Seven of 34 coefficients
**flip sign** between the two fits.

`Dy_u_absv` is the **single most stable coefficient in the entire model** —
two independent fits agree to 3.5% while the typical coefficient disagrees by
78% and a fifth of them change sign. `Dn_u_absr` is 6th.

**This matters.** A spurious overfitting artifact would be among the *unstable*
coefficients. Instead both fits lock onto the same asymmetry. The honest reading
is that **the identification data genuinely contains a port/starboard
asymmetry**, and these two regressors are the only ones in the basis able to
absorb it.

## 4. Is zeroing them still right?

**For the game model, yes** — and it is what the frozen plant does. The vessel is
specified as port/starboard symmetric (`x_G = 0`, symmetric hull), the HJI
formulation's reflection symmetry depends on it, and the equivariant value
network assumes `V(Rz) = V(z)`. A parity-even term in a parity-odd equation
cannot come from a symmetric hull, whatever the fit says.

**But it discards a repeatably measured effect**, and that effect will come back
on the water. Magnitudes:

- `Dy_u_absv·u·|v|` at `u=0.8, v=0.2` gives **0.93 N**, about **14%** of the
  linear sway damping `Dy_v·v = 6.57 N`. Not negligible.
- `Dn_u_absr·u·|r|` at `u=0.8, r=0.5` gives **-0.084 N.m**, about **3%** of the
  2.650 N.m yaw authority. Small.

So the sway asymmetry is the substantial one; its effect on the yaw branch is
indirect and weak (the sway-to-yaw coupling ratio is `M23/M22 = 0.026`).

## 5. Physical hypothesis to test on the vessel

The most likely source of a genuine, repeatable port/starboard asymmetry on a
twin-thruster craft:

**Are the two T200 propellers counter-rotating?** If both units carry the same
handed propeller, their torques add instead of cancelling, producing exactly the
kind of speed-dependent yaw/sway bias these two regressors absorb. T200s ship
with a single rotation direction unless a counter-rotating pair was ordered.

This is a hardware fact that can be checked in minutes and would explain the
finding without any hull asymmetry. Other candidates: asymmetric appendage or
cable routing, IMU/GPS mounting offset, or an uncorrected current or trim bias
in the identification runs.

## 6. Consequences and recommended actions

1. **Keep the symmetric frozen plant** for training. Unchanged.
2. **Check the propeller handedness.** If both are the same hand, the asymmetry
   is an actuator effect, not hull hydrodynamics, and belongs in the thruster
   model (gate B) rather than in `D(nu)`.
3. **If the vessel is genuinely asymmetric**, there is a real modelling tension:
   the equivariant network imposes `V(Rz) = V(z)`, which would then be model
   error. The deployment answer is a symmetric nominal plant with the asymmetry
   handled as a bias the controller rejects — not an asymmetric value function,
   which would forfeit the exact symmetry guarantees.
4. **`theta_boot` is left as fitted** (inactive set). If it is ever activated its
   two parity terms must be zeroed the same way.
5. The fit instability itself is worth noting for gate D: a median 78%
   disagreement and 7 sign flips between two fits of the same vessel means the
   damping polynomial is **weakly identified overall**, not just in these two
   terms. Refitting with parity constraints, dissipativity constraints and
   held-out complete manoeuvres is justified independently of the parity issue.

## Artifacts

Verification performed inline; reproduce with the parity table in section 2 and
`config/vessel_config.yaml.PRE_FROZEN_PLANT_20261103`.

---

# Addendum, 2026-11-03: propeller handedness confirmed

**Project owner confirms both T200 propellers rotate in the same direction.**
The port/starboard asymmetry in the identification data is therefore a real
*actuator* effect, not hull hydrodynamics. Three consequences follow, and they
change what should be done about it.

## A. The fitted terms are the wrong functional form

Same-handed propellers produce a reaction torque that is present whenever the
thrusters run, including in straight-line motion. The correct form is
thrust-proportional:

    Y_prop = k_Y * T ,   N_prop = k_N * T ,   T = F_port + F_stbd

present at `v = r = 0`.

**Every regressor in both the sway and yaw bases vanishes at `v = r = 0`:**

    Y_D: v, r, uv, ur, v3, r3, u2v, u2r, v2r, vr2, |v|v, u|v|
    N_D: v, r, uv, ur, v3, r3, u2v, u2r, v2r, vr2, |r|r, u|r|

The basis is structurally incapable of representing propeller walk. The
regression had a real, consistent asymmetric signal and no correct regressor
for it, so it leaked into the only two parity-even slots available. That is
exactly why both independent fits agree on them (rank 1 and rank 6 of 34) while
the rest of the basis disagrees by a median of 78%.

**Zeroing them was right for two independent reasons:** they are
parity-inadmissible, *and* they are the wrong functional form for the physics
they absorbed.

## B. What they actually do, and an exact match to the 28-Sep audit

`Dn_u_absr * u * |r|` cannot start a turn. Setting the steady balance
`Dn_r * r = |Dn_u_absr| * u * |r|` gives `0.9749 r = 0.1678 r`, ratio 0.172 < 1,
so the only solution is `r = 0`. The term **modulates yaw damping
asymmetrically** instead:

| | effective linear yaw damping at u = 0.8 |
|---|---:|
| `r > 0` | 0.8071 |
| `r < 0` | 1.1427 |
| asymmetry | **34.4%** |

`MANEUVER_AUDIT.md` measured a **34.4%** turning-radius asymmetry empirically.
The mechanism is confirmed exactly.

## C. The real effect is still unmodelled, and it acts where the decision is made

The genuine prop-torque bias is present at `v = r = 0` — precisely the state
where a pursuer sitting near `r = 0` must choose a turn direction. The fitted
terms vanish there. So the asymmetry that actually exists on the vessel is
**absent from the model exactly where it matters most for the yaw decision.**

This is a *deployment* risk, separate from the simulation wrong-yaw problem.
The simulation defect is costate identifiability (`lambda_r_i` SNR 0.39) and
exists with no prop walk at all. They must not be conflated.

## D. Recommended fix: measure it, then cancel it in allocation

Measuring it is already gate E item 2 ("equal-thrust acceleration"): command
equal thrust on both units from rest and record the lateral drift and yaw rate.
That directly yields `k_Y` and `k_N`.

Then cancel it in the thruster allocation with a constant differential offset
`dF = N_bias / (2 * arm)`:

| measured `N_bias` | offset per side | share of per-thruster max | yaw authority lost |
|---:|---:|---:|---:|
| 0.05 N.m | 0.119 N | 0.7% | 1.9% |
| 0.10 N.m | 0.238 N | 1.3% | 3.8% |
| 0.20 N.m | 0.476 N | 2.7% | 7.5% |

**This is the preferred route.** Cancelling the bias in allocation makes the
vessel genuinely symmetric, so the symmetric frozen plant and the equivariant
value network become *true* rather than assumed. The alternative — modelling the
asymmetry in the value function — forfeits the exact reflection guarantees for
what is likely a few percent of control authority.

Until it is measured, the symmetric model carries a known, unquantified yaw bias
on the real vessel. It belongs in the **actuator model (gate B)**, not in
`D(nu)`.
