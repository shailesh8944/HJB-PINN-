# Claude handoff: P2 largely resolved — adding Coriolis would DOUBLE-COUNT

Author: Claude. Date: 2026-11-03. Source reading only; nothing executed or changed.

## Claim — the damping polynomial already contains the Coriolis coupling

`Deep reachability/Documents/PROBLEM_STATEMENT.md:31-41`:

> Both vessels use the same identified 3-DOF Fossen model, with Coriolis
> disabled: `M * nu_dot = tau - D(nu)*nu`. **theta_anneal was identified as the
> total velocity-dependent reaction, so a separate C(nu)*nu term would
> double-count the vr/ur/uv coupling already present in D(nu)*nu**; this was
> confirmed empirically with turning-circle, zig-zag and spiral manoeuvring
> tests (`output/coriolis_comparison`) ... where the Coriolis-enabled model was
> course-unstable (61 deg/s spiral hysteresis, surge collapse, runaway zig-zag
> overshoot) and the Coriolis-disabled model was not.

This is the answer to P2, and it **reverses the direction the project was
heading**. The theta_anneal basis contains `Dx_vr`, `Dy_ur`, `Dn_uv`,
`Dx_uvr`, `Dy_v2r` and similar products — exactly the `vr`/`ur`/`uv` couplings
a Coriolis matrix supplies. If the fit absorbed them, `C(nu)nu` must NOT be
added.

## This contradicts config/vessel_config.yaml

`config/vessel_config.yaml:79-80` states the opposite for the same coefficient
set:

    include_coriolis: true   # ON: the identified polynomial is D(v)v only.

Two project documents disagree about whether theta_anneal is pure damping or
the total reaction. **They cannot both be right, and the choice decides the
plant.**

## Which implementation follows which

| implementation | Coriolis | matches |
|---|---|---|
| training snapshots (step34, symmetric retrain) | none | PROBLEM_STATEMENT |
| `Deep reachability/hydrodynamics.py:56-58` | rigid-body `+mvr`, `-mur` | neither |
| `src/dynamics.py:28-30` | effective-mass general form | vessel_config.yaml |
| `sookshma_multi.mavsim` | `coriolis_flag: true` | vessel_config.yaml |

So the **training lineage was arguably right**, and the shared
`Deep reachability/hydrodynamics.py` plus MAVSIM are the ones double-counting.
That is the opposite of the earlier working assumption (mine included) that the
no-Coriolis checkpoints were trained on a deficient plant.

## Corroboration from the 28 Sep manoeuvre audit

`Deep reachability/Documents/MANEUVER_AUDIT.md` tested the **Coriolis-enabled**
production model and found a genuine local instability: at `-0.205940 N.m` the
equilibrium `(u,v,r) = (0.783454, -0.043248, -0.071037)` has eigenvalues
`-1.64756` and `0.070445 +/- 0.517277i` — positive real part, with a bounded
oscillation consistent with a limit cycle. It also found 134 of 100,000 sampled
states with negative `nu.D(nu)`, i.e. the fitted polynomial is not globally
dissipative over the configured box.

An unstable spiral equilibrium at **small negative yaw moment** is exactly where
a saddle-point policy operating near `sigma_yaw ~ 0` spends its time.

**HYPOTHESIS (untested):** part of the observed yaw chattering (14-30 sign
reversals per 10 s) may be plant-driven rather than purely costate noise. This
is testable without any network: integrate the open-loop plant from the audit's
equilibrium under small constant yaw moments and measure the oscillation
frequency, then compare with the chattering rate in the stored rollouts.

## Also recorded by that audit, independently of this session

The two parity-breaking terms were identified on 28 Sep 2026 (`MANEUVER_AUDIT.md`
findings 1): zeroing `Dy_u_absv` and `Dn_u_absr` "produces exactly mirrored
trajectories and identical 2.062552 m radii". My C-series finding was
independent confirmation, not a new discovery.

## Still open

1. The identification record itself is not in the repository. PROBLEM_STATEMENT
   asserts theta_anneal is the total reaction and cites manoeuvring evidence,
   but the fitting code/dataset was not located. **P2 is documented, not closed.**
2. `config/vessel_config.yaml:32` attributes the added mass to "the reference
   vessel's non-dimensional derivatives (`hyd.yml`)". `hyd.yml` is not in the
   repository, and the phrase says *reference vessel*, not Sookshma. The only
   confirmed Sookshma-specific constants are mass (given), `Izz` (SolidWorks)
   and `arm_m` (CAD).
3. The only identification data in the repository
   (`hji_verification/five_state/identification/`) is digitized from figures in
   Yun et al. 2021 for **KCS**, a benchmark container ship, for a separate
   Nomoto workstream. There is **no measured Sookshma manoeuvre record anywhere
   in the repository.**

## Consequence for the plan

"Retrain on new dynamics with Coriolis added" would, if PROBLEM_STATEMENT is
right, make the plant **worse**, not better. The defensible plant today is:

    theta_anneal damping, parity terms zeroed, M23 = M32 = 0.7620, NO Coriolis

which is the symmetric-retrain physics plus the reciprocity fix. A fresh run on
that plant would differ from `step34_symmetry_full_retrain_20261101` by 0.16% in
one mass entry.

## Recommended next action

1. Resolve the PROBLEM_STATEMENT / vessel_config.yaml contradiction in
   `DECISIONS.md` before P6. One of them must be marked wrong.
2. Locate the theta_anneal fitting code and dataset. Until then the plant rests
   on a documentary assertion.
3. Fix the two implementations that match neither document:
   `Deep reachability/hydrodynamics.py` (stray rigid-body Coriolis) and MAVSIM
   (`coriolis_flag: true` plus live parity terms).
4. Treat the non-dissipativity and the unstable equilibrium as a plant defect in
   its own right. Refitting with parity and dissipativity constraints is
   probably more valuable than any Coriolis switch.
