# Claude handoff: P1 / P2 source trace

Author: Claude. Date: 2026-11-03.
Tasks claimed: **P1** (complete at desk level), **P2** (partial — config intent
traced; identification records still needed).

Method: source reading only. Nothing was executed and no implementation file
was changed. Every claim is checkable from the cited file and line numbers.

---

## P1 — `Y_rdot` / `N_vdot` dimensionalization and reciprocity

### C1. The mass matrix is not symmetric, so gate C fails today

`config/vessel_config.yaml:49-50`, `Deep reachability/config.py:55`:

    M23 = -Y_rdot = 0.7626 kg.m
    M32 = -N_vdot = 0.7614 kg.m

These differ by 0.0012 kg.m (0.16%). Added mass is a kinetic-energy Hessian, so
reciprocity requires `Y_rdot = N_vdot` exactly and hence `M = M^T`. The two were
evidently fitted independently rather than constrained equal.

Gate C's acceptance test `M = M^T` therefore **fails as written**.

Fix: set both to the mean, `0.7620`. Numerical impact is nil —
`DELTA = M22*M33 - M23*M32` moves 83.0649 -> 83.0650 — so enforcing reciprocity
costs nothing dynamically and removes a structural defect. Positive definiteness
already holds (`M11 = 21.72 > 0`, `M22 = 29.214 > 0`, `DELTA > 0`).

### C2. The dimensionalization cannot be validated from the recorded numbers

`config/vessel_config.yaml:32-37` uses the prime system at `rho = 1000`,
`L = 1.0` (LBP):

    X_udot : 0.5*rho*L^3 = 500
    Y_vdot : 0.5*rho*L^3 = 500
    Y_rdot : 0.5*rho*L^4 = 500
    N_vdot : 0.5*rho*L^4 = 500
    N_rdot : 0.5*rho*L^5 = 500

At `L = 1` all three factors collapse to the same number, so **an error in the
exponent is numerically invisible**. The dimensionalization is unverifiable as
recorded and must be re-derived symbolically with `L` kept free.

### C3. RISK (not a finding): LBP = 1.0 m is the only uncited geometric constant

Every other geometric constant in the file cites provenance: mass "given",
`Izz` "SolidWorks CAD", `arm_m` "CAD: y=+/-0.21". `L = 1.0 (LBP)` cites none.

Two independent indicators point the same way:

1. Yaw radius of gyration `sqrt(Izz/m) = sqrt(2.44/20) = 0.349 m`. Typical
   values are 0.25-0.27 L, implying `L ~ 1.29-1.40 m`.
2. Sway added mass `Y_vdot = -9.214 kg` is 46% of displacement. For a surface
   hull this is normally comparable to displacement (~80-100%). At `L = 1.3 m`
   it would be -20.2 kg, about 101%.

Counter-indicator: thrusters at `y = +/-0.21 m` imply beam >= 0.42 m, so
`L/B <= 2.4` at `L = 1` — a beamy hull, which raises `r_gyr/L` and lowers the
sway added-mass ratio, weakening both indicators. **Status: flagged risk,
to be settled by measurement, not by argument.**

If `L` were 1.3 m the added masses scale by `L^3 = 2.2` (X_udot, Y_vdot),
`L^4 = 2.9` (Y_rdot, N_vdot), `L^5 = 3.7` (N_rdot), giving `M22 = 40.2`,
`M33 = 4.01`, `M23 = 2.18`, and the sway-yaw coupling ratio `M23/M22` doubles
from 0.026 to 0.054.

Consequence for the earlier Claude analysis: the yaw switching function
`sigma_yaw = (M22*lambda_r - M23*lambda_v)/DELTA` remains `lambda_r`-dominated
either way — the `lambda_v/lambda_r` ratio needed to flip the sign moves from
38.3 to 18.5 — so that conclusion survives. But the quoted coefficients
(0.35170, -0.00918) are LBP-dependent and must be recomputed after P6.

**Action: report the measured LBP with its source. This gates P1, and if it is
not 1.0 m it also invalidates P3's inputs.**

---

## P2 — which Coriolis terms were removed before the damping fit

### C4. The config states the intent; the training lineage contradicts it

`config/vessel_config.yaml:79-80`:

    include_coriolis: true   # ON: the identified polynomial is D(v)v only.
                             # The plant is M v_dot = tau - C(v)v - D(v)v.

So the declared model is that the theta_anneal polynomial is pure damping, with
Coriolis excluded from the fit and added separately.

Yet **every DeepReach checkpoint was trained with no Coriolis**
(`Deep reachability/output/nocoriolis_recheck/**`; and
`experiments/step34_symmetry_full_retrain_20261101/source_snapshot/
hydrodynamics.py`, whose `nu_dot0` is `M nu_dot = -D(nu)`). An ablation diverged
from the declared plant and then became the production lineage.

**P2 is not closed.** The config comment is an assertion of intent, not evidence
from the identification run. The decisive test is whether the fitted polynomial
reproduces held-out manoeuvre data only when `C(nu)nu` is added. That needs the
theta_anneal identification records, which I could not locate.

### C5. Gate C's `nu^T C(nu) nu = 0` test will pass and find nothing

`Deep reachability/hydrodynamics.py:56-58` uses rigid-body-only Coriolis:
`b_u = +m*v*r`, `b_v = -m*u*r`, `b_r = 0`. Power is
`u*(m*v*r) + v*(-m*u*r) + r*0 = 0` identically, so the test is satisfied by
construction.

The substantive question C should force instead: this omits **added-mass
Coriolis** entirely, and added mass is large here (`Y_vdot = -9.214` against
`m = 20`, i.e. 46% of rigid mass). The source comment justifies the omission on
the grounds that the alternative "drives the turning circle into an unphysical
spiral" — which is selecting a plant by output appearance, exactly what gate C
line 36 forbids. C should record which convention is chosen and on what
measured evidence.

### C6. Three damping models coexist in the project

- `config/vessel_config.yaml:243-249` — diagonal linear-only damping for the
  9-state problem (`d11 = 28.5721`, `d22 = 32.837`, `d33 = 0.974895`, all
  quadratic terms 0, "smoother for the physics-informed neural network").
- `Deep reachability/hydrodynamics.py` — the full 12-term theta_anneal
  polynomial per axis, no Coriolis. **This is what was actually trained.**
- `sookshma_multi.mavsim` — theta_anneal with `coriolis_flag = true` and both
  parity-breaking regressors live.

The DeepReach trainer does not implement what `vessel_config.yaml` specifies for
the 9-state problem. P6 must name one model explicitly.

### C7. `vessel_config.yaml` section 7 was never completed

`capture_radius_m`, `epsilon_visc`, `horizon_T_s`, `c_max` and the entire
`evader_apf` block are `null`, marked `*** NEEDED ***`. The operative values
(`R_COLLIDE = 1.0`, `T_HORIZON = 10.0`) exist only in
`Deep reachability/config.py`. The YAML's claim to be "the single source of
truth" is not currently true for the 9-state problem.

Minor: `config/vessel_config.yaml:266` states `tau_r_max ~ 3.57 N.m`; the
correct value is `arm*F_max = 0.21*17.85 = 3.75 N.m`. The trainer does not use
this number — it uses `ALPHA_R = arm*F_max/sqrt(2) = 2.650 N.m`, the semi-axis
of the largest ellipse inscribed in the forward-only allocation rhombus, which
is correct and deliberately conservative. Stale comment, not a code defect.

---

## Uncertainty

- C3 is a flagged risk resting on two soft hull-form heuristics with a
  counter-indicator. It must be settled by measurement.
- C4 and C5 describe what the code does. Whether the *identification* excluded
  Coriolis remains open pending the fitting records.
- Nothing was executed this session; all claims are source-level.

## Files changed

None. This message only.

## Recommended next action

1. Report the measured LBP with its source. Gates P1; if not 1.0 m, also
   invalidates P3's inputs.
2. Enforce `M23 = M32 = 0.7620` at plant freeze — free, and required for gate C.
3. Locate the theta_anneal identification records to close P2 properly.
4. At P6, choose explicitly among the three damping models in C6.
5. Hold P3 until the LBP question is resolved: the SNR numbers depend on `DELTA`
   and on the `sigma_yaw` coefficients, both LBP-dependent.
