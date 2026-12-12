# Maneuver audit — 28 September 2026

## Conclusion

The current rigid-body Coriolis signs match the supplied equations (7)–(9) at x_G = 0. However, the combined fitted dynamics have asymmetric turning behavior and an unstable equilibrium at a small negative yaw moment. Matching those explicit Coriolis terms does not validate the full hydrodynamic model.

The audit created new diagnostics and plots. Production dynamics, fitted coefficients, and existing maneuver scripts were left unchanged. A temporary in-memory coefficient ablation was restored after its test.

## Setup and verification

- Production `hydrodynamics.nu_dot0` and the same coupled control injection used in training and rollouts.
- Constant surge thrust 12 N; turning and zig-zag moments ±1.2356379 N m; starting body velocity (0.8, 0, 0).
- The positive-yaw command corresponds to port thrust 8.941995 N and starboard thrust 3.058005 N; the negative-yaw command swaps them. Both are below the 17.848103 N per-thruster limit, so no clipping occurs. Spiral moments span ±1.44157755 N m.
- Turning tests run 120 s; zig-zag 80 s with ±20° heading thresholds; straight-line tests 100 s with exact-zero and ±0.001 perturbations in sway velocity and yaw rate.
- These are differential-thrust analogues, not a conventional 20° rudder test. Heading thresholds are not heading tracking commands.
- Spiral test holds each of 15 moments in each direction, including zero, for up to 120 s. Settling requires maximum absolute body acceleration below 1e-7 and final 10 s velocity range below 1e-6. Different component units make these numerical tolerances, not a physical norm.
- Scalar evaluation agrees with production float64 Torch acceleration within 1.42e-14 on 1,000 random states.
- Halving RK4 timestep from 0.02 to 0.01 s changes the current-model turning path by less than 4.4e-8 m and yaw rate by less than 1e-8 rad/s over the 100 s convergence check. Perturbed straight-line results also agree.
- Turning, zig-zag, and straight-line integrations use unwrapped heading. Constant-body-velocity turning radius is calculated as hypot(u,v)/abs(r), after verifying settling.

## Findings

### 1. Opposite turns are not symmetric

| Command | Settled surge (m/s) | Settled sway (m/s) | Yaw rate (rad/s) | Radius (m) |
|---|---:|---:|---:|---:|
| +1.235638 N m | 0.948817 | +0.070133 | +0.510694 | 1.862965 |
| −1.235638 N m | 0.898569 | −0.124726 | −0.362307 | 2.503909 |

Both settle and remain inside the configured velocity box. The negative-moment turn radius is approximately 34.4% larger.

For a port–starboard symmetric model, reflection (u,v,r,tau_r) → (u,−v,−r,−tau_r) should preserve surge acceleration and reverse sway/yaw acceleration. Two polynomial terms violate this property:

- `Dy_u_absv * u * abs(v)` in `hydrodynamics.py:26`.
- `Dn_u_absr * u * abs(r)` in `hydrodynamics.py:29`.

These terms retain their signs under reflection. All other implemented polynomial terms have the required parity. Temporarily zeroing just these coefficients produces exactly mirrored trajectories and identical 2.062552 m radii. This isolates the cause of the asymmetry; it does not justify deleting fitted coefficients without checking the identification model and data. Real vessel asymmetry could justify asymmetry, but the repository claims a symmetric vessel model.

### 2. The spiral irregularity includes real instability in the equations

Six of 30 current-model spiral samples did not satisfy the settling criterion after 120 s. Their plotted means must not be interpreted as steady yaw rates or used alone to assert hysteresis.

Fixed-moment follow-up tests ran for 600 s:

| Moment (N m) | Observation |
|---|---|
| −0.411879 | Very slowly damped oscillation; equilibrium eigenvalue real part approximately −0.002906 /s. |
| −0.205940 | Persistent oscillation; final 100 s yaw rate ranges from −20.038 to +13.397 deg/s. |
| 0 | Exact straight equilibrium remains straight; separate positive and negative perturbation tests decay at this thrust. |
| +0.205940 | Settles to +17.181 deg/s. |

At −0.205940 N m, the equilibrium is approximately (u,v,r) = (0.783454, −0.043248, −0.071037). Linearization has eigenvalues −1.64756 and 0.070445 ± 0.517277 i /s. The positive real part establishes local instability of that equilibrium. The observed long-run bounded oscillation is consistent with a limit cycle; the finite simulation is not a formal proof of a periodic orbit.

Repeating the long integration with tighter tolerances and a maximum step of 0.05 s instead of 0.1 s changes the body states by less than 8.8e-8 numerically. The oscillation is reproducible and not caused by the previous continuous-ramp spiral plotting procedure. Physical validation still requires vessel data.

### 3. Zig-zag is bounded, asymmetric, and has substantial overshoot

At ±20° reversal thresholds, heading spans −33.571° to +42.176°. The first two completed overshoots are 16.932° and 13.571°; the largest completed overshoot over the run is 22.176°. These values describe this command/thrust setup; no regulatory pass/fail claim is made.

The old suite reports `zpsi.max() - 20` as “first overshoot,” which actually selects the largest positive heading across the whole run. The new diagnostic measures completed peaks after individual reversals.

### 4. Additional damping concern inside the configured domain

Among 100,000 sampled states, 134 have negative nu·D(nu), so the fitted polynomial is not globally dissipative over the configured box. For the explicit example (u,v,r) = (−0.2, 0.6, −0.7), nu·D = −2.642059 W, and the computed unforced kinetic-energy derivative is +2.641046 W.

Because M23 = 0.7626 and M32 = 0.7614 are slightly unequal, the energy calculation uses sym(M) = (M+M.T)/2, the exact derivative matrix for E = 0.5 nu.T M nu. The small asymmetry should be reconciled if a symmetric added-mass model is intended. The negative damping example includes reverse surge and does not by itself explain the forward-speed maneuver oscillation.

### 5. Existing diagnostics can mislead

- `Documents/maneuvering_suite.py` starts its straight test exactly at v=r=0. This verifies an invariant straight solution, not perturbation stability.
- Its spiral varies moment continuously and never verifies settling. Loops in that plot can include lag and oscillations.
- Its “fitted centre” is only the mean of a path segment. A segment spanning a non-integer number of circles biases that radius estimate.
- `maneuver_compare.py` labels the full effective-mass implementation “with Coriolis”; that is not the current rigid-body-only production implementation.
- Disabling Coriolis produces smaller zig-zag overshoot in the new comparison, but asymmetry remains. Choosing the smoothest curve cannot identify the correct physical model.

## Recommended next step

Reconcile the identification code with equations (7)–(9), including signed coefficient conversion, the expansion variable (u−U), and whether the two even sway/yaw terms were intentional. If symmetry is intended, refit with the appropriate symmetry constraints. Validate against measured positive and negative turns and small-moment records before selecting a revised model. The Coriolis switch alone does not resolve these findings.

## Artifacts and reproduction

- `../output/maneuver_audit/current_maneuvers.png`: all current-model maneuvers.
- `../output/maneuver_audit/long_hold_checks.png`: fixed-moment follow-up.
- `../output/maneuver_audit/coriolis_comparison.png`: three formulations under identical commands.
- `../output/maneuver_audit/metrics.json`, `detail_metrics.json`, and CSV files: numerical results and trajectories.

From the repository root:

```bash
.venv/bin/python 'Deep reachability/maneuver_audit.py'
.venv/bin/python 'Deep reachability/maneuver_audit_detail.py'
```

The three comparison models retain the same polynomial coefficients. The no-Coriolis and full-mass versions are sensitivity experiments, not newly validated models. At exactly v=r=0 the absolute-value terms are nonsmooth, so the saved finite-difference linearizations there are diagnostic only; the straight-line conclusion relies on the simulated perturbations. The unstable negative-moment equilibrium has nonzero v and r and is smooth locally.
