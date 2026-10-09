# Three-state ASV parameter audit

## Decision

The reduced parameters are derived from a reflection-symmetric copy of the
production model. They are reproducible, but they are not independently
validated physical ASV parameters. The existing 2,000-step result predates
this correction and remains a model-derived diagnostic.

## Parameter status

| Quantity | Current value | Source | Status |
|---|---:|---|---|
| Vessel mass | 20 kg | project input | Given, not independently checked here |
| Yaw inertia | 2.44 kg m2 | SolidWorks CAD | Traceable CAD value |
| Thruster arm | 0.21 m | CAD/configuration | Traceable geometry value |
| Per-thruster limit | 1.82 kgf at 16 V | uploaded T200 curve | Traceable curve, installation effects untested |
| Straight speed | 0.778010 m/s | corrected simulation at 12 N | Recorded limitation; not used as Dubins turn speed |
| Reduced constant speed | 0.938667 m/s | corrected steady-turn resultant speed | Reproduces turning circle; not measured |
| Positive turn rate | +0.455100 rad/s | corrected simulation at +1.235638 N m | Numerically reproducible, not measured |
| Negative turn rate | -0.455100 rad/s | corrected simulation at -1.235638 N m | Exact reflection of positive turn |
| Symmetric `rmax` | 0.455100 rad/s | common corrected magnitude | Model-derived, not a measurement |
| Common turn radius | 2.062552 m | corrected speed / yaw rate | Equal in both directions |
| Collision radius | 1.0 m | game configuration | Design assumption; hull/safety derivation absent |
| Horizon | 10 s | requested operating horizon | Requirement, not a vessel parameter |

## Why the simulated values are insufficient

The maneuver audit verifies that the code integrates its equations accurately,
but it also reports:

- a 34.4% difference between opposite-turn radii;
- reflection-symmetry violations caused by two polynomial terms;
- an unstable equilibrium at a small negative yaw moment;
- 0.134% negative damping-power samples in the configured state box; and
- no comparison with withheld measured ASV trajectories.

The local correction removes the two reflection-breaking regressors and makes
the opposite maneuvers exact mirrors. It does not establish that the real ASV
has these constants. This benchmark validates the HJI/PINN numerical pipeline
against the analytical solution, rather than validating the vessel model.

## Measurements required for an ASV-calibrated Merz benchmark

For each run record synchronized:

- time in seconds;
- position or GPS converted to local metres;
- heading in radians or degrees;
- surge, sway and yaw rate when available;
- port and starboard PWM, RPM, or thrust;
- battery voltage;
- run identifier and command start time.

Minimum trials:

1. Repeated straight runs at the selected common thrust to estimate `U0`.
2. Repeated sustained port and starboard turns at equal-magnitude differential
   commands to estimate the two steady yaw rates.
3. A hull-geometry or operational-safety derivation of the centre-to-centre
   collision threshold.

For a symmetric analytical benchmark use

`rmax = min(median(abs(r_port)), median(abs(r_starboard)))`.

Then compute

`R = U0/rmax`, `beta = collision_radius/R`, and
`normalized_horizon = 10*rmax`.

Report confidence intervals and retain the trial identifiers and steady-window
selection so the calibration is reproducible.

## Analytical-model acceptance checks

Before calling the benchmark ASV-calibrated, check that:

1. both turn directions reach a stable plateau within the recorded duration;
2. the chosen yaw bound is feasible in both directions;
3. speed variation during the selected turns is small enough for the
   constant-speed approximation and is reported;
4. the collision radius has an explicit geometry/safety basis; and
5. the calibration trials were not used to identify the full hydrodynamic
   polynomial, or are otherwise clearly identified as non-independent.

If these conditions fail, the three-state experiment remains a normalized
neural HJI benchmark rather than a physical ASV validation.
