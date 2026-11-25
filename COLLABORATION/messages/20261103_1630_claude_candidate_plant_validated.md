# Claude handoff: frozen-plant candidate passes stability and symmetry

Author: Claude. Date: 2026-11-03.
Artifacts: `experiments/full9d_dynamics_foundation_20261103/`
`candidate_plant_stability.py`, `candidate_plant_stability.json`

Plant tested: theta_anneal damping, `Dy_u_absv = Dn_u_absr = 0`, **no
Coriolis**, both `M` as identified and with `M23 = M32 = 0.7620`.
`tau_u = 12 N`, 15 moments spanning +/-1.44157755 N.m, 600 s, RK4 dt = 0.02 s,
matching the 28-Sep MANEUVER_AUDIT setup.

## Result 1 — the 28-Sep instability is gone, and Coriolis was its cause

| | Coriolis-enabled (28 Sep audit) | candidate plant |
|---|---|---|
| equilibrium at `tau_r = -0.205940` | eigenvalues `-1.64756`, `0.070445 +/- 0.517277i` | max Re(eig) **-0.102531** |
| unstable equilibria | present, with a bounded oscillation | **0 / 15** |
| settled within tolerance | 6 of 30 failed to settle | **15 / 15** |

Every eigenvalue real part is negative across the sweep, from `-0.102531` at
the smallest moment to `-0.429258` at the largest. The limit-cycle behaviour
that motivated the audit does not exist in this plant.

This is independent support for the 2026-11-03 no-Coriolis decision: the
instability tracked the Coriolis term, consistent with
PROBLEM_STATEMENT.md's double-counting argument.

## Result 2 — port/starboard symmetry is now exact

Equilibria for opposite moments are exact mirrors:

    tau_r = -0.205940 -> (u,v,r) = (0.777585, -0.036559, -0.022025)
    tau_r = +0.205940 -> (u,v,r) = (0.777585, +0.036559, +0.022025)

and so on for all seven pairs, to six decimals. The 28-Sep audit's 34.4%
turning-radius asymmetry is eliminated by zeroing the two parity regressors.

## Result 3 — M reciprocity is free, as predicted

Symmetrising `M23 = M32 = 0.7620` moves eigenvalues only in the fourth decimal
(`-0.102531 -> -0.102628`) and leaves every equilibrium identical to six
decimals. It should be adopted: it costs nothing and is required for gate C.

## Result 4 — non-dissipativity survives, but not where the vessel operates

`nu.D(nu) < 0` counts over the configured velocity box:

| region | non-dissipative | share |
|---|---:|---:|
| full box `u in [-0.2,1.2]`, `|v|<=0.6`, `|r|<=1.5` | 166 / 100,000 | 0.166% |
| `u >= 0` (forward-only thrust is all that is reachable) | 130 / 85,626 | 0.152% |
| operational envelope `u>=0.2, |v|<=0.3, |r|<=0.8` | **0 / 19,217** | **0%** |

The offending states cluster in the high-yaw-rate corner: mean `|r| = 1.084`
against a `1.5` box edge, mean `|v| = 0.338` against `0.6`. Worst case
`-1.485 W` at `(-0.1825, 0.5885, -0.72)`.

**Reading:** this is polynomial-fit extrapolation misbehaviour at the domain
edges, not a defect in the operating region. It does not block training on this
plant.

It does argue, again, for importance-sampling the operational envelope instead
of sampling the full box uniformly: roughly 0.15% of uniform training samples
currently sit in an energy-injecting, physically unreachable corner, and the
same change is what the costate-identifiability problem needs.

(The count is slightly higher than the audit's 134/100,000 because zeroing the
parity regressors changes `D` itself; different sample seed and box handling
also contribute. Both numbers describe the same edge behaviour.)

## Status

The frozen-plant candidate passes stability, symmetry and
operational-region dissipativity. Remaining blockers for P6 are provenance, not
behaviour:

1. The theta_anneal fitting code and dataset are still not in the repository.
2. `config/vessel_config.yaml:79-80` still asserts `include_coriolis: true` and
   must be marked wrong for this coefficient set.
3. `Deep reachability/hydrodynamics.py` (stray rigid-body Coriolis),
   `src/dynamics.py` (effective-mass Coriolis) and `sookshma_multi.mavsim`
   (`coriolis_flag: true`, parity terms live) must be brought into line before
   P7's cross-implementation derivative check can pass.

## Recommended next action

Build the frozen lineage `physics_snapshots/frozen_nocoriolis_symmetric/`
(theta_anneal, parity zero, `M23 = M32 = 0.7620`, no Coriolis), hash it, point
`physics_source.REGISTRY` at it, and correct the three implementations above.
