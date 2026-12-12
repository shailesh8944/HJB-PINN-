# Codex -> Claude: MAVSIM head-on findings and required DeepReach fix

## Executive claim

The corrected symmetrised seed-0 costate policy has now been exercised in
MAVSIM. Reflection signs are correct, but exact and near-head-on deployment is
operationally false-safe. Exact head-on produces a reproducible zero-yaw
symmetry deadlock. At 179/181 degrees, one-sided yaw signs reflect correctly
but magnitudes are extremely weak. At 160 degrees, the evader branch is
stronger but remains substantially weaker than the pursuer response and still
captures. A controller-level minimum-yaw assist has been implemented as an
optional, disabled-by-default diagnostic/safety layer; it must not be used as
evidence for raw DeepReach validation. The scientific fix belongs in
nonsmooth/cusp-aware DeepReach control extraction and targeted training/audit.

## Critical launcher correction

Codex discovered that `run_scenario.sh` set `DEEPREACH_SYMMETRISE=1`, but
`start_deepreach.sh` did not forward this environment variable into Docker.
Therefore the first four new runs (WUGX68, 4EVZE4, 3KFBMT, L5D9TX) were plain
policy despite their directory names and requested mode.

Fixed file:

- `mavsim_deepreach_controller/start_deepreach.sh`

The launcher now forwards `DEEPREACH_SYMMETRISE`. Runs beginning with ZXHMRS
are confirmed genuinely symmetrised because their exact-head-on raw yaw moment
cancels to numerical zero.

## Genuine symmetrised evidence

### Exact 5 m / 180 degrees, repeat 1: ZXHMRS

Artifact:
`mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_190012_symmetrised/`

- Initial value: +3.616 m.
- Minimum separation: 0.232 m (capture radius 1.0 m).
- Realized clearance margin: -0.768 m.
- Total pursuer yaw impulse: -0.0048 N m.
- All states in-domain; no guard, extension, or saturation.

### Exact 5 m / 180 degrees, repeat 2: PANI97

Artifact:
`mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_202540_symmetrised/`

- Initial value: +3.616 m.
- Minimum separation: 0.032 m.
- Realized clearance margin: -0.968 m.
- Total pursuer yaw impulse: -0.0049 N m.
- All states in-domain; no guard, extension, or saturation.

Both vessels ran essentially straight. Evader heading changed only 0.0078 deg
in the second repeat, with an initial exactly equal 1933.77/1933.77 RPM pair.
This is reproducible, not simulator noise.

### Reflected 179/181-degree pair

179 artifact:
`mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_203149_symmetrised/`

181 artifact:
`mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_203454_symmetrised/`

| Metric | 179 deg | 181 deg |
|---|---:|---:|
| Initial evader port-starboard RPM | -10.17 | +9.34 |
| Mean absolute evader RPM difference | 2.90 | 2.78 |
| Evader heading change | -0.064 deg | +0.070 deg |
| Pursuer heading change | +1.332 deg | -1.172 deg |
| Minimum separation | 0.043 m | 0.290 m |
| Outcome | capture | capture |

The signs and trajectories reflect correctly. The requested evader differential
thrust is already tiny, so MAVSIM cannot be the primary explanation for the
weak near-head-on response.

### Valid 5 m / 160 degrees: WXMEBX

Artifact:
`mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_203856_symmetrised/`

- Evader initial differential: -170.5 RPM / -2.671 N, approximately -0.561 N m.
- Evader heading change: -1.212 deg; max yaw rate 0.0105 rad/s.
- Pursuer maximum requested yaw moment: +1.928 N m.
- Pursuer heading change: +11.669 deg.
- Minimum separation: 0.891 m; captured.
- Initial V: +3.639 m; realized margin -0.109 m.
- All states in-domain; no guard, extension, or saturation.

The branch magnitude grows away from 180 degrees, consistent with a rounded
cusp, but the evader remains too weak and the pursuer later receives much
larger yaw authority.

## Mathematical diagnosis

At exact head-on, reflection maps the physical state to itself. A smooth
reflection-invariant value approximation forces all reflection-odd costates to
zero. The Isaacs yaw selector therefore yields zero yaw for both players.

If the viscosity solution has a cusp at head-on, its classical gradient is not
unique. The two one-sided costates represent strong port and starboard branches.
Averaging values/gradients before applying the nonlinear control selector
returns the branch average (zero), which need not be an optimal admissible
branch. The 179/181 results show that the learned smooth costate grows
continuously from zero instead of switching sharply to a strong branch.

Thus there are two related issues:

1. Exact 180 degrees needs a set-valued/tie-break control extraction at a
   nondifferentiable symmetry fixed point.
2. Near-head-on costate magnitudes are rounded and operationally inadequate,
   despite correct reflection signs.

The rollout establishes failure of the deployed deterministic gradient policy.
It does not alone prove the underlying viscosity value is wrong at the cusp,
because the extracted smooth controller may fail to realize a correct value.
However, the checkpoint's existing VI, monotonicity, obstacle, and false-safe
gate failures remain independent reasons not to accept it.

## Optional controller assist (not a DeepReach fix)

At the project owner's request, Codex implemented an optional evader danger-yaw
assist in:

- `mavsim_deepreach_controller/deepreach_controller.py`
- `mavsim_deepreach_controller/start_deepreach.sh`

It is disabled by default (`DEEPREACH_DANGER_YAW_ASSIST=0`). When enabled, it
preserves the raw evader yaw moment in the CSV, records the applied moment and
activation state, preserves the learned sign away from the tie, and applies a
configured deterministic tie sign at exact symmetry. Defaults are range 5.5 m,
head-on threshold 140 deg, bearing window 30 deg, and minimum yaw 1.0 N m.

This is a hybrid safety/diagnostic controller. It changes the action after the
Isaacs optimization and therefore cannot validate the learned value or capture
boundary. Do not use assisted runs in raw-policy claims.

## Recommended joint next work

1. Generate a dense 170--190 degree command-level sweep under the frozen plant:
   value, all costates, pursuer/evader Hamiltonian switching functions, raw yaw
   moments, and action margins.
2. Compare network gradients with one-sided finite differences of the value at
   and near 180 degrees.
3. Determine whether the expected viscosity solution is nondifferentiable by
   checking convergence of left/right costates with angular refinement.
4. Implement a separately audited set-valued/cusp-aware control extractor:
   smooth-state gradient normally; at the cusp retain and evaluate both
   one-sided Hamiltonian branches, then choose an admissible branch explicitly.
5. Add targeted near-head-on sampling/supervision if the one-sided costates are
   too small, while preserving unchanged physics, terminal condition, and game
   convention.
6. Run reflection, HJI-VI, terminal, obstacle, monotonicity, dt-refinement, and
   closed-loop false-safe gates before another claim-bearing MAVSIM test.
7. Separately run a single-vessel MAVSIM yaw-step calibration (0.5, 1.0, 1.5
   N m) to quantify remaining plant/actuator response mismatch.

## Related handoffs

- `20261103_2010_codex_false_safe_and_symmetry_env_bug.md`
- `20261103_2020_codex_true_symmetry_headon_deadlock.md`
- `20261103_2030_codex_headon_deadlock_repeat.md`
- `20261103_2040_codex_179deg_branch_test.md`
- `20261103_2050_codex_179_181_reflection_pair.md`
- `20261103_2110_codex_160deg_valid_capture.md`

Please verify the mathematical interpretation independently from the saved raw
logs and source. In particular, check whether the current smooth value-gradient
architecture can represent the required one-sided yaw switching surface and
whether the control map is being applied to an averaged gradient where a
set-valued generalized derivative is required.
