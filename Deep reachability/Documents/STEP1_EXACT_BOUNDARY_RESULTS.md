# Step 1: exact terminal condition, 0.1 second horizon

## Decision

The network now learns meaningful time evolution, but BOTH seeds fail the
prespecified acceptance checks. Do not extend the horizon or start a long run.
Terminal correctness alone is insufficient. The next experiment should remain
at 0.1 s and investigate the remaining residual imbalance and local errors.

## What changed

The experimental network is `V(z,t) = ell(z) + t*N(z,t)`, with t=-remaining time.
This makes the terminal value and its state derivatives exact by construction.
The learned correction N determines time evolution. At t=0, the derivative
with respect to remaining time is `-N(z,0)`.

This is a deliberate change from the earlier direct-output soft-boundary
method. The production trainer remains unchanged. Both players still optimize
with the same vessel dynamics and elliptical action sets.

Two fresh seeds use the existing 512-wide, three-layer SIREN, zero final-layer
initialization (initial V=ell), 2,048 uniform state samples per update, Adam
at 1e-4, gradient clipping at 1, and 3,000 updates each. The sampled time
interval grows to 0.1 s during the first half, followed by a fixed-horizon
phase. Training took 33.5 s on the GPU. There is no terminal pretraining because
the terminal value is already exact. There is no slope supervision or targeted
sampling. Only the original mean absolute HJI-VI residual is trained.

## Checks fixed before training

These are engineering screening tolerances, not a formal safety certificate.
The values below are seed 0 / seed 1. No threshold was relaxed after the run.

| Check | Required | Measured | Outcome |
|---|---:|---:|---|
| Maximum terminal value error | <=1e-5 m | 0 / 0 | Pass by construction |
| Maximum terminal non-position derivative | <=1e-5 | 0 / 0 | Pass by construction |
| Inner collision disk coverage at terminal | 100% | 100% / 100% | Pass by construction |
| Inner collision disk coverage at 0.1 s | 100% | 100% / 100% | Pass on tested slice |
| Initial slope MAE, held-out uniform states | <=0.1 m/s | 0.148 / 0.140 | Fail |
| Worst initial slope error, 16 encounter probes | <=0.2 m/s | 0.375 / 0.326 | Fail |
| Worst 1 ms finite-difference slope error, probes | <=0.2 m/s | 0.375 / 0.327 | Fail |
| Mean uniform HJI-VI residual | <=0.05 | 0.0296 / 0.0289 | Pass |
| Mean head-on HJI-VI residual | <=0.05 | 0.0217 / 0.0317 | Pass |
| 99th-percentile violation of V<=ell | <=0.01 m | 0.00976 / 0.01204 | Seed 1 fails |
| 99th-percentile sampled time-monotonicity violation | <=0.01 m | 0.00489 / 0.00605 | Pass |

The slope reference is derived from the dynamics:
`dV/ds at s=0 = min(H(z, grad ell), 0)` away from the radius-zero singularity.
The probes cover head-on, crossing, overtaking, and separating encounters at
X=1.1,2,4,8 m, with Y=0 and zero sway/yaw rates. Random validation states are
separate from the training samples. Inner-disk coverage uses r<=0.95 m on
the head-on slice, not an exhaustive guarantee over all states.

## Evidence of learning

At the 4 m head-on probe, the exact initial slope is -1.600 m/s. Both models
start at zero and reach -1.583 / -1.672 m/s. The terminal-only control from the
previous study never trained this quantity. This change in time derivative,
together with reduced HJI residuals, is evidence of learning; the zero terminal
error itself is imposed by the architecture and is not evidence of learning.

Performance remains uneven. At 1.1 m head-on, seed 0 predicts -1.225 instead
of -1.600 m/s. At 4 m crossing, seed 1 predicts -1.126 instead of -0.800 m/s.
This is why a single good head-on probe cannot approve the next horizon.

## Close-up rollout check

Start the pursuer at (0,0) heading east and the evader at (1.15,0) heading west,
both at 0.8 m/s. The collision threshold is 1 m, so the initial clearance is
0.15 m. Both learned policies collide at approximately 0.095 s, although the
initial predictions are positive: +0.02350 m / +0.00363 m.

These are false-safe predictions for the simulated learned-policy pair. They
are not a proof that the optimal evader cannot avoid collision. Integration
uses the existing dynamics and saddle controls with explicit Euler dt=0.001 s.
Halving dt to 0.0005 s preserves collision in both seeds; recorded minimum
separations differ by less than 1e-5 m. No physical state is clipped into the
training box; rollouts stop if they leave it.

## Why a low residual is still insufficient

At seed 0, X=8 m crossing, and 0.001 s remaining, the differential branch
`V_t+H` is 0.25157, while the obstacle branch `ell-V` is only 0.001051.
The minimum reports 0.001051 even though the initial slope is -1.052 rather
than -0.800 m/s. Near terminal time, the obstacle branch shrinks in proportion
to remaining time. This can make some incorrect derivatives inexpensive in
the current loss.

The 1.1 m head-on point has a different problem: its differential residual is
-0.37390 and is detected by the loss, but it is a locally underfit state.
Both weakly penalized slopes and local underfitting need attention.

## Next bounded step

Keep the same exact-terminal architecture, seeds, samples, 0.1 s horizon,
and validation checks. Test balancing the differential and obstacle branches
near terminal time. For s>0, multiplying the obstacle branch by 1/s preserves
the zero set of the VI; with this architecture `(ell-V)/s = N` can be computed
without a numerical division. This is a proposed optimization experiment,
not an implemented or validated fix. It may improve derivative learning but
does not by itself resolve sparse coverage of near-collision states.

Only after both seeds pass the physical checks should a separately bounded
0.25 s experiment be considered. No automatic horizon advancement is enabled.

## Artifacts and reproduction

- `output/exact_boundary_step1_20260920/manifest.json`: settings, thresholds,
  all validation metrics, probe values, and checkpoint locations.
- `output/exact_boundary_step1_20260920/visuals/learning_progress.gif`: both
  seeds' danger maps at every saved training stage.
- `output/exact_boundary_step1_20260920/visuals/seed0_joint_03000.gif` and
  `seed1_joint_03000.gif`: final near-collision world and relative-view rollouts.
- Every saved stage has a GIF and initial-frame PNG; zero-horizon stages are
  stationary snapshots. Vessel markers indicate heading, not hull dimensions.
- `visuals/rollouts.json`: per-frame values, poses, separations, and step checks.

```sh
../.venv/bin/python -m unittest test_controlled_tests -v
../.venv/bin/python exact_boundary_tests.py --device cuda --out output/new_exact_boundary_step1
../.venv/bin/python render_short_horizon.py --device cuda --study output/new_exact_boundary_step1
```

The runner refuses to overwrite an existing output directory or accept a
horizon above 0.1 s. Seven focused numerical/unit tests pass, including exact
terminal preservation after parameter changes and the physical time sign.
