# Controlled HJI tests, 20 September 2026

## Result

Sixteen short joint-training runs (eight variants, two seeds) completed on the
RTX A4000. None learned a validated HJI solution. The paired terminal-only
control and PDE-weight sweep provide evidence that joint PDE optimization
damages the learned terminal geometry on the head-on slice. Output scaling,
lower learning rate, and an earlier full-horizon hold did not solve this in the
tested budget. A 100x smaller PDE weight reduces forgetting but leaves the
initial time slope incorrect.

These are new diagnostic experiments, not a claim that every hyperparameter
choice or longer run will fail. They do not establish the true 20 s danger set.

## Protocol

- Two seeds, original 512-wide / three-hidden-layer direct SIREN, uniform states.
- 4,000 pretraining updates for each seed and output parameterization.
- Each joint branch starts from its corresponding saved pretraining endpoint,
  including its Adam state; matched branches see identical training samples.
- 1,200 joint updates; 2,048 states per loss per update; 2 s maximum horizon.
- Raw versus affine-scaled output `V=10+20*N`, matched physical initialization;
  the complete scaled loss is divided by 20.
- Original learning rate 1e-4 versus gentle transition 1e-5.
- Full-horizon hold reaches 2 s at update 600; ordinary curriculum at the end.
- PDE weights before pretraining: 35.7813 (seed 0), 33.5668 (seed 1).
- The follow-up weight tests reuse the SAME scaled pretraining endpoints and
  Adam states as the scaled gentle branch, with weights divided by 10 or 100,
  or zero for the terminal-only control.
- A held-out, fixed-seed set is used throughout. Collision coverage uses 1,024
  positions uniformly in the disk r<=0.95 m, away from the zero-level boundary,
  on the exact head-on slice. Coverage should be 100% at terminal time.
- The reference initial remaining-time derivative at X=4 is -1.6 m/s.

Training took 105.3 s for the initial comparisons and 52.8 s for the weight
study, excluding visualization. GPU visibility requires running outside the
desktop tool sandbox; the NVIDIA driver itself works.

## Final measurements

Each cell reports seed 0 / seed 1. Terminal error is the mean absolute value
error across the head-on XY slice in the original [-15,15]^2 box.

| Variant | Terminal error [m] | Inner collision coverage | Initial time slope [m/s] |
|---|---:|---:|---:|
| Raw, original LR | 0.537 / 0.442 | 0% / 0% | -0.579 / -0.425 |
| Raw, gentle LR | 0.332 / 0.338 | 0% / 0% | -0.290 / -0.284 |
| Scaled, original LR | 0.572 / 0.616 | 0% / 0% | -0.621 / -0.483 |
| Scaled, gentle LR | 0.361 / 0.334 | 0% / 0% | -0.308 / -0.199 |
| Scaled, gentle LR, horizon hold | 0.354 / 0.321 | 0% / 0% | -0.236 / -0.128 |
| Scaled, gentle LR, PDE weight /10 | 0.310 / 0.291 | 0% / 3.6% | -0.156 / -0.114 |
| Scaled, gentle LR, PDE weight /100 | 0.123 / 0.147 | 54.7% / 73.2% | +0.061 / +0.033 |
| Terminal-only control | 0.029 / 0.019 | 100% / 100% | +0.586 / -0.374 |

The scaled pretrained models started with 92.8% / 100% inner collision
coverage. The original-weight PDE branches erased that coverage. Terminal-only
continuation retained it, but its time behavior is unconstrained and is NOT a
solution. The /100 branches also fail the slope check despite better coverage.

The first raw pretraining endpoints themselves were imperfect, which limits
any inference about a fully converged pretraining endpoint. These tests use
smaller batches and many fewer updates than the previous production run.
Two seeds give reproducibility evidence, not a statistical confidence bound.

## How to view the results

The interactive encounter view contains the straight-motion geometric reference,
the previous 100k-update model, the pretraining checkpoints, and all saved
joint-training stages for seed 0. Choose initial separation 2, 4, or 8 m, a
saved stage, and step or play its frames. Numerical curves include both seeds.

The left view shows both vessels in world coordinates. The right view fixes
the pursuer at the origin and recomputes the model's danger mask for the
CURRENT relative heading, velocities, yaw rates, and remaining time. Red is
the predicted danger set; the dashed 1 m circle is the actual collision set.
An empty red mask in a failed checkpoint does not mean the encounter is safe.
Hull markers indicate position and heading, not measured hull dimensions.

Every displayed checkpoint has a standalone GIF and initial-frame PNG in
`output/controlled_hji_20260920/visuals/`. Zero-horizon pretraining stages are
stationary snapshots because there is no elapsed time to simulate. The
`00_headon_geometry.gif` reference demonstrates the 8 m / 4.375 s straight
constant-speed case; it is not an optimized trajectory.

Learned-policy trajectories use the existing drift and saddle controls with
explicit Euler at dt=0.01 s. They stop at collision, horizon, or exit from the
training box. The final branches are also tested at dt=0.005 s from separation
2 m; comparisons are stored as `step_check` in `visuals/scenes.json`.
This step check does not certify a policy or prove an optimal game outcome.

For the eight final seed-0 branches, halving dt preserved the collision outcome
from 2 m; differences in the recorded minimum separation were below 0.009 m.
The previous 100k-update model predicts V=7.712 m from 8 m separation with
20 s remaining, yet its learned-policy rollout collides at about 5.50 s. This
is a failure of the learned value/policy combination, not proof that collision
is inevitable under the true optimal evader policy.

## Recommended next experiment

Do not promote any of these checkpoints to a long production run. First test
a boundary-preserving formulation against this soft-boundary baseline, with
the same dynamics, samples, seeds, and physical checks. Exact enforcement of
`V(z,0)=ell(z)` directly removes the demonstrated forgetting mechanism and
also fixes the terminal velocity derivatives. It does NOT guarantee accurate
positive-horizon values; short-horizon evolution must still be learned and
checked. This would be an explicit departure from the original direct-output
paper-method constraint and has not been introduced here.

An alternative retaining soft boundaries is a separate controlled experiment
with terminal-region sampling and derivative validation. More capacity or
another unchanged long run is not supported by the present evidence.

## Reproduction

From this directory, choose NEW output directories for each run:

```sh
../.venv/bin/python -m unittest test_controlled_tests -v
../.venv/bin/python controlled_tests.py --device cuda --out output/new_controlled_study
../.venv/bin/python run_weight_tests.py --device cuda --pretraining-study output/new_controlled_study --out output/new_weight_study
../.venv/bin/python render_controlled_tests.py --device cuda --study output/new_controlled_study --extra-study output/new_weight_study --prior output/out_hji_deepreach_paper_v2/ckpt_0099999.pt
```

Machine-readable settings, per-stage metrics and absolute checkpoint paths are
in each study's `manifest.json`. Each checkpoint retains its optimizer state,
experiment configuration, validation metrics, and sampled training history.
The production trainer, launcher edits, and old checkpoints are preserved.
