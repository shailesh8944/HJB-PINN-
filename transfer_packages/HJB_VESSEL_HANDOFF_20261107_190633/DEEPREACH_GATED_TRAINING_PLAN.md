# Gated 9D DeepReach training plan

## Current physics decision — 15 October 2026

The user explicitly confirmed the newer `train_overnight.py` dynamics as the
correct dynamics for ongoing neural-network training. Preserve the full
theta_anneal damping polynomial, coupled rigid-body-plus-added-mass matrix,
and effective-mass Coriolis terms used there. The uniform trainer, continuation
trainer, and validator all import that module. Do not switch to the separate
`Deep reachability/hydrodynamics.py` rigid-body-only Coriolis implementation or
the historical no-Coriolis experiments as a training-convergence workaround.

The periodic model passed 0.5 seconds. Its 131,072-point uniform recovery at
1.0 seconds exhausted 5,000 updates without passing; no promotion occurred.
Matched experiments identified a passing reweighted objective: half the VI loss
weight goes to uniform samples with both absolute yaw rates below 0.25 rad/s,
and half to the remaining samples. This changes loss weights, not sampling.
The 1.0-second candidate passed a separate 500-update 131,072-point hold and
three fresh validation seeds. See `DEEPREACH_TRAINING_DIAGNOSIS_20261015.md`.
That gated service stopped at 1.5 seconds on 15 October after failing uniform
VI; it did not advance. On 16 October, matched 500-update screens selected
smoothed auxiliary penalties for a bounded fixed-1.5-second recovery. The
recovery service was `hji9d-deepreach-smooth-aux-1p5-recovery.service`; it
completed all 3,000 additional updates without passing and stopped on 16 October.
The last accepted horizon for this progression remains 1.0 seconds. See
`DEEPREACH_1P5_RECOVERY_20261016.md` for results, the 3,000-update limit,
unchanged validation, and independent checks required before further gates.
Operational encounter probes remain at 2, 4, and 8 metres. The historical plan
below records earlier schedules, not permission to bypass current gates.

## Decision

Train the uniform-sampling DeepReach baseline in 0.5-second stages. Each stage
uses 2,500 updates to expand from the last accepted horizon and 2,500 updates
holding the new horizon fixed. The primary overnight model uses seed 0 and must
pass every held-out check after the hold. A failed gate stops the process before
the next horizon begins. Seed 1 is retained as the independent replication run
after the primary 20-second candidate is available.

The stopped continuous baseline checkpoint at 1.0 s is not accepted. It passed
the uniform residual check but failed seven encounter, inequality, and residual
checks, including the physically necessary 1.2 m head-on capture check.

## Historical evidence found in `Deep reachability/output`

| Horizon | Earlier result | Lesson |
|---:|---|---|
| 0.2 s | Uniform/near-boundary result was unstable; encounter replay passed two seeds | Average residual can hide a sparse encounter failure |
| 0.5 s | Both seeds passed after a full fixed-horizon hold | Always include a hold before promotion |
| 1.0 s | Initial method failed four global checks | Do not promote based on encounter slope alone |
| 1.0 s fixed | Both seeds passed after balancing structural terms and reducing hold LR | Revalidate after any correction |
| 2.0 s | Initial arrival failed narrowly; head-on hold passed both seeds | Arrival is not convergence |
| 3.0 s | Both seeds passed | Promotion supported |
| 4.0 s | Both seeds passed | Promotion supported |
| 5.0 s | Seed 0 passed; seed 1 required an additional hold, then passed | Both-seed rule caught an unstable stage |
| 8.0 s in the 10 s run | Failed badly and the run remained incomplete | Large horizon jumps are not trustworthy |

Those earlier successful stages used targeted encounter sampling and structural
penalties. The new experiment intentionally retains uniform sampling so it is a
clean DeepReach baseline; it must earn promotion independently.

## Checkpoint schedule

Proposed horizons are `0.5, 1.0, 1.5, ..., 20.0` seconds. The primary run writes
two immutable checkpoints at every horizon:

- `seed0_HHHHs_arrival.pt`: seed 0 when the curriculum first reaches the horizon
- `seed0_HHHHs_hold.pt`: seed 0 after the full-horizon hold
Each checkpoint has a matching `.validation.json`. Promotion uses only the
seed-0 `hold` result. The independent seed-1 run will use the same schedule and
gates after the primary candidate completes.

## Required pass checks

1. Exact terminal value and zero nuisance-state terminal gradients.
2. No false-safe samples inside the 1 m collision disk.
3. Correct initial time derivative on uniform and fixed encounter states.
4. Correct small-time finite difference on head-on, crossing, overtaking, and
   separating encounters at 2, 4, and 8 m. Very-short-range 1.1/1.2 m
   encounters are excluded from the operational promotion gate because they do
   not leave sufficient reaction time for the intended avoidance controller.
5. Mean HJI-VI error below 0.05 on independent uniform, head-on, and oblique
   heading sets.
6. 99th-percentile obstacle, time-monotonicity, and value-floor violations below
   0.01 m.
7. The head-on danger boundary remains clear of the 15 m training-domain edge.

These are engineering screening gates. Passing them does not by itself certify
the final safety controller; rollout validation remains required at the final
accepted horizon.
