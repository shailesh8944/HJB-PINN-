# Step 3: near-boundary sampling setup

## Purpose

Step 2 improved average time-slope learning, but both seeds still failed the
near-collision head-on probe at 1.1 m separation. Step 3 keeps the horizon at
0.1 s and tests whether training on more near-boundary states fixes that local
failure without relaxing any validation checks.

This is still a controlled short-horizon test. Both seeds passed the unchanged
checks and correctly classify the final 1.15 m closed-loop collision as danger.

## Controlled change

Keep:

- exact terminal enforcement, `V=ell+t*N`
- `time_balanced` residual
- 0.1 s horizon
- two seeds, 3,000 updates, batch 2,048
- unchanged validation limits from Step 2

Change only training-state sampling:

- `--sampling near_boundary_mixture`
- `--boundary-fraction .5`

Half of each training batch remains uniform. The other half samples a
near-boundary annulus from 1.01 m to 1.6 m, with small bearing and heading
variation around the head-on case. This is not slope supervision; it only
changes where the residual is sampled.

## Commands

Smoke test already passed on CPU:

```sh
../.venv/bin/python exact_boundary_tests.py \
  --device cpu \
  --steps 20 \
  --batch 128 \
  --seeds 0 \
  --residual time_balanced \
  --sampling near_boundary_mixture \
  --boundary-fraction .5 \
  --out output/exact_boundary_step3_near_boundary_smoke_20260920
```

Full bounded GPU comparison completed in 37.7 seconds:

```sh
../.venv/bin/python exact_boundary_tests.py \
  --device cuda \
  --residual time_balanced \
  --sampling near_boundary_mixture \
  --boundary-fraction .5 \
  --out output/exact_boundary_step3_near_boundary_20260920_gpu2
```

Then render comparison visuals:

```sh
../.venv/bin/python render_short_horizon.py \
  --device cuda \
  --study output/exact_boundary_step3_near_boundary_20260920_gpu2 \
  --baseline-study output/exact_boundary_step2_balanced_20260920
```

## GPU repair

The RTX A4000 and matching 595.71.05 kernel module were present, but the
isolated runtime did not expose `/dev/nvidia*`. Running
`nvidia-modprobe -u -c=0` in the GPU-visible host environment restored the
device nodes. PyTorch then reported
one NVIDIA RTX A4000 and completed the run normally.

## Result

Both seeds passed all 11 unchanged checks at update 3,000. Step 2 had passed
9/11 for both seeds. The maximum held-out encounter slope error improved from
0.401 to 0.186 m/s for seed 0 and from 0.219 to 0.191 m/s for seed 1. On the
additional near-boundary set, mean slope errors were 0.0081 and 0.0112 m/s,
with zero 99th-percentile obstacle or monotonicity violation.

The result is eligible for a next-horizon experiment according to the original
validation gate. The independent 1.15 m policy rollout collides at about 0.093 s,
with fine-step minimum separations of 0.99921 m and 0.99974 m. This is expected:
the final models assign the initial state values -0.01266 and -0.01132, correctly
classifying it as danger. In Step 2 the corresponding values were +0.02421 and
+0.01056, so those models were falsely safe even though their rollouts collided.
Step 3 fixes that sign/classification error.

The original failed-start folder is retained as diagnostic evidence and contains
no checkpoints. The completed run is in
`output/exact_boundary_step3_near_boundary_20260920_gpu2`.

## Success criterion

The validation success criterion was met. The next bounded experiment should
retain this sampling and residual recipe and extend only the horizon to 0.2 s.
No artificial collision margin is needed: forcing this physically dangerous
1.15 m state to remain safe would change the target HJI problem.
