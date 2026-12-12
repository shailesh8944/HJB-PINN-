# Offline 10-second training

## Status

The code is ready, resumable, and smoke-tested. The final method passes all 11
checks across two seeds at both 1 s and 2 s. The 10 s run is the next experimental
stage and still requires checkpoint review before its result is treated as a
validated safety model.

## Start

From the repository directory:

```sh
nohup ./run_exact_replay_10s.sh > output/exact_replay_10s_launcher.log 2>&1 &
```

The trainer uses two seeds, 100,000 updates, batch 2,048, a 50,000-update
curriculum to 10 s, and a 50,000-update full-horizon hold. It saves every 5,000
updates. The proven sampler is 40% uniform, 25% near-boundary, 25% encounter
replay covering 1.01-1.6 m and 4-8 m, and 10% broad head-on residual samples.
It uses structural tail weight 0.5 and reduces learning rate from 1e-4 to 3e-5
during the full-horizon hold.

## Resume

```sh
RESUME=1 nohup ./run_exact_replay_10s.sh > output/exact_replay_10s_resume.log 2>&1 &
```

Checkpoints include model, optimizer, and random-generator state. The manifest
is written atomically after every checkpoint.

## Outputs

Training writes to `output/exact_replay_10s_production`. After completion the
launcher automatically generates:

- checkpoint validation metrics and manifest
- final danger maps for both seeds
- learning-progress GIF
- per-checkpoint policy rollout GIFs
- 2 m, 4 m, and 8 m rollout scenes
- constant-speed geometry animation
- paper-style comparison summary

The external streaming log is `output/exact_replay_10s_production.log`.
