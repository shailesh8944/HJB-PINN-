# Step-34 MAVSIM repeatability experiment

## Purpose

Repeat previously tested conditions while the independent costate solver runs. This experiment measures the behavior of the original step-34 DeepReach policy in MAVSIM. It does not modify or consume the costate-pilot process.

## Fixed controller configuration

- Model: `model_step34.npz`
- Model source: original no-Coriolis step-34 `joint_30000.pt`
- Control: raw learned Isaacs action
- Pursuit guard: disabled
- Warm-up: 3.0 s with zero command
- Active finite horizon: 10.0 s
- Receding-horizon extension: disabled
- Controller rate: 10 Hz
- Capture radius: 1.0 m
- Vessels: `sookshma_01` pursuer, `sookshma_02` evader

## Cases and repetitions

| Case | Initial relative position | Pursuer heading | Evader heading | Repeats |
|---|---|---:|---:|---:|
| H4 | evader 4.0 m directly ahead | 0 deg | 180 deg | 3 |
| C90 | evader 4.0 m directly ahead | 0 deg | 90 deg | 3 |

Each repetition must use a newly reset simulation and a fresh controller code. Initial position, heading, and near-zero velocity must be checked before commands begin.

## Recorded outputs

For every repetition preserve the raw controller CSV and compute:

- initial, minimum, and final separation;
- first capture time, if any;
- value-function history;
- pursuer velocity projected toward the evader;
- closing-range fraction;
- both vessels' thrust/RPM commands;
- velocity-domain exits and RPM saturation;
- trajectory and time-series figures.

No unsuccessful run may be discarded. Connection failures are recorded separately from physical outcomes.

## Acceptance language

These are functional simulator repeatability trials. MAVSIM and the training plant are not identical, and the original checkpoint is not a safety-certified model. A consistent outcome across three repeats supports reproducibility of the observed controller behavior; it does not independently certify the learned capture boundary.
