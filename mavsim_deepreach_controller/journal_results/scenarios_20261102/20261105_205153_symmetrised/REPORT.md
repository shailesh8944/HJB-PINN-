# DeepReach MAVSim rollout

- Outcome: **not_captured**
- Initial separation: 4.000 m
- Minimum separation: 4.000 m at 0.20 s
- Final separation: 4.000 m
- Mean range rate: 0.000 m/s; closing intervals: 0.0%
- Pursuer velocity toward evader: 0.000 m/s; toward-evader intervals: 0.0%
- Initial/final value: 1.3236 / 2.9950
- Receding-horizon extension: False
- Pursuit-guard samples: 0
- Domain-exit samples: 0
- RPM saturation events: 0

This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.

![Trajectories](trajectories.png)

![Time series](timeseries.png)