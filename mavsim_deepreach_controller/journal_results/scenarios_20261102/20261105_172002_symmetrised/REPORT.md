# DeepReach MAVSim rollout

- Outcome: **not_captured**
- Initial separation: 5.000 m
- Minimum separation: 2.320 m at 12.40 s
- Final separation: 2.962 m
- Mean range rate: -0.144 m/s; closing intervals: 84.2%
- Pursuer velocity toward evader: 0.160 m/s; toward-evader intervals: 94.7%
- Initial/final value: 0.9257 / 1.9624
- Receding-horizon extension: False
- Pursuit-guard samples: 0
- Domain-exit samples: 0
- RPM saturation events: 0

This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.

![Trajectories](trajectories.png)

![Time series](timeseries.png)