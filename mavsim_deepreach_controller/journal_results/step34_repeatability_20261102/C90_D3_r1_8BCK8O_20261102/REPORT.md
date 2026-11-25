# DeepReach MAVSim rollout

- Outcome: **not_captured**
- Initial separation: 3.000 m
- Minimum separation: 1.990 m at 7.90 s
- Final separation: 2.110 m
- Mean range rate: -0.093 m/s; closing intervals: 81.8%
- Pursuer velocity toward evader: 0.195 m/s; toward-evader intervals: 100.0%
- Initial/final value: 1.8148 / 1.1163
- Receding-horizon extension: False
- Pursuit-guard samples: 0
- Domain-exit samples: 0
- RPM saturation events: 0

This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.

![Trajectories](trajectories.png)

![Time series](timeseries.png)