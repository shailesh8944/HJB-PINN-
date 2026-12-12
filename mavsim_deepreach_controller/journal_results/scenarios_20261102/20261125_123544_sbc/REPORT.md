# DeepReach MAVSim rollout

- Outcome: **not_captured**
- Initial separation: 4.000 m
- Minimum separation: 1.100 m at 12.20 s
- Final separation: 1.178 m
- Mean range rate: -0.197 m/s; closing intervals: 81.8%
- Pursuer velocity toward evader: 0.314 m/s; toward-evader intervals: 100.0%
- Initial/final value: 0.6204 / 0.1564
- Receding-horizon extension: True
- Pursuit-guard samples: 0
- Domain-exit samples: 0
- RPM saturation events: 0

This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.

![Trajectories](trajectories.png)

![Time series](timeseries.png)