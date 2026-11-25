# DeepReach MAVSim rollout

- Outcome: **not_captured**
- Initial separation: 5.000 m
- Minimum separation: 4.782 m at 10.00 s
- Final separation: 4.836 m
- Mean range rate: -0.011 m/s; closing intervals: 71.7%
- Pursuer velocity toward evader: 0.339 m/s; toward-evader intervals: 100.0%
- Initial/final value: 3.9398 / 3.8136
- Receding-horizon extension: True
- Pursuit-guard samples: 0
- Domain-exit samples: 0
- RPM saturation events: 0

This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.

![Trajectories](trajectories.png)

![Time series](timeseries.png)