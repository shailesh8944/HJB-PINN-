# DeepReach MAVSim rollout

- Outcome: **not_captured**
- Initial separation: 5.000 m
- Minimum separation: 1.942 m at 13.70 s
- Final separation: 1.947 m
- Mean range rate: -0.222 m/s; closing intervals: 92.3%
- Pursuer velocity toward evader: 0.216 m/s; toward-evader intervals: 100.0%
- Initial/final value: 0.9257 / 0.9463
- Receding-horizon extension: False
- Pursuit-guard samples: 0
- Domain-exit samples: 0
- RPM saturation events: 0

This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.

![Trajectories](trajectories.png)

![Time series](timeseries.png)