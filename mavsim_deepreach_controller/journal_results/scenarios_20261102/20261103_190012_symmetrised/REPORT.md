# DeepReach MAVSim rollout

- Outcome: **captured**
- Initial separation: 5.000 m
- Minimum separation: 0.232 m at 9.80 s
- Final separation: 0.232 m
- Mean range rate: -0.485 m/s; closing intervals: 100.0%
- Pursuer velocity toward evader: 0.238 m/s; toward-evader intervals: 100.0%
- Initial/final value: 3.6156 / -0.7533
- Receding-horizon extension: False
- Pursuit-guard samples: 0
- Domain-exit samples: 0
- RPM saturation events: 0

This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.

![Trajectories](trajectories.png)

![Time series](timeseries.png)