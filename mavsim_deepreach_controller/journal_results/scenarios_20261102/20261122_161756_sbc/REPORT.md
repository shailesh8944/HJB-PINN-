# DeepReach MAVSim rollout

- Outcome: **captured**
- Initial separation: 4.000 m
- Minimum separation: 0.829 m at 12.00 s
- Final separation: 0.954 m
- Mean range rate: -0.217 m/s; closing intervals: 81.8%
- Pursuer velocity toward evader: 0.300 m/s; toward-evader intervals: 100.0%
- Initial/final value: 0.3338 / -0.0675
- Receding-horizon extension: True
- Pursuit-guard samples: 0
- Domain-exit samples: 0
- RPM saturation events: 0

This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.

![Trajectories](trajectories.png)

![Time series](timeseries.png)