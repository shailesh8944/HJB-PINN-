# DeepReach MAVSim rollout

- Outcome: **not_captured**
- Initial separation: 4.000 m
- Minimum separation: 3.908 m at 9.90 s
- Final separation: 3.908 m
- Mean range rate: -0.009 m/s; closing intervals: 90.9%
- Pursuer velocity toward evader: 0.255 m/s; toward-evader intervals: 100.0%
- Initial/final value: 3.0056 / 2.9077
- Receding-horizon extension: False
- Pursuit-guard samples: 0
- Domain-exit samples: 0
- RPM saturation events: 0

This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.

![Trajectories](trajectories.png)

![Time series](timeseries.png)