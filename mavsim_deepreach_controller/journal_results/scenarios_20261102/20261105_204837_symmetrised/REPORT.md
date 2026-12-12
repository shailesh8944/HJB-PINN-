# DeepReach MAVSim rollout

- Outcome: **not_captured**
- Initial separation: 3.000 m
- Minimum separation: 1.125 m at 9.50 s
- Final separation: 2.002 m
- Mean range rate: -0.080 m/s; closing intervals: 66.7%
- Pursuer velocity toward evader: 0.072 m/s; toward-evader intervals: 71.4%
- Initial/final value: 0.9492 / 1.0021
- Receding-horizon extension: False
- Pursuit-guard samples: 0
- Domain-exit samples: 0
- RPM saturation events: 0

This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.

![Trajectories](trajectories.png)

![Time series](timeseries.png)