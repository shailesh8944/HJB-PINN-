# DeepReach MAVSim rollout

- Outcome: **captured**
- Initial separation: 4.000 m
- Minimum separation: 0.175 m at 11.80 s
- Final separation: 1.356 m
- Mean range rate: -0.164 m/s; closing intervals: 78.6%
- Pursuer velocity toward evader: 0.102 m/s; toward-evader intervals: 78.6%
- Initial/final value: 0.4802 / 0.3552
- Receding-horizon extension: False
- Pursuit-guard samples: 0
- Domain-exit samples: 0
- RPM saturation events: 0

This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.

![Trajectories](trajectories.png)

![Time series](timeseries.png)