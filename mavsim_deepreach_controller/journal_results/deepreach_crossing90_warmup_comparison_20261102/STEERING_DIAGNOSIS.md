# Pursuer steering diagnosis

The visual observation is correct: the pursuer followed an almost straight trajectory.

- In the 1 s warmup run, its heading changed by only -0.98° over cycle 1 and ended only +1.09° from its initial heading after 20 s. The total heading range was 9.56°.
- In the 3 s warmup run, its heading changed by -2.12° in cycle 1 and -31.25° by the end of cycle 2.
- The raw yaw command changed sign six times in cycle 1 and eight times in cycle 2 in the 1 s run, making its mean second-cycle yaw moment nearly zero (-0.0143 N m).
- The evader turned by roughly 197° in the 1 s run. Consequently, the 1.085 m near-capture arose mainly because the evader curved back toward the pursuer's near-straight path, rather than because the pursuer executed a convincing intercept turn.

This rules out using the near-capture as evidence of correct 90° pursuit behavior. The result instead diagnoses a control-gradient/action problem or strong cancellation in the learned pursuer yaw action at this encounter. Thruster allocation was active and produced differential RPM, so the issue is not an absence of commands. Further validation must examine the network gradient and Isaacs yaw action against an independently computed local game action before more physical experiments.
