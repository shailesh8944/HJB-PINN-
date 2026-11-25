# MAVSIM MADR diagnostic: 4 m head-on

Completed one live cloud-MAVSIM self-play run using saved seed1 stage4_step8000. Both players use the same value network, intrinsic reflection, raw gradient controls. Fixed 1.3 s rolling query over 15 s of active control, 3 s zero-command warmup. No guidance or yaw assistance. Training normalization remains 1.5 s. This is diagnostic, not a production acceptance.

## Observations

- Initial separation 4.000 m; capture radius 1 m first crossed at sampled policy time 9.0 s.
- Minimum sampled separation 0.00367 m at 10.5 s; vessels subsequently pass each other. This is capture by the game's distance definition, not evidence of physical collision simulation.
- 48 active samples, last at14.8 s; completion subsequently logged and controller container stopped.
- No logged domain exits; remaining time stays1.3 s.
- Effective callback rate3.20 Hz, maximum simulation-time sample gap0.4 s; median inference79.99 ms. Nominal10 Hz was not achieved.
- Both vessels initially remain nearly straight. Through first sampled capture maximum absolute yaw commands are0.02075 Nm pursuer and0.31582 Nm evader.

## Interpretation

The pursuer captures in this run; evasion is unsuccessful. This does not establish either player's optimality. Exact head-on with reflection symmetry makes a smooth invariant network's odd-direction derivatives zero at the symmetric state (heading pi is equivalent to minus pi). A deterministic smooth policy can therefore remain straight until perturbations grow. This is a plausible contributor, not proof of the sole cause. Offset/mirrored scenarios are required to distinguish symmetry behavior from general steering failure. Short lookahead and plant mismatch also remain possible contributors.

Initial V=2.0226 m is a prediction for the next1.3 s, not the entire15 s encounter; capture9 s later does not alone contradict that finite-horizon prediction. Repeatedly querying a finite-horizon network does not establish indefinite safety.

## Export and runtime

Added schema1 export support to existing exporter, intrinsic-reflection enforcement and float64 normalization in NumPy runtime. Added explicit rolling/countdown clock and query horizon options, retaining countdown default and checkpoint normalization. New model filename leaves old model artifacts intact. Export parity on64 states against double precision PyTorch: maximum value1.26e-13, gradient3.15e-14, control2.42e-13. Synthetic control-loop preflight passed before session use. Source snapshot and checkpoint SHA are retained.

## Next conditions

1. Repeat exact4 m head-on with identical velocities to assess repeatability.
2. Mirror pair at4 m with lateral offsets +0.2 m and -0.2 m, matched initial velocities.
3. Crossing +45/-45 and90 degrees at matched separation.
4. Head-on3/6/8 m, then matched initial surge0.4/0.8 m/s where configurable.

Each reset requires its fresh controller code and exact initial configuration. Log capture time, sampled minimum separation, both yaw commands/rates, domain exits and callback rate. Do not compare uncontrolled geometry or velocity changes as a model improvement. Live simulator configuration/plant fidelity is not independently established by this run. The backend was https://mavsim.mavlab.in.
