# Min-max selector with branch hysteresis

The batched dual selector now solves the four-candidate yaw game as a discrete
min-max: pursuer selects the yaw row with the smaller worst evader response;
the evader selects the higher-value column in that row. Within the 0.20 m
indifference band, each player retains its last confident absolute yaw branch
instead of reverting to the noisy raw costate sign. This targets the observed
run-to-run threshold instability without imposing an LOS direction.

The stateless min-max decision retains the prior screening result: held-out
restricted-oracle accuracy 90.09% versus raw 88.79%, final-grid unweighted
accuracy unchanged at 91.45%, and final margin-weighted score 94.23% versus
92.39%. Controller preflight passes. Live repeatability remains untested.

File changed: `mavsim_deepreach_controller/deepreach_controller.py`.
