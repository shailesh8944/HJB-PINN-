# First dual-player value-branch-selector MAVSIM run

ZW0CY7 used the same 135 degree, 4 m, zero-speed geometry and six-network
ensemble. Both players used 1.0 s frozen-plant lookahead with a 0.20 m switch
threshold; pursuer minimizes future V and evader maximizes it. No LOS guard,
yaw-strength layer, or danger assist was enabled.

The evader selector reversed two positive yaw commands at policy times 3.8 and
6.0 s, with predicted benefits +0.553 and +0.704 m. The evader then turned from
135.0 to 95.5 degrees. The pursuer selector reversed two commands at 8.1 and
10.6 s. The evader escaped: minimum separation 2.401 m, compared with capture
at 0.764/0.768 m in the two pursuer-only selector runs. Initial predicted
margin +1.377 m versus realized +1.401 m (error -0.024 m).

Important confound: dual lookahead reduced effective control rate to 0.51 Hz
(pursuer-only 0.70--0.73 Hz; raw about 1.58 Hz). This is a promising behavioral
diagnostic, not proof of game-optimal control or a fair rate-matched A/B test.
The next engineering step is to batch the four candidate value evaluations and
avoid repeated dynamics propagation before collecting repeats.

Artifact: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_214145_symmetrised/`.
