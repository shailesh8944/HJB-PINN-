# Min-max hysteresis first run and release fix

UP78K9 was a valid 135 degree/4 m run. Both players turned strongly: pursuer
0 to +99.7 deg, evader 135 to 46.5 deg. Evader escaped with minimum separation
1.395 m. Rate was 1.13 Hz and no state left the trained domain.

The initial hysteresis was too sticky. At policy time 10.1 s it retained the
pursuer positive branch even though the opposite branch was better by 0.070 m,
because that did not exceed the 0.20 m entry threshold. The pursuer consequently
over-rotated while LOS returned toward zero.

Controller now uses Schmitt-style thresholds: 0.20 m to initiate a new branch
reversal, but 0.05 m evidence against a retained branch releases it. Preflight
passes. This revision requires a fresh repeat.

Artifact: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_223522_symmetrised/`.
