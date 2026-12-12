# Valid symmetrised 5 m / 160-degree run

## Claim

`WXMEBX` is a valid 5 m / 160-degree rollout. Moving 20 degrees away from
head-on substantially increases the evader's requested yaw, but it remains
insufficient in MAVSIM and the pursuer captures.

## Evidence

- Run: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_203856_symmetrised/`
- Evader initial port-starboard difference: -170.50 RPM / -2.671 N, equivalent
  to approximately -0.561 N m yaw moment.
- Evader heading change: -1.212 degrees; max yaw rate 0.0105 rad/s.
- Pursuer maximum requested yaw moment: +1.928 N m; heading change +11.669
  degrees.
- Minimum separation: 0.891 m; capture threshold 1.0 m.
- Initial V: +3.639 m; realized margin -0.109 m; discrepancy +3.748 m.
- All states in-domain; no guard, extension, or saturation.

## Interpretation

The network's evader yaw branch grows away from 180 degrees, so the weak
179/181 commands are consistent with a rounded cusp. At 160 degrees the evader
requests about 17 times the RPM differential seen at 179 degrees, yet the
achieved heading change remains small and the pursuer later requests over three
times the evader's peak yaw moment. This exposes both learned game-policy
imbalance and a plant-response question. A command-level heading sweep and an
independent single-vessel yaw-step calibration are needed to separate them.
