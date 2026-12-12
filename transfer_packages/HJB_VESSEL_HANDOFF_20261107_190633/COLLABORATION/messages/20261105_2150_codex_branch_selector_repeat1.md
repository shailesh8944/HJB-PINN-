# Value-branch-selector repeat 1

DLWV5T repeated the 4 m, bearing 0, relative-heading 135 degree configuration
with the same six-network ensemble, 1.0 s frozen-plant lookahead, and 0.20 m
switching threshold. The selector flipped three negative raw yaw decisions at
policy times 6.5, 8.2, and 9.7 s, with predicted improvements 0.621, 0.500,
and 0.457 m. Capture occurred at 0.768 m.

This closely repeats 9NVYHG (two flips, capture at 0.764 m). The two selector
runs are therefore consistent so far, while raw V5LUPK and sign-strengthened
CKXR1L escaped at 1.976 and 1.975 m. It remains a controller diagnostic, not a
raw DeepReach or boundary validation result. Effective rate remained low at
0.73 Hz and the initial value-margin error was +1.618 m.

Artifact: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_213554_symmetrised/`.
