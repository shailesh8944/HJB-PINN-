# First MAVSIM value-branch-selector diagnostic

Run 9NVYHG used the six-network symmetrised ensemble with the audited frozen-
dynamics selector: 1.0 s lookahead, flip only for >0.20 m predicted value
improvement, no LOS guard, no yaw-strength layer. Detected geometry matched raw
V5LUPK: 4 m, bearing 0, relative heading 135 degrees.

The selector reversed two raw negative yaw decisions at policy times 4.7 and
6.3 s. Predicted improvements were 0.589 and 0.243 m. The pursuer then turned
positive and capture occurred at 0.764 m. Raw V5LUPK escaped with minimum
separation 1.976 m; sign-preserving strength CKXR1L also escaped at 1.975 m.

This is a promising controller diagnostic, not validation. Effective rate
fell from 1.58 Hz raw to 0.70 Hz because lookahead adds dynamics and two value
evaluations. The initial learned value predicted +1.317 m escape while realized
margin was -0.236 m, error +1.553 m. Online repeatability and derivative match
to the frozen plant remain unresolved. Repeat identical geometry several times
before attributing the outcome to the selector.

Artifact: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_211223_symmetrised/`.
