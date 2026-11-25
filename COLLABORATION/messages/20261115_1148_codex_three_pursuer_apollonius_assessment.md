# Three pursuers, one evader: Apollonius-data assessment

## Claim

Three cooperating pursuers require a joint reach-avoid game, not three independently labeled pairwise games. The existing per-vessel state is six-dimensional (planar pose, surge, sway, yaw rate). Four vessels have 24 raw state dimensions; quotienting global SE(2) leaves 21, with time as a further network input. Capture by any P_i is the target. P1-P2, P1-P3, and P2-P3 contacts are separate unsafe events. One evader action responds to the full pursuer team.

An Apollonius circle is an equal-arrival geometric construction under simple motion and speed assumptions. Its boundary or enclosed area is useful for low-dimensional benchmark cases, sampling difficult formations, coordination features, and MPC warm starts. It is not the finite-horizon minimum-separation game value, optimal vessel control, or a safety certificate for the frozen inertial/turn-rate model. If speed ratio is one, the equal-arrival locus degenerates to a perpendicular bisector; do not force circle parameters through this case.

An MPC dataset optimizing E against fixed P controllers learns responses to those controllers. Likewise, a joint P optimizer against a fixed E learns responses to that E. Approximate minimax labels require alternating/joint response searches and independent exploitability audits; a frozen-opponent rollout is not an independently solved HJI teacher. The project already observed locally improving MPC labels and failed final policy gates.

## Evidence

- Local game and plant: `Deep reachability/Documents/PROBLEM_STATEMENT.md`; current two-pursuer proposal: `experiments/two_pursuer_plan_20261109/PLAN.md`.
- Saved MPC labels, correlation, and limitations: `experiments/mpc_dataset_visualization_20261113/REPORT.md`.
- Simple-motion Apollonius assumptions: Dorothy et al., https://arxiv.org/abs/2111.09205 .
- Cooperative intersection/area idea for faster simple-motion pursuers: Mammadov and Ranasinghe, https://arxiv.org/abs/2511.15036 .
- Reach-avoid with state constraints: Fisac et al., https://arxiv.org/abs/1410.6445 .
- Adversarial MPC supervision for HJI: Teoh et al., https://arxiv.org/abs/2510.18845 .

## Uncertainty

The owner's Apollonius implementation was not located in this repository by filename/content search. Its precise speed convention, handling of equal-speed vessels, and label generation are unknown. No new model or dataset was generated or tested here. Safety and capture radii for four vessels remain to be measured.

## Files changed

This handoff and `COLLABORATION/DECISIONS.md` only.

## Recommended next action

First define the geometric toy game's assumptions and compare its Apollonius labels with exact or high-resolution toy-game solutions. Then build a four-vessel frozen-plant simulation baseline with one evader action and joint pursuer collision checks. Use Apollonius features/sampling as an ablation. A bounded 21D HJI/MADR pilot should use joint safety-constrained rollouts, both-player held-out best responses, pursuer permutation tests when dynamics match, and strong simple baselines; do not launch production training while P8 is blocked.
