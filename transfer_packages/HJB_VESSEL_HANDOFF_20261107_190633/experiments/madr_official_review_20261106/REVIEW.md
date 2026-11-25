# MADR two-player primary-source review

Official project https://land-dev.github.io/madr/ links to https://github.com/smlbansal/deepreach/tree/robust_DeepReach_MPC . Read-only checkout pinned to78ba2725b9513d99205dfbede6d5f0a45e22482e. Paper https://arxiv.org/html/2510.18845v1 . No training launched.

## Confirmed code behavior and comparison

- utils/dataio.py RobustReachabilityDataset.generate_MPC_dataset constructs two RobustMPC instances, swapping policy and sampled-player roles; concatenates their datasets. Our separation of players is conceptually aligned.
- utils/MPC.py RobustMPC.rollout_dynamics samples Gaussian sequences, retains zero perturbation for candidate0, bounds actions using system-specific functions, evaluates the opponent on each candidate state, and integrates nonlinear dynamics. Our core mechanism is aligned but our actuator ellipse belongs to our vessel problem.
- Official exact-model gradient weighting (experiments/experiments.py1132–1168) uses mean absolute parameter gradients, exponential moving average .9/.1, importance factor, denominator epsilon1e-16, cap1e5. Our fixed weight10 is a material deviation; the optional L2 implementation is also not identical to this released code.
- Official dataset_refinement1170–1221 uses the current model and continuous curriculum progression; at terminal refinement it enables special fine-tuning and reduces LR to1e-6. Our separately frozen previous-stage terminal models, fixed short stage budgets, and disabled fine-tuning differ.
- Official MPC.get_batch_data27–100 extracts rows strictly before first minimum, excludes initial-minimum trajectories, filters state-range/NaN rows. Our always-keep-initial rule, equal-parent weighting and hard physical-payoff range rejection are custom choices. The latest run stopping on a payoff-range exception is therefore not a demonstration of official MADR failure.
- Our reflection averaging and nonnegative softplus correction are custom architecture restrictions. Matching SIREN width alone does not reproduce the model parameterization.
- Official RobustMPC.rollout_dynamics702–792 sets opponent query time to rollout_horizon*dt and decrements it each step. Paper SectionIII-B describes fixing opponent-gradient query time at current curriculum time. These are not visibly identical; reconcile call path/history before claiming exact paper reproduction. Our clamp of remaining time is another choice.
- Official Dubins6D2042 onward defaults velocity .6, while the paper benchmark reports .5. Training state range has a buffer beyond physical box bounds; do not conflate them. The provided shell examples do not give a complete matching published Dubins command. The drone command also differs from the publication and includes a broken line break in an option. Do not execute run_experiment.sh wholesale.

## Decision and next action

MADR two-player reproduction takes priority over the single-player benchmark and over the bespoke lookahead comparison. Keep prior artifacts. Reconstruct and freeze a Dubins6D configuration using the paper and official code, explicitly recording unspecified parameters and paper/code differences. Validate both-player data collection and gradient weighting with the official dynamics before the full budget. Retain raw MADR separately from MADR-FOLLOW so policy assistance cannot be mistaken for raw value-gradient performance. A benchmark reproduction should precede adapting only dynamics, constraints and boundary to the ASV. Do not promise exact reproduction while author settings remain unresolved.

No training was started during this review. The single-player checkout from the interrupted turn was only downloaded and remains unused. No messages sent to authors.

## Critical full-horizon code-path finding

RobustMPC.get_opt_trajs494–518 sets horizon=ceil(T/dt) and incremental_horizon=ceil((T-t)/dt). It first performs incremental warm-start refinements using learned terminal cost. warm_start_with_policy570–587 then rolls the learned policy through the remaining horizon. get_control_and_disturbance589–600 subsequently calls rollout_dynamics with rollout_horizon=self.horizon, i.e. full T, during final search refinements. get_opt_trajs returns boundary values on that full trajectory, and get_batch_data extracts labels from them. Thus the released direct robust implementation is NOT merely an always-.2-second physical rollout plus neural terminal label. Our SectionIII generator was materially different. Earlier explanations conflated refinement interval with total explicit rollout length. Reproduction must preserve this full path before testing a shortened approximation.
