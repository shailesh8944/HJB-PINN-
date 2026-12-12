# Section III review of owner-provided MPC paper

Claim: the current pilot is a simplified two-player adaptation, not a reproduction of the complete Section III protocol in Feng/Qiu/Bansal 2505.03830v1. The owner requests closer literature alignment before further training changes.

Evidence: visually inspected PDF pages 3–5, Section III, Algorithms 1–2, Remarks 1–3 and Eqs. 8–13 in /home/dcf/2505.03830v1.pdf; settings checked in IV-C. Also inspected official DeepReach_MPC branch utils/MPC.py and experiments/experiments.py via raw.githubusercontent.com. Downloaded read-only copies are in tmp/pdfs/mpc_section3/.

Confirmed paper features:
- Uniform initial state/time samples; Gaussian perturbations around the current nominal control sequence; include incumbent and retain best sample, not averaged control. Source uses per-time-step perturbations and dynamics-specific variance, followed by control-range clipping.
- Generate additional labels from the chosen trajectory using suffix minimum costs; restrict intermediate labels to the prefix before the minimum is reached. Correct remaining-time indexing is essential for our negative-time representation.
- Single-player MPC-supervised pretraining, followed by joint PDE/data temporal curriculum, followed by false-safe-focused fine-tuning with a smaller learning rate.
- Curriculum trigger at HR, extending the represented horizon while keeping the effective MPC lookahead short and incorporating the learned terminal value. Code also rolls out the learned policy to construct a nominal continuation.
- Paper Algorithm 2 uses a smoothed ratio of parameter-gradient norms to balance data and PDE losses. Current official exact-boundary code uses mean absolute gradients, a configurable importance coefficient, denominator epsilon, and a weight cap. These must be documented rather than conflated.
- Fine-tuning Eq.12 uses a special branch when Vtheta >= 0 and target < 0, including a Vtheta factor. Section III-C separately verifies a probabilistically corrected safe set.
- IV-C settings: dt=.02 s, 100 candidates, 10 refinements, HR=.2 s. These are substantially larger search settings than our 48 x 3 pilot with .05 s integration/control updates.

Current differences: three-segment controls; initial-state labels only; three discrete target times; entire short-horizon rollouts, no learned terminal bootstrapping; no policy-generated nominal initialization; constant data weight10; no dedicated false-safe fine-tuning. The current pilot uses 768 paired labels refreshed every500 updates after PDE warmup, and replaces rather than accumulating the current set. Its outcome cannot be presented as failure/success of the complete published recipe.

Proposed next priorities: trajectory-derived labels and continuous time coverage; per-step search with policy nominal plus Gaussian exploration; gated short-lookahead terminal-value refinement; then separately ablate gradient balancing and false-safe fine-tuning. Keep the two-player MADR adaptation: sample each player against the other's frozen feedback. Do not blindly copy single-player supervised pretraining while the opponent policy is uninitialized. Preserve the thrust ellipse (do not copy box clipping), independent checks, and the exact-symmetry caveat. Existing gradient-balancing failure with restricted labels is a reason to ablate, not proof that the published method cannot work. New code or training not launched during this review.

Uncertainty: finite search, suffix labels and learned terminal values remain approximate; they are not certificates of the feedback game. Bootstrapping can propagate errors, so accepted shorter horizons and independent full-rollout anchor checks are prerequisites. Exposed blind states must be treated as regression/validation data in subsequent designs.

Files changed: this append-only handoff; read-only extraction/rendering artifacts. No model, physics or training source changes.
