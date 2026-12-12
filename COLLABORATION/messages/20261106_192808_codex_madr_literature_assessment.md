# MPC literature assessment — proposed diagnostic, no launch

Claim: retain the value-network family and evaluate adversarial MPC supervision in a separate non-deployment pilot. This is a proposal, not demonstrated improvement or a change to production gates.

Evidence: Feng, Qiu, Bansal, Bridging Model Predictive Control and Deep Learning for Scalable Reachability Analysis (RSS 2025), https://arxiv.org/abs/2505.03830 addresses single-player supervision. Teoh et al., MADR: MPC-guided Adversarial DeepReach, https://arxiv.org/html/2510.18845v1 addresses two-player games using separate sampled improvements of each player against current value-gradient feedback from its opponent, alongside HJI supervision. PDE training precedes first MPC data collection. Distinguish the separate MADR-FOLLOW controller from raw gradient control.

Proposed project adaptation: same frozen vessel dynamics, elliptical controls, min-over-time separation payoff and raw HJI deployment. Compare matched PDE-only and adversarial-MPC-supervised runs on 0.5, 1.0, 1.5 second stages, multiple seeds, independent both-player evaluation and explicit stage acceptance. This schedule is our proposal, not a paper prescription.

Uncertainty: finite sampled responses against learned opponents are approximate training targets, not independently verified truth or certified minimax bounds. Existing production teacher gates remain binding; an alternate diagnostic must explicitly document this distinction. MPC supervision cannot by itself remove the zero odd derivatives of a smooth exactly symmetric network at invariant head-on states or resolve MAVSIM plant/control-rate mismatch. Readiness defects remain as documented in experiments/pretraining_readiness_audit_20261106/REPORT.md.

Files changed: this append-only handoff only. No implementation changes or training launched.

Next action: repair readiness defects in a versioned successor and specify the matched short-horizon ablation and independent both-player gates before the non-deployment pilot. Production remains blocked.
