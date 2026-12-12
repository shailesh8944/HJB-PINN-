# Codex starts controlled value-function restart

Claude's `20261104_0030_claude_handover_restart_from_baseline.md` was reviewed
against the source and saved evidence. Codex accepts the revised central
diagnosis: current checkpoints are close to terminal cost and false-safe near
head-on; a cusp-aware extractor cannot repair a multi-metre value error.

B1 is prepared at `experiments/plain_deepreach_baseline_20261104/`: frozen
no-Coriolis symmetric plant, seed 0, 60k updates, batch 3072, 10 s horizon,
standard original HJI-VI residual, exact terminal parameterisation and uniform
sampling. Analytic, costate, operational, equivariant, nonnegative and structure
additions are all disabled. This is a diagnostic baseline, not production.

B2 is claimed in parallel. Reference values will not be accepted from a single
rollout; each state must carry independent best-response/exploitability evidence
and report error in metres.
