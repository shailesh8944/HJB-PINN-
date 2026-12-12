# MPC target coverage ablation

Non-deployment only. Matched to `../madr_pilot_20261106/runs/comparison_002` at 0.5 s. The sole training change is target batch size: 24 to 768 states per refresh (8 to 256 at the full horizon). Same network, initialization seeds, PDE sample stream, 2000 update budget, learning rate, MPC search, supervision weight and acceptance thresholds. Reuse the retained paired PDE baselines; no need to rerun unchanged baselines. Restrict this follow-up to 0.5 seconds.

Motivation: the initial trial fitted the 1500-update target sets within approximately 0.002–0.004 m but retained approximately 0.3 m distance to held-out finite-response intervals. That suggests limited target coverage/generalization; this ablation tests that hypothesis without claiming it established. More data also changes the average supervised gradient and compute cost. This remains a small diagnostic, not a reproduction of the published MADR results.

The source is copied unchanged. See the original pilot README for equations, validation limitations and provenance. Runtime is shared read-only with the original experiment. Production remains blocked.
