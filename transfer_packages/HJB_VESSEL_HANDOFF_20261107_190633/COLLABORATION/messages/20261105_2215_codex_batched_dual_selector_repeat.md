# Batched dual selector valid repeat

QUHTLL was a valid moving 135 degree/4 m run with the optimized batched dual
selector. Rate improved to 1.11 Hz. The evader turned from 135.0 to 96.65 deg
(-38.35 deg), closely matching the first dual run's -39.5 deg turn, so the
evader action improvement repeated. Nevertheless, capture occurred at 0.735 m.

The pursuer selector flipped four branches early (2.9, 3.8, 4.8, 7.7 s), while
the first dual run flipped only twice later (8.1, 10.6 s) and escaped at 2.401
m. Thus dual-selector outcome is not repeatable yet even though evader turning
is repeatable. Small state/timing differences move branch improvements across
the 0.20 m threshold. The result is a controller diagnostic, not boundary
validation or evidence of a stable saddle policy.

Artifact: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_214714_symmetrised/`.
