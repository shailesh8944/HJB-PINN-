# Alternative evader response near head-on

Diagnostic completed against saved seed1 stage4_step8000; checkpoint hash in search.json. Frozen snapshot physics, float64 CPU, RK4, zero-order held inputs, neural pursuer recomputed every step at rolling1.3s. Initial5m,zero velocities, headings178/180/182deg.15s encounters. Search129 cases: per heading neural baseline plus12 ellipse-boundary controls,center and matched-surge straight controls for1/3/6s prefixes, followed by neural evasion. These are feasible strategy probes, not an optimal MPC solution or a game-value certificate. No training/deployment changed.

Best searched evader prefix:3s at normalized action(-0.5,-sqrt(3)/2) for178/180deg, mirrored yaw for182deg; then resume neural evader. All actions inside original actuator ellipse. Pursuer remains closed-loop throughout, responding to each candidate's visited states.

At dt.025 (half search timestep):
-178deg: neural self-play captured3.90s; alternative no capture through15s,min separation1.71553m.
-180deg: neural self-play captured3.80s; alternative no capture through15s,min separation1.65843m.
-182deg: neural self-play captured3.90s; alternative no capture through15s,min separation1.71553m.
All alternative trajectories remain in training domain. Their minimum distances change less than.003m from dt.05; classifications agree.

Matched surge(-0.5,0) for3s followed by neural evader is captured3.175s in all three cases. Thus reduced surge alone does not explain the found avoidance; the yaw component matters in this comparison.

Simulation continues after capture to record trajectory diagnostics. Baseline180deg and matched-surge paths exit domain only AFTER capture (13.2s and about12.4s respectively). Capture findings occur before any domain exit; post-exit minimum distances are not valid policy performance metrics. Do not interpret post-capture trajectories as ongoing successful games.

Conclusion: the current evader misses a feasible15s avoidance response against this particular neural pursuer in the frozen plant. This is a counterexample to claiming its head-on capture was unavoidable against the deployed pursuer. It does NOT prove escape against an optimal pursuer, indefinitely, or in MAVSIM. Frozen-plant self-play captures around3.8–3.9s, versus MAVSIM about10.7–11.1s: material plant/timing mismatch remains. Numerical control updates here40Hz differ from observed MAVSIM2–3Hz. Do not transfer timings directly.

Next: retain these as regression cases, evaluate saved seeds/checkpoints with identical protocol, and examine value gradients/labels near symmetry before deciding training changes. A longer horizon alone cannot remove the exact smooth reflection-symmetry constraint on a deterministic gradient policy.
