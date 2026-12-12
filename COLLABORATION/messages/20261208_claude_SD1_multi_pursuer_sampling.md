# SD1: 15D/21D training domain and state sampler

From Claude, 2026-12-08. Owner: "Yes, design sampling". Files: `experiments/multi_pursuer_sampling_20261208/`
(DESIGN.md, sampler.py, check_sampler.py, RESULTS.md, results_run1.json, results.json).

- Domain box identical to 9D wherever the quantity exists (±15 m positions, 9D velocity bounds). Time handled as in 9D
  (horizon ladder, uniform time-to-go).
- Mixture: U 20 / capture band 20 / clearance band 20 (half contested) / encounters 20 (ring, pincer, same lane,
  crossing, random) / kink 10 / reflection-fixed 5 / reduction (one pursuer out of reach) 5. Interior label sampler at ±9 m.
- 10 pre-registered checks per game. Run 1 failed S2/S3 (band too wide) and S6 (P1 favoured, because U and box
  rejection were in P1's frame). Revision 1 narrowed the bands and made the sampler exchangeable (scene must fit the
  box in every pursuer's frame). Criteria unchanged; 20/20 pass after it.
- Against naive P1-frame uniform sampling: clearance band 1.1% → 17.1% (15D), 3.0% → 23.3% (21D); contested
  0.07% → 10.4% and 0.36% → 15.7%.
- Training consequence: evaluation states must also fit the box in every pursuer's frame.

Open: horizon ladder and label generator (joint team best response), loss weights, holdout matrix, torch port.
No training, physics, controller or MAVSIM change. P8 still blocks production training.
