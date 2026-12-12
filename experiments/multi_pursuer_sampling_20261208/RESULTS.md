# SD1 sampler check results (2026-12-08)

Command: `python3 check_sampler.py` (about 4 s, NumPy and SciPy). It uses DR1's and DR2's ℓ, g and dynamics as
references. n = 200,000 per game; seeds 20261210 (15D) and 20261211 (21D). Run 1 is in `results_run1.json`; the final
run is in `results.json`. Design revision 1 is in DESIGN.md §7. The pass criteria were never changed.

| ID | Check | Criterion | 15D run 1 | 15D final | 21D run 1 | 21D final |
|---|---|---|---|---|---|---|
| S1 | Valid, in box | all | PASS | PASS | PASS | PASS |
| S2 | Capture band \|ℓ\| ≤ 0.5 | ≥ 15% | 12.7% FAIL | 19.8% | 13.6% FAIL | 21.5% |
| S3 | Clearance band \|g\| ≤ 0.5 | ≥ 15% | 10.0% FAIL | 17.1% | 14.8% FAIL | 23.3% |
| S4 | Contested (\|g\| ≤ 0.5 and ℓ ≤ 3) | ≥ 5% | 5.7% | 10.4% | 8.9% | 15.7% |
| S5 | Kink (two-way; three-way in 21D) | ≥ 10%; ≥ 2% | 13.1% | 14.0% | 14.9%; 4.1% | 16.6%; 4.3% |
| S6 | Closest-pursuer shares | 1/N ± 0.05 | 55/45 FAIL | 50.0/50.0 | 40/30/30 FAIL | 33.2/33.3/33.5 |
| S7 | Mirror and P2↔P3 KS tests | p > 0.001 | min 0.150 | min 0.772 | min 0.003 | min 0.206 |
| S8 | Every coordinate covers both bounds; U share | all; ≥ 19% | PASS | PASS | PASS | PASS |
| S9 | Reduction samples beyond the 3 s reach bound | 100% | 100% | 100% | 100% | 100% |
| S10 | Label states still in box after 3 s rollouts | ≥ 95% | 99.9% | 99.98% | 99.8% | 99.98% |

**The naive baseline** is uniform sampling in P1's frame (run 1's uniform-only column, `results_run1.json`). It puts
1.4% / 1.9% of states in the capture band, 1.1% / 3.0% in the clearance band, and 0.07% / 0.36% in contested states
(15D / 21D). The 21D three-way kink gets 0.008%. The designed sampler raises these by roughly 10× to 400×.

## What this establishes and what it does not

**Established:** a sampler for both games that is valid and in the box, and exchangeable in the pursuers. It covers
the capture boundary, the clearance boundary, contested states and the kink surfaces at the pre-registered rates. Its
reduction samples are provably out of reach for a 3 s horizon, and its label states stay in the domain under 3 s
rollouts.

**Not established:** that these shares are the right ones for learning. They are coverage targets, not tuned for
training. The time and horizon ladder, the label generator, the loss weights and the holdout matrix are the next design
items. Nothing here has been run inside a trainer, and the sampler is NumPy only; a torch port must reproduce these
numbers.
