# Comparison stopped: invalid MPC label range

The first arm (lookahead .2, seed0) stopped at stage .7 s, dataset refresh1500, after1499 optimizer updates. No stage evaluation or full comparison result was produced. The .5 s arm and remaining seeds did not run. Log ends in validate_rows: ValueError invalid payoff range. Failed run preserved unchanged.

Independent range probe of the frozen initial terminal network: 1 of81920 sampled states/times predicted below the mathematical -1 payoff floor. Minimum observed -1.00084972 at remainingtime .0913343, distance margin-.98793429. Evidence terminal_range_probe.json. This demonstrates terminal-model range violation but does not replay or identify the exact failed target. No numerical explosion has been demonstrated.

The payoff is min(distance-1), so exact values cannot be below-1. Existing model architecture enforces the upper obstacle bound but not this lower bound. Screening floor tolerance .01 is looser than dataset tolerance .00002; passing screening does not ensure bootstrap eligibility. This needs explicit treatment before rerun. Do not simply relax the target check or call the experiment a policy failure. Next: exact refresh replay with captured RNG/invalid-row evidence, then a documented payoff-bound treatment in a versioned successor, tested for both arms. No restart made during this status inspection.
