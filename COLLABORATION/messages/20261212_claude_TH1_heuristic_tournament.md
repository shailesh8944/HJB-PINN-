# TH1 (Claude, 2026-12-12): heuristic strategy tournament for the encirclement game

Owner: "Yes, test heuristics". Heuristics only: no value network, no MPC search, no training, and no physics,
controller or MAVSIM change. Folder: `experiments/heuristic_tournament_20261212/` (tournament.py, RESULTS.md,
results.json, worst_case.txt/json).

- Frozen-plant facts measured:
  - top speed 1.08 m/s;
  - minimum steady speed 0.38 m/s (the boats cannot stop);
  - full-rudder turn radius about 5.9 m at cruise, about 1.5 m at minimum thrust.
- Team strategies:
  - greedy (GR);
  - shrink-and-equalize (SE: homothety about E, 120 deg spacing, repulsion);
  - SE with interception lead (SL).
- Evaders: straight, flee nearest, gap-run.
- Worst case (team vs best of the 3 evaders per start) on the 30 DR3 triangle starts: GR 6/30, SE 13/30, SL 24/30.
  There were no pursuer collisions on those starts.
- On 400 random moving contained starts, the gains are only +4-6 points (23% / 29% / 27%). Those outcomes are
  mostly decided by start geometry and momentum.
- Caveat: the evaders are simple rules, so the team numbers are upper bounds. No exploitability claim is made.
- Suggested use: SL/GAP replace the greedy rung-0 opponents and seeds in LG1. The next strength test is SL vs an MPC
  best-response evader.

## TH2 addendum (same day; owner: "Yes, test it")

- An MPC best-response evader (open-loop, 8 s horizon, 0.2 s knots, N = 100, 40 iterations, 2 search seeds) played
  against the frozen team rules on the 30 triangle starts.
- MPC-evader wins: GR 24/30, SE 25/30, SL 24/30. The team holds only the 3 m triangles (and 4 m at 0 deg).
- Replay drift is 0, so the escapes are real. The two seeds agree on all 30 verdicts, but SL's values differ by up
  to 0.74 m (not converged).
- SE is the least exploitable rule: mean evader margin +0.25 m on sides 5-8, vs +0.57 m (SL) and +0.69 m (GR).
- Revised suggestion: use SE (not SL) as the rung-0 team opponent.
- Conclusion: a fixed rule is beaten from 4 m upward, so the team must plan or learn (the y^P side of LG1).
- Details: `experiments/heuristic_tournament_20261212/RESULTS.md` (TH2 section).

## TH3 addendum (same day; owner: "Yes, run team search")

- The team-side MPC search (y^P: 3 pursuers' open-loop plans, cyclic + joint steps, 240 numbers, 40 iterations,
  2 seeds) beats every frozen evader rule at all 30 triangle starts. Replay drift is 0, and the seeds agree on all
  verdicts.
- The bracket [max over evader rules of y^P, min over team rules of y^E] is settled (both ends negative) only for
  the 3 m starts plus 4 m / 0 deg.
- Elsewhere the bracket straddles 0. The gap median is 0.36 m (max 0.79 m), with no crossings.
- Rule-based opponents are far too weak for trustworthy labels on their own (gap about 7x the 0.05 m gate). This
  supports the LG1 ladder, where learned opponents replace the rules rung by rung.
- `team_search.py`; RESULTS.md TH3 section.
