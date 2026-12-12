# TH1: heuristic strategy tournament for the DR3 encirclement game (2026-12-12)

Command: `venv/bin/python tournament.py` (about 15 s, CPU). It writes `results.json`. The worst-case table comes from
the snippet logged in `worst_case.txt` / `worst_case.json`. Seed 20261212.

**Heuristics only.** No value network, no MPC search, no training, and no physics or controller change. The boats are
simulated with the frozen plant's `nudot` (loaded from DR2), in the world frame, RK4, dt = 0.02 s. Outcome rules are
DR3's: escape or pursuer collision (g > 0) ends the game for the evader, and escape at the same instant as capture
counts for the evader. Capture (l ≤ 0) ends it for the team. Containment until 30 s is a team win.

## Plant facts that shape any strategy (measured with the frozen plant)

| Quantity | Value |
|---|---|
| Top surge speed (full thrust) | 1.08 m/s |
| Minimum steady speed (minimum thrust; the boats cannot stop or reverse) | 0.38 m/s |
| Full-rudder turn at cruise thrust | 0.16 rad/s, radius about 5.9 m |
| Full-rudder turn at minimum thrust | 0.47 rad/s, radius about 1.5 m |

A boat therefore turns tightly only when it slows down. All the controllers below slow down in proportion to their
heading error.

## Strategies

| Code | Side | Rule |
|---|---|---|
| GR | team | greedy: every pursuer heads straight at the evader |
| SE | team | shrink-and-equalize: a target star around E (radius × 0.65 per step, floor 0.93 m; angles moved toward 120° spacing), the evader's velocity fed forward, and repulsion below 2.3 m pursuer spacing |
| SL | team | SE with the star built around E's predicted position (lead, up to 2 s), i.e. interception |
| ST | evader | straight: keep the start heading at full speed |
| FL | evader | flee the nearest pursuer |
| GAP | evader | aim 1.5 m beyond the edge point with the largest margin (fastest pursuer arrival time − evader arrival time), with hysteresis |

## Results

### Per pairing, on the 30 DR3 triangle starts (side 3–8 m, evader heading 0–60°, all at rest)

| Team | vs ST | vs FL | vs GAP |
|---|---|---|---|
| GR | 53% | 27% | 27% |
| SE | 83% | 73% | 53% |
| SL | 80% | **100%** | **90%** |

Shown is the team win percentage (capture or containment). Pursuer collisions on these starts: 0 for every pairing.

### Worst case: team against the best of the three evaders, start by start

| Team | Triangle starts | Side 3 / 4 / 5 / 6 / 7 / 8 m | Random contained starts (400) |
|---|---|---|---|
| GR | 6/30 (20%) | 5 / 1 / 0 / 0 / 0 / 0 (of 5) | 93 (23%) |
| SE | 13/30 (43%) | 5 / 3 / 3 / 2 / 0 / 0 | 114 (29%) |
| SL | **24/30 (80%)** | 5 / 4 / 4 / 4 / 4 / 3 | 106 (27%) |

What the random starts are: a random triangle (sides 3–8 m, every pair ≥ 2.5 m apart), E inside at depth > 0.15 m
(median 0.59 m), every boat already moving at 0.3–1 m/s, pursuers within ±45° of facing E. In this set about 9% of
games are escapes within 0.5 s, and most outcomes are decided by the start geometry and momentum. Here SE/SL gain
only +4–6 points over greedy.

## What this shows

1. **Greedy chasing is the weakest team strategy, as expected.** Against a gap-running or fleeing evader it loses
   every triangle with side ≥ 5 m. Each loss is the same pattern: the two pursuers on an edge converge on E, the edge
   sweeps past E, and E slips between them (escape at 1.3–2.4 s).
2. **Contain first, then close, works.** Shrink-and-equalize doubles the worst-case win rate. Adding interception
   (SL) raises it to 80%, and it wins even 8 m triangles against these evaders. The capture time grows (median
   2.2–2.4 s against 1.0 s for greedy), which is the price of keeping the triangle intact.
3. **Interception matters with these boats.** Because the boats turn slowly at speed, a pursuer has to head for where
   E *will* be. SL beats SE mainly on the larger triangles.
4. **Pursuer spacing.** Collisions are zero on the triangle starts. On the random moving starts there are 7–31 per
   400; the repulsion term is too weak when boats start fast and badly aligned.

## What this does NOT show

- **These are upper bounds for the team.** The evaders are three simple rules, not a best response. An MPC-searched
  evader (the y^E problem) will very likely escape from some of SL's "wins", especially at large side lengths. SL
  winning at 8 m does not contradict the 4.73 m point-mass estimate. It mainly says that ST, FL and GAP are weak
  evaders.
- No value function, no optimality, and no exploitability number.
- The heuristics' gains (shrink rate, spacing, lead time) were set by hand and not tuned. One SL change (lead) was
  tried after seeing the SE result. Its numbers are reported as found.
- The scores (`score` columns in `results.json`) stop at the deciding event, so for escapes they are only a lower
  bound on the evader's margin. Use the win and loss counts.

## Use in the LG1 plan

- Replace the greedy rung-0 opponents and seeds: the team opponent in y^E becomes **SL**, and the evader opponent in
  y^P is the stronger of **GAP / ST** per start.
- Add the SL and GAP sequences as seeded candidates in the team and evader searches.
- The first real strength test is SL against an MPC best-response evader on the 30 triangle starts. Its escapes show
  where SL is exploitable.

---

# TH2: MPC best-response evader against the heuristic teams (2026-12-12)

Command: `venv/bin/python mpc_evader.py` (676 s, CPU). It writes `mpc_evader_results.json` and `mpc_evader.log`.

This is the y^E problem of LG1, with a heuristic team in place of the network. The evader plays an open-loop thrust
sequence found by search; the team plays its feedback rule. Settings:

- Horizon 8 s; knots every 0.2 s (80 numbers); 9D-style best-sample Gaussian search with N = 100 and 40 iterations
  (σ cycling 0.7 / 0.4 / 0.2).
- Seeds: the sequences the ST / FL / GAP evaders produced, plus coast.
- Score: the exact reach-avoid value over the whole horizon (no early stop). Containment at 8 s is a team win.
- Two independent search seeds; a start's value is the better of the two.
- Pre-registered reading: a start is "exploited" if the searched evader wins (V > 0) where all three rule-based
  evaders lost.

## Results (30 triangle starts)

| Team | Rule-based evaders win | **MPC evader wins** | Newly exploited | Mean evader margin, sides 5–8 m |
|---|---|---|---|---|
| GR greedy | 24/30 | **24/30** | 0 | +0.69 m |
| SE shrink-and-equalize | 17/30 | **25/30** | 8 | **+0.25 m** |
| SL shrink + lead | 6/30 | **24/30** | 18 | +0.57 m |

MPC evader margin V per start (metres; > 0 means the evader escapes), by side and evader start heading:

| Side | GR (0 / 15 / 30 / 45 / 60°) | SE | SL |
|---|---|---|---|
| 3 m | −.15 −.17 −.09 −.02 −.00 | −.11 −.09 −.09 −.00 +.01 | −.10 −.05 −.06 −.02 −.01 |
| 4 m | −.10 +.02 +.17 +.21 +.21 | −.16 +.04 +.09 +.13 +.16 | −.03 +.13 +.04 +.09 +.12 |
| 5 m | +.09 +.29 +.42 +.44 +.44 | +.06 +.14 +.18 +.21 +.21 | +.24 +.42 +.04 +.15 +.22 |
| 6 m | +.36 +.57 +.65 +.67 +.66 | +.15 +.21 +.24 +.25 +.26 | +.52 +.68 +.65 +.19 +.25 |
| 7 m | +.64 +.79 +.88 +.88 +.89 | +.22 +.28 +.30 +.32 +.31 | +.69 +.88 +.98 +.91 +.11 |
| 8 m | +.86 +1.00 +1.08 +1.09 +1.10 | +.27 +.33 +.37 +.39 +.39 | +.96 +1.08 +1.15 +1.09 +.13 |

## Checks

- **Replay:** every winning sequence, replayed alone, reproduces its score exactly (drift 0). The evader escapes are
  therefore real trajectories against those team rules, not search artefacts.
- **Search seeds:** the two seeds agree on the win/loss verdict at all 30 starts for every team. The largest value
  difference is 0.02 m for GR and SE, but **0.74 m for SL**, so the SL search is not converged at some starts. The
  SL margins are lower bounds.
- **Convergence:** the gain over the last 6 iterations is ≤ 0.017 m for GR and SE and 0.05 m for SL.
- Team "wins" (V ≤ 0) are only as good as the search. A stronger evader search could still turn some of them.

## What TH2 shows

1. **Every hand-made team rule is beaten by a planning evader from side 4 m upward.** The team holds only the 3 m
   triangles (and 4 m at heading 0°). TH1's 80% for SL came from weak evaders, as TH1 warned.
2. **SL's advantage was an illusion: the lead is exploitable.** An evader that knows the team will lead its velocity
   can feint and then cut the other way. SL ends up nearly as exploitable as greedy (+0.57 m vs +0.69 m mean margin
   on sides 5–8).
3. **SE is the least exploitable rule.** It still loses, but by much less (+0.25 m at sides 5–8). It is the better
   rung-0 team opponent for the y^E search, which revises TH1's suggestion of SL.
4. **The escape threshold for these rules is about 3–4 m**, below the 4.73 m point-mass estimate. That is expected:
   the boats start at rest and turn slowly, and a fixed rule is weaker than an optimal team.
5. **A fixed feedback rule is not enough; the team must plan or learn.** This is the case for the LG1 plan: the y^P
   side, where the team searches its own plan, should beat these numbers. The gap between the two sides is what
   the learned value has to close.

Not shown: the optimal team, the true value, or the true escape threshold. The evader here exploits a predictable
rule. A team that plans (y^P) or a learned value can do better.

---

# TH3: team-side MPC search and the bracket (2026-12-12)

Command: `venv/bin/python team_search.py` (1125 s, CPU). It writes `team_search_results.json` and `team_search.log`.

This is the y^P problem of LG1: the three pursuers play open-loop plans found by search, and the evader plays a
frozen rule (ST, FL or GAP). Settings:

- Horizon, knots and score as in TH2 (8 s, 0.2 s knots, so 240 numbers for the team).
- Each iteration: three one-pursuer steps and one joint step, 25 candidates each (100 rollouts per iteration),
  40 iterations.
- Seeds: what GR, SE and SL did against that evader, plus coast. Two search seeds.

## Results

| Frozen evader | Best team rule wins | **Planned team wins** | Seed verdict disagreements | Largest seed difference |
|---|---|---|---|---|
| ST straight | 27/30 | **30/30** | 0 | 0.04 m |
| FL flee | 30/30 | **30/30** | 0 | 0.10 m |
| GAP gap-run | 27/30 | **30/30** | 0 | 0.11 m |

Replay drift 0 everywhere. Gain over the last 6 iterations ≤ 0.017 m.

## Bracket per start

lower = max over evader rules of the planned-team y^P; upper = min over team rules of the MPC-evader y^E (TH2).
Values in metres.

| Side | 0° | 15° | 30° | 45° | 60° |
|---|---|---|---|---|---|
| 3 m | [−.37, −.15] | [−.30, −.17] | [−.23, −.09] | [−.16, −.02] | [−.11, −.01] |
| 4 m | [−.38, −.16] | [−.34, +.02] | [−.24, +.04] | [−.14, +.09] | [−.08, +.12] |
| 5 m | [−.36, +.06] | [−.30, +.14] | [−.28, +.04] | [−.16, +.15] | [−.09, +.21] |
| 6 m | [−.36, +.15] | [−.41, +.21] | [−.33, +.24] | [−.18, +.19] | [−.11, +.25] |
| 7 m | [−.42, +.22] | [−.41, +.28] | [−.35, +.30] | [−.23, +.32] | [−.14, +.11] |
| 8 m | [−.41, +.27] | [−.42, +.33] | [−.42, +.37] | [−.28, +.39] | [−.18, +.13] |

Gap: median **0.36 m**, maximum 0.79 m. There are no crossings.

## What TH3 shows

1. **A planning team beats every evader rule at every start, even 8 m triangles**, just as a planning evader beat
   every team rule from 4 m up (TH2). Whoever plans against a predictable, frozen opponent wins. Each search
   exploits the other side's fixed rule.
2. **Only the 3 m triangles plus the 4 m / 0° start are settled.** Both ends of the bracket are negative there, so
   it is a team win, to the extent the searches are good. Everywhere else the true value lies somewhere in a bracket
   that straddles zero, and the winner is unknown.
3. **The gap (median 0.36 m) is about 7× the 0.05 m acceptance gate.** Rule-based opponents are far too weak to give
   trustworthy labels on their own. This is exactly the situation LG1's ladder is built for: train on these
   labels, use the trained network's reflexes as the next opponents, and repeat until the gap closes.
4. The bracket is consistent: no crossings, both searches replay exactly, and the seeds agree on all verdicts.

Not shown: the true value or the true escape threshold. Each search only knows a fixed opponent rule. The found
values are not exact optima, so the bracket is diagnostic, not a guarantee.
