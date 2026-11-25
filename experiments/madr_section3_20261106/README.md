# Section III dataset/curriculum adaptation for both players

**Non-deployment diagnostic. Production remains blocked.** Owner authorized
implementation after reviewing Section III of Feng/Qiu/Bansal 2505.03830v1.

## Implemented

- Separate pursuer-minimizing and evader-maximizing searches against the other
  player's frozen raw neural feedback at each candidate's visited states.
- Policy-generated nominal sequences, Gaussian perturbations at every rollout
  step, incumbent retention, best-sample selection, and full ellipse projection.
- 100 candidates x 10 search refinements; maximum RK4/control interval .02 s.
- 768 initial states per refresh with continuous random remaining times. Every
  winning trajectory contributes its initial label and suffix-minimum labels
  strictly before the first minimum. Each row records its parent trajectory,
  elapsed step and remaining time; no endpoint-only self-copy labels.
- Equal weighting per parent trajectory within each player's loss. Rows from
  long trajectories do not automatically receive more influence. Each player
  contributes one mean loss.
- A maximum .2 s MPC lookahead. For a longer requested time tau, score the
  trajectory by min(path distance margins, frozen V(endpoint,tau-lookahead)).
  The terminal model must come from an accepted shorter stage; query times
  beyond its accepted horizon are rejected. Opponent feedback time is capped
  at the accepted curriculum horizon as in the two-player MADR adaptation.
- Internal accepted stages .2 -> .4 -> .5 s, each with a bounded 6000-update
  budget and evaluation every 2000 updates. Earlier accepted stages are retested.
  Failure stops that seed; no automatic advance to 1 or 15 seconds.
- Checkpoints, generator states, frozen policy snapshots, target data, winning
  trajectories, refinement histories and terminal-checkpoint hashes are saved.

The joint objective uses HJI plus both data losses. Fixed weight10 is retained
in the first data-method experiment. Optional paper-style L2 parameter-gradient
balancing and Eq.12 false-safe fine-tuning are implemented/tested but disabled
for separate ablations. Balancing has a denominator floor 1e-12 and cap 1e5;
these protections are explicit implementation choices. Optional fine-tuning
uses a final-stage phase at learning rate1e-6 and false-safe weight100.

## Important differences and limits

This is a two-player adaptation, not an exact single-player paper reproduction.
There is initial PDE warmup to obtain opponent feedback, rather than copying
single-player supervised pretraining with an undefined opponent. Exact terminal,
nonnegative correction, reflection averaging, RK4, frozen vessel physics,
elliptical controls, sampling distribution and acceptance thresholds remain
project choices. The four inherited physics/network files are byte-identical
to the original frozen snapshot.

Generated suffix targets remain finite-search approximations against learned
opponents. Learned terminal errors can propagate. The fresh dataset replaces
the old pool; this is not an accumulating replay-buffer experiment. Targets do
not establish a saddle point or safety certificate. Current target sampling is
the previous broad/interior mixture; no unreported counterexample-specific
sampler change is bundled into this method experiment.

Validation uses independent fixed Sobol response sequences, not training search
candidates. These finite searches give discovered improvements, not certified
exploitability bounds. The reused validation anchors are not an untouched final
test. A completed .5 s candidate still needs new-state evaluation before a
longer-horizon decision. MAVSIM plant/rate mismatch and exact-head-on derivative
representation are not solved by this change.

## Verification and running

`source/preflight.py` retains independent global/relative physics agreement,
model persistence and data/gate regression checks. `source/test_section3.py`
checks both-player search monotonicity, actuator bounds, trajectory weighting,
suffix minima and cutoff, continuous time indices, terminal-model eligibility,
snapshot independence and optional losses. Source/config hashes gate launch.

```bash
runtime/bin/python source/preflight.py
runtime/bin/python source/test_section3.py
runtime/bin/python source/train_section3.py --out runs/section3_001 --device cuda
```

## Literature

- Section III, Algorithms 1–2, Remarks 1–3, equations8–12:
  https://arxiv.org/abs/2505.03830
- Two-player adaptation and opponent feedback:
  https://arxiv.org/abs/2510.18845
- The owner-provided PDF is `/home/dcf/2505.03830v1.pdf`.
