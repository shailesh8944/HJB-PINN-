# Retained MPC training data: graphs and interpretation

Read-only visualization created 2026-11-13 for the owner. This plots the **saved** 3 s seed 1 MADR-style dataset and, separately, paper-style slices of its final learned network. It does not regenerate MPC targets, modify training, or validate the controller.

## The figures

1. [MPC generation at 3 s](mpc_generation_3s.png) ([PDF](mpc_generation_3s.pdf)): sampled relative starting positions; improvement of the saved Gaussian search; winning first normalized controls; two separately optimized relative trajectories from one near-head-on initial state; their physical separation margins; and that example's best scores. The trajectories are **not** a simultaneous pursuer-evader saddle trajectory: each player is optimized in a separate run against the other player's frozen neural feedback.
2. [MPC label dataset](mpc_dataset_labels.png) ([PDF](mpc_dataset_labels.pdf)): retained suffix targets versus time-to-go; targets versus instantaneous distance margin; retained row counts and nonpositive-target fractions across the 1.8–3 s curriculum. These are approximate labels, not independently verified game values.
3. [Learned value slices](learned_value_slices.png) ([PDF](learned_value_slices.pdf)): fixed-state X-Y slices of the **network** at 1.8, 2.4 and 3 s, with heading 180° and all vessel velocities and rates set to zero. The black line is the **model's** V=0 contour; the dashed orange circle is the 1 m simulation terminal-cost disk. Black open dots in the 3 s panel are only near-slice MPC starts (heading within 5°, all six velocities/rates at most 0.2 in their own units), so they are not exact fixed-state labels. Do not interpret the model contour as a certified capture boundary.

The supplied paper `/home/dcf/2505.03830v1.pdf` shows a **method diagram** in Fig. 1 and **learned value-function slices**, rather than raw MPC training samples, in later figures. The first two figures here answer what our saved training data actually contains; the third follows the paper's value-slice presentation but is explicitly marked as learned model output. No paper graphic was copied.

## Exact source and method

- MPC source: `experiments/madr_3s_20261108/runs/diagnostic_001/madr_full_seed1/dataset_stage4_update1500.pt`. The SHA-256 of this file, the final checkpoint and each stage dataset is in `summary.json`.
- Network source: `experiments/madr_3s_20261108/runs/diagnostic_001/madr_full_seed1/stage4_step3000.pt`.
- This refresh was chosen because it is **actual MPC search** (`label_source=full_physical_trajectory`). Saved refreshes at stage 4 updates 2001 and 2500 are fine-tuning **policy-only** rollouts with one score each, so using them to depict Gaussian MPC improvement would be wrong.
- The configuration uses 768 common initial states, a 0.02 s integration step, 100 candidate sequences per search iteration and Gaussian perturbations with normalized-control standard deviation 0.7, projected onto the thrust ellipse. Full-horizon search has seven iterations after short warm search. The pursuer minimizes and evader maximizes the minimum distance-minus-1 m payoff. The saved files retain winning sequences and best-score histories; **individual rejected Gaussian candidates were not saved**. Thus the control panel shows winners, not the full candidate cloud.
- Suffix targets come from each winning simulated path until the first minimum separation, with each row carrying its remaining time-to-go. The p/e roles use the same 768 starts but separate optimized trajectories against frozen feedback from the other role. See `experiments/madr_3s_20261108/source/mpc_dataset.py`.

## Measurements from the saved refresh

| Item | Pursuer optimization | Evader optimization |
|---|---:|---:|
| Starting states optimized | 768 | 768 |
| Retained suffix rows | 54,529 | 54,876 |
| Trajectories with a retained start row | 474 | 473 |
| Rows with target <= 0 | 21.3% | 15.6% |
| Mean best-score improvement from warm start | 0.053 m | 0.123 m |
| Starts improved by >1e-6 m in full search | 35.5% | 35.0% |

These improvement numbers are **within the local search against a frozen opponent**. They do not measure true exploitability, neural learning progress, or a guaranteed safety margin. The saved example is start index 29 near (X,Y)=(5.92,0.037) m, heading about -179.5°, low initial speeds/rates. Its optimized 3 s minimum margins are 1.093 m for pursuer search and 2.206 m for evader search. The trajectories illustrate how different role-specific labels arise from one starting state; they do not establish which player is optimal.

The 3 s refresh contains 119/768 starts with heading within 5° of exact head-on and all six velocity/rate magnitudes <=0.2. In the particularly relevant X=4–6 m, |Y|<=0.25 m neighborhood, 32 such starts are present; only **6** also have all six magnitudes <=0.1, and **0** have them <=0.05. The exact zero-speed, exact-180° state has zero probability under continuous random sampling. This coverage observation helps explain why a targeted mixture can still leave the exact symmetry branch unaddressed, but it does not prove a causal training failure; the smooth reflection-invariant gradient tie is a separate mathematical issue.

The curriculum chart uses one saved MPC refresh at update 1500 for each horizon:

| Horizon | P rows | E rows | P target <=0 | E target <=0 |
|---:|---:|---:|---:|---:|
| 1.8 s | 38,609 | 38,050 | 8.7% | 8.2% |
| 2.1 s | 42,901 | 42,528 | 7.1% | 6.6% |
| 2.4 s | 49,606 | 48,887 | 10.7% | 8.2% |
| 2.7 s | 54,571 | 54,149 | 13.3% | 8.8% |
| 3.0 s | 54,529 | 54,876 | 21.3% | 15.6% |

The five refreshes use different random starting states and different policy snapshots. Changes in negative fractions cannot be attributed to horizon alone. Suffix rows on one trajectory are strongly correlated. Neither the row count nor attractive smooth color plots resolves the failed final 3 s validation gates in `runs/diagnostic_001/final_evaluations.json`.

## Reproduce

From the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 experiments/madr_lookahead_comparison_20261106/runtime/bin/python experiments/mpc_dataset_visualization_20261113/extract.py
MPLCONFIGDIR=/mnt/newvolume/HJB-PINN1/experiments/mpc_dataset_visualization_20261113/.mplconfig OPENBLAS_NUM_THREADS=1 python3 experiments/mpc_dataset_visualization_20261113/plot.py
```

`extract.py` reads completed .pt artifacts and writes `plot_data.npz` and `summary.json` here; `plot.py` writes the PNG/PDF figures here. No source artifact is modified. The analysis figures are diagnostic; do not use them as a controller acceptance test.
