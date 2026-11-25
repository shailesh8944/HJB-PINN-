# Handoff: actual saved MPC dataset graphs

## Claim

Owner-requested plots of the retained seed1 3s MPC refresh are complete. The graphs distinguish actual approximate MPC response data from separate learned value slices. The full-search Gaussian candidate clouds were not saved and therefore are not plotted.

## Evidence

- `experiments/mpc_dataset_visualization_20261113/REPORT.md` explains each graph, provenance, all numerical counts, limitations and reproduction commands.
- Three PNG/PDF pairs: `mpc_generation_3s`, `mpc_dataset_labels`, `learned_value_slices` in that directory.
- Exact source dataset SHA and checkpoint SHA in `summary.json`. Plot scripts read the completed `experiments/madr_3s_20261108/runs/diagnostic_001/madr_full_seed1/dataset_stage4_update1500.pt` and `stage4_step3000.pt`; refresh update1500 is actual search. Later stage4 update2001/2500 datasets are policy-only fine-tuning and were not mislabelled as MPC search.
- 768 starts; P/E retained suffix rows54,529/54,876; first-row-retained trajectories474/473; mean full-search benefit.053/.123m. Only6 starts in the X4–6m, |Y|<=.25m, heading±5deg near-headon slab have all six velocity/rate components abs<=.1. These are approximate frozen-opponent optimization labels, not certified game values.

## Uncertainty

Candidate-level Gaussian proposals, rejected trajectories and their score distributions were not retained. The 2D XY plots project nine-dimensional states; paper-style value slices fix all other dimensions and depict the learned network, not raw MPC targets or a certified capture set. Curriculum refreshes use different random starts and policy snapshots. The 3s checkpoint still fails all fifteen final evaluation entries.

## Files changed

New immutable analysis directory `experiments/mpc_dataset_visualization_20261113/`; this append-only handoff; coordination updates to `COLLABORATION/TASKS.md` and `STATUS.md`. No physics, training, controller, validation gate, completed dataset, or checkpoint changed.

## Recommended next action

Use the graphs for discussion and dataset diagnosis. If changing training, first decide whether explicitly anchored exact-head-on/near-rest states and a separately represented branch policy are needed; test such a change against independent both-player response gates. Do not infer training success from smooth plots or large correlated row counts.
