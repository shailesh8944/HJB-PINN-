# Actual dynamics / HJI / MPC / training code

## Authoritative implementation for the completed MADR vessel run
Directory: experiments/madr_lookahead_comparison_20261106/source/

- config.py: state bounds, vessel constants, mass/control parameters.
- hydrodynamics.py: frozen no-Coriolis damping and body-velocity dynamics.
- vessel_dynamics.py:9D relative drift, terminal distance-minus-radius cost, game Hamiltonian, HJI variational-inequality residual, analytic pursuer/evader controls.
- value_network.py: sinusoidal network and periodic heading features.
- pilot_core.py: exact-boundary value wrapper, softplus/reflection, spatial/time derivatives, RK4 integration, actuator ellipse, sampling, checkpoint handling and gates.
- mpc_dataset.py: both-player response search, frozen opponent rollout, Gaussian perturbations, full-trajectory labels/suffix extraction, data loss and gradient-based loss balancing.
- train_section3.py: actual curriculum trainer and final evaluation entry point (historical filename retained).
- evaluate_pilot.py: both-player response/consistency evaluation.
- test_section3.py / preflight.py / anchor_audit.py: implementation checks and fixtures.

Configuration: experiments/madr_lookahead_comparison_20261106/experiment.json.
Actual run configurations and immutable source snapshots: corresponding runs/madr_full_001 and madr_full_002 directories. Snapshot source is the provenance reference for an individual run; inspect differences against source before editing. Before-edit snapshots and earlier project-owned experiment code are included to understand prior mistakes. They are NOT alternative recommended launchers.

## Mathematical convention
The code uses negative remaining time t=-T, terminal margin ell=distance-1m, and V=ell+t*N with nonnegative correction. The pursuer minimizes and evader maximizes the game Hamiltonian. Read game_vi_residual directly for the exact obstacle/sign convention. MPC labels approximate best responses against a frozen learned opponent; they are not certified game values. Online inference uses gradients, not an online MPC solver.

## Original and earlier implementations
Deep reachability/ contains older formulation/training source; experiments/*/source and source_snapshot hold the experiment lineage. physics_snapshots/ and config/ provide additional physics provenance. Do not confuse newer top-level physics files with the frozen no-Coriolis model used in the completed run.

## Moving training to another laptop
This package contains code, configurations, fixtures, final checkpoints, and the initial checkpoints named by the continuation config. It is NOT a complete all-intermediate-data/RNG exact-resume archive. Historical absolute paths must be adapted to the copied root deliberately. Run a new preflight after any source/config/path change; do not bypass hash checks. The original trainer enforces the1.5s diagnostic ceiling; a3s successor is proposed, not implemented here. Keep completed results intact and use a fresh output directory.

Install a platform-appropriate PyTorch environment separately. requirements.lock.txt records the original environment and may not install unchanged on Windows or another GPU. Portable NumPy inference checks do not require PyTorch. No training or hardware commands are started by opening this package.
