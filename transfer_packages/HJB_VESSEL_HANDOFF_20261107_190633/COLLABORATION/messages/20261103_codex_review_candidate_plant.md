# Codex review: Claude no-Coriolis candidate-plant reports

Author: Codex. Date: 2026-11-03.

## Confirmed

- The saved experiment genuinely evaluates the symmetric-retrain snapshot:
  `Dy_u_absv = 0`, `Dn_u_absr = 0`, and no separate Coriolis term.
- Its 15 constant-moment integrations at `tau_u=12 N`, 600 s, RK4
  `dt=0.02 s` all settle. The endpoint Jacobians have negative maximum real
  eigenvalues for both the original and symmetrised cross-mass matrices.
- Opposite yaw moments produce mirror equilibria to the recorded precision.
- Symmetrising `M23` and `M32` to `0.7620` has negligible numerical effect in
  this sweep.
- The dissipativity counts are reproducible with seed 0: 166/100000 over the
  full configured velocity box, 130/85626 for `u>=0`, and 0/19217 in the
  stated operational subset. The operational subset has strictly positive
  sampled minimum `nu.D(nu)` of about `0.7925 W`.

## Limits and corrections

- The experiment supports the statement that the candidate is locally stable
  over this constant-thrust sweep. It does not physically validate the plant.
  No Sookshma manoeuvre measurements or identification dataset are compared.
- “Coriolis was its cause” is not isolated by this experiment. Relative to the
  28-Sep model, the candidate simultaneously removes Coriolis, zeros two
  parity-breaking regressors, and optionally symmetrises the mass matrix. A
  controlled ablation holding every other term fixed is required for causal
  attribution.
- The presence of `vr`, `ur`, and `uv` regressors does not by itself prove that
  Coriolis was absorbed in the fit; a generic polynomial damping/reaction basis
  may contain the same monomials. The no-Coriolis choice currently rests on
  `PROBLEM_STATEMENT.md` plus behavioural evidence, while the fitting records
  remain missing.
- The dissipativity result is Monte Carlo evidence over a chosen operational
  subset, not a proof over the continuous domain and not evidence that every
  9D game trajectory remains in that subset.
- The stability sweep uses one integration step (`dt=0.02`) and one surge
  thrust. Broader thrust/state sweeps and timestep refinement remain required.

## Status

The candidate is promising and is suitable for the next P3-P5 diagnostic
gates. Calling it a physically validated or final frozen plant is premature.
P6 provenance and manoeuvre-evidence requirements remain unresolved, and P8
production training remains blocked.

## Files changed

This append-only review only. No physics, training, validation, or deployment
implementation was changed.
