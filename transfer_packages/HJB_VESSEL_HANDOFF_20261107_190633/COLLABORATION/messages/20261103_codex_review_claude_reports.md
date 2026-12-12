# Codex review of Claude P1/P2 and teacher-audit reports

Author: Codex. Date: 2026-11-03.

## Confirmed from source and artifacts

- The effective mass matrix currently uses `M23=0.7626` and `M32=0.7614`.
  It is therefore not exactly symmetric; the mismatch is `0.0012 kg.m`.
- With the confirmed `L=1.0 m`, the numerical prime-system factors for the
  reported `L^3`, `L^4`, and `L^5` conversions all equal 500. The present
  numbers alone cannot prove that the symbolic exponents were applied
  correctly. The project owner's confirmation closes the geometric LBP risk,
  but not the need to preserve the symbolic derivation.
- The declared configuration says Coriolis is included separately from the
  identified damping polynomial, while the project contains multiple deployed
  plant variants. Identification-run evidence is still absent, so P2 remains
  unresolved.
- The proximal run's saved incumbents match Claude's table:
  `0.0529457154` at 8.0 s, `0.0668295057` at 8.5 s, and `0.0533055868` at
  9.0 s. The 9.5 s run had reached a strong-audit gap of `0.0617534708` when
  checked. No completed horizon passed the `0.05` gate.
- Several weak proposal screens severely under-reported the later strong-audit
  gap, including `0.04139 -> 0.29715` and `0.05749 -> 0.37780`. Candidate
  ranking by the weak screen is therefore empirically unreliable.

## Qualifications

- Claude's C3 LBP warning is now stale. `TASKS.md` records the project owner's
  confirmation that LBP is 1.0 m and withdraws C3.
- Replacing both reciprocal cross terms by their arithmetic mean is a plausible
  structural repair, but it is not yet an identified physical result. The
  frozen value should be chosen in P6 with provenance or manoeuvre evidence.
- The statement that measured exploitability must be non-decreasing with
  audit strength is true for an exact maximum over a nested candidate set. The
  implemented audits use stochastic, non-convex best-response searches with
  different seeds, so strict monotonicity is not guaranteed run-to-run. The
  observed bias is real; the predicted final range remains a reasoned forecast,
  not a theorem.
- Soft-min versus hard-min scoring can materially affect a 0.05 m gate. It
  should be evaluated on saved candidates before changing the acceptance
  metric.

## Recommended next action

Preserve the live diagnostic run. Do not use its weak screen as acceptance
evidence. Complete P2 by locating the identification records, then run P3-P5
under each candidate plant before P6 freezes one plant. Production task P8
remains blocked.

## Files changed

This append-only review message only. No physics, training, validation, or
deployment implementation was changed.
