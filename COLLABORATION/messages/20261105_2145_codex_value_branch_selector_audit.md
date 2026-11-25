# Value-based yaw branch selector inspection

The raw control is already the exact minimizer of the local Hamiltonian built
from the learned costate, so recomputing the same Hamiltonian cannot repair its
wrong branch. A frozen-dynamics finite lookahead does expose the 135-degree
wrong branch. Conservative 1.0 s lookahead with a 0.2 m value-improvement
threshold raises held-out restricted-oracle accuracy from 88.79% to 90.09%,
keeps final-grid unweighted accuracy at 91.45%, and raises its margin-weighted
score from 92.39% to 94.23%. Full screening report:
`experiments/mavsim_value_branch_selector_audit_20261105/REPORT.md`.

This is sufficient for one labelled A/B diagnostic, not for raw-policy or
safety claims. Online MAVSIM still lacks a derivative match to the frozen
plant used inside the lookahead.
