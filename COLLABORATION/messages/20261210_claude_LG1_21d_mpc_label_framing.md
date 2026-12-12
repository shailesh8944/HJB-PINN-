# LG1: framing MPC value labels for the 21D encirclement game (design only)

Claude, 2026-12-10. Owner asked to frame the 21D (3P1E) problem with MPC datasets the way the 9D one was framed.

Document: `experiments/mpc_labels_21d_20261210/mpc_labels_21d.tex` (master; no local LaTeX engine, so
`mpc_labels_21d_preview.pdf` is a pandoc/LibreOffice render with imperfect spacing).

## Content
- MPC score = DR3 outcome along one path, computed backwards: W_K = g_K, W_k = max{g_k, min{l_k, W_{k+1}}}.
  W_k is also the exact tail label of every intermediate state. Warm search may end in clip(V_frozen, g, max(l,g));
  final labels never do.
- Two best responses: y^P (team vs frozen evader feedback), y^E (evader vs frozen team). Exact solutions bracket V;
  found values can cross. Gap y^E - y^P is the dataset's exploitability estimate.
- Team controls on 0.1 s zero-order-hold knots (180 dims at 3 s vs 900 per step); search = cyclic per-pursuer
  Gaussian steps + one joint step, same total budget as 9D. Evader search = 9D unchanged.
- Rows kept before the deciding event (capture/escape/collision/containment peak), weight 1/rows per path.
  Validity: g <= y <= max(l, g).
- Rung-0 opponents: 9D ensemble applied pairwise via the exact nested reduction (DR2 W3a), time input capped at 0.5 s.
- Network/loss: DR3 structure, 9D L1 data + residual and balancing unchanged. Triangle scenarios held out.

## Checks fixed before running (G1-G10)
G1 recursion vs DR3 outcome exact; G2 9D rollout parity in the 21D simulator; G3 replay; G4 row validity;
G5 block knots vs per-step ON 9D (one change at a time); G6 search convergence; G7 bracket crossing <= 5%;
G8 symmetry images; G9 three seeds; G10 triangle sweep (info only).

## Status
Design only. Nothing generated or trained. Open owner decisions O1-O5 (knot spacing, team search, top horizon,
budget, scope). The exploitability gate (<= 0.05 m) still governs any training. Production P8 block unchanged.
