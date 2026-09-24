# Fixed 1-second and 2-second results

## One-second fix

The original 1 s run learned accurate encounter derivatives but failed global
VI, obstacle, and monotonicity checks. Adding worst-5% obstacle and monotonicity
penalties with weight 1.0 fixed the inequalities but competed too strongly with
the VI objective.

The successful balance uses structural weight 0.5 and reduces Adam learning
rate from 1e-4 to 3e-5 during the fixed-horizon hold. Both seeds then passed all
11 checks. Final uniform VI means were 0.03344 and 0.03220.

One-second output:
`output/exact_boundary_step9_balanced_structure_1s_20260920`

## Two-second promotion

The same method was expanded to 2 s over 15,000 updates and held for another
15,000. Both seeds finished with only the head-on VI mean narrowly above the
0.05 limit. A final fixed-horizon continuation changed 10% of the batch from
uniform to broad-domain head-on residual samples. No value or slope labels were
used.

After 10,000 continuation updates, both seeds passed all 11 checks stably.
Final uniform VI means were 0.03818 and 0.04572, and X=4 m head-on slopes were
-1.6022 and -1.6046 m/s against the exact -1.6000 m/s.

Two-second outputs:

- `output/exact_boundary_step10_balanced_structure_2s_20260920`
- `output/exact_boundary_step11_headon_hold_2s_20260920`

## Ten-second method

The offline 10 s trainer now incorporates the complete proven recipe: encounter
replay, broad head-on residual samples, structural tail penalty, reduced hold
learning rate, resumable RNG-aware checkpoints, and automatic visualizations.

