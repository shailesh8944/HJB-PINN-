# Valid -145 degree condition

DJEGDI validly ran the 4 m, bearing 0, relative heading -145 degree condition
with the fixed Schmitt min-max selector. Both vessels acted strongly: pursuer
turned -62.3 deg, evader turned +55.9 deg. The pursuer selector differed from
raw on 9/15 samples and the evader on 5/15. Capture occurred at 0.286 m.

The initial learned value predicted +0.952 m escape margin but realized margin
was -0.714 m, a +1.666 m false-safe error for this controller/online-plant
combination. All states stayed in the trained domain and rate was 1.14 Hz.
This is evidence that visible action strength/branch consistency does not fix
the value boundary. It is a controller diagnostic and a new false-safe audit
case, not validation of the 9D capture set.

Artifact: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_224515_symmetrised/`.
