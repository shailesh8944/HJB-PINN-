# Near-head-on supervision inspection

Inspected nine retained seed1 stage4 datasets:6912 starting states and437349 player suffix rows (not independent samples). Defined neighborhood X4..6m,abs(Y)<=.25m,heading within5deg ofheadon. Near rest means all six velocity/rate components individually <=.1 in their respective units. Zero starting states in geometry neighborhood.156 suffix rows in geometry neighborhood, zero also near rest. This is limited coverage evidence for this specific neighborhood and inspected datasets; it says nothing definitive about earlier datasets or PDE collocation coverage. Evidence target_coverage.json,suffix_coverage.json.

Paired fixed-strategy outcomes, same frozen seed1 model/query1.3s,dt.025,5m180deg:
Window1.3s: self minimum3.99772m,turning prefix3.89624m.
Window1.5s: self3.74990m,turn3.64225m.
Window3s: self1.82390m,turn2.17492m.
Window5s: self captured3.8s,turn min1.66859m without capture.
178deg has same direction of short-versus-long preference. These are strategy rollout comparisons, not reruns of the training MPC optimizer or certified game values. They show that the identified long-term beneficial turn is penalized relative to self-play by this short-window separation objective at the initial state. Short-horizon targets can therefore lack incentive for this particular early turn. Does not prove a3s-trained policy will solve the problem or eliminate exact symmetry.

Combined issues: thin task-neighborhood coverage, short-window objective tradeoff, and smooth intrinsic reflection constraint at exact headon. Proposed next bounded diagnostic: explicit near-headon target fixtures and3s curriculum candidate after current run evaluations, retain old regressions and address exact symmetry separately. No training edits/start or real-vessel deployment performed. Real-vessel autonomous pursuit-evasion not recommended given reproduced evader weakness and unresolved model/plant timing mismatch; isolated supervised plant calibration is a different future task requiring concrete setup.
