# Both-player Section III implementation and launch

Owner authorized implementation after the detailed paper review. New isolated experiment: experiments/madr_section3_20261106/ . Production remains blocked.

Implemented and tested: separate pursuer-min and evader-max searches against frozen neural opponent feedback; policy-generated nominal sequences; per-step Gaussian exploration with incumbent retention and elliptical actuator projection; 100 candidates x10 refinements with maximum step .02 s; continuous times; initial plus suffix-minimum trajectory labels with correct remaining-time indices and truncation before the first minimum; equal per-parent trajectory weighting; frozen accepted shorter-horizon terminal values for .2 s lookahead extension; checkpoint/data/search provenance; saved RNG states; stage gates and previous-horizon retests.

Stage schedule .2 -> .4 -> .5 s, seeds0/1/2, max6000 updates per stage, checks every2000, 768 starting states refreshed every1000 updates after initial PDE warmup. Model, frozen physics, thrust ellipse and raw HJI deployment convention preserved. Optional paper-L2 gradient weighting and final-stage Eq.12 false-safe fine tuning are implemented/tested but disabled in the initial data-method experiment. No claimed exact reproduction of the single-player pretraining procedure; initial PDE warmup supplies a meaningful two-player opponent.

Verification: inherited physics/model checks and new section3_preflight.json passed. Tests include both player's incumbent improvement, winning-trajectory replay, continuous time, suffix-minimum values/cutoff, bootstrap eligibility, frozen model independence, control constraints and optional losses. Run section3_001 launched; all source/config and preflight hashes stored. No 1 s or 15 s run authorized by this configuration.

Prior hold05 experiment completed: all three PDE baselines failed at10000; MPC seeds0 and2 passed the reused16-state screening at9000, seed1 failed at10000. Seed0 then failed the unseen64-state check with one reflected false-safe pair. Thus no globally accepted checkpoint. Sparse transient combinations remain a concern; this new method experiment does not silently change the target-state sampler. Further state coverage changes must be identified separately.

Files changed: new experiment source/config/README and this handoff; task/status documentation. Existing experiments are preserved. Approximate response labels and learned terminal predictions are not verified game values or safety certificates.
