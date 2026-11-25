Claim: One live MADR checkpoint MAVSIM head-on diagnostic completed; evader captured by1m criterion at9s. Not accepted validation.
Evidence: experiments/mavsim_madr_diagnostic_20261107/{REPORT.md,metrics.json,headon.csv,headon.png,manifest.json,export_check.json,source_snapshot/}.
Uncertainty: exact symmetry, short horizon, sub10Hz callbacks and plant mismatch confound conclusions. Need repeat/offset pairs; no evidence of reliable general evasion yet.
Changed files: existing mavsim_deepreach_controller/{export_model.py,deepreach_policy.py,deepreach_controller.py,start_deepreach.sh}; new separately named model_madr_seed1_20261107 export; collaboration records. Existing model files and training untouched. Added intrinsic reflection support, float64 normalization, optional query horizon/rolling clock and named container. Defaults retain countdown.
Next: fresh reset sessions for repeat4m and +/-0.2m lateral-offset mirror pair. No fabricated outcomes for remaining scenarios.
