# Publication record: MAVSim active 20-second pursuit

This directory is an immutable-style evidence package for controller code `4C2IAK`.

## Main result

The pursuer reduced the initial 4.000 m separation to 1.465 m in the first 10-second cycle. The second active cycle crossed the 1.0 m capture radius at 17.9 s and reached 0.909 m at 18.4 s. All active samples used commanded thrust; no pursuit guard, domain exit, or RPM saturation occurred.

## Interpretation boundary

This is a two-cycle receding-horizon diagnostic. It is not a native 20-second HJI solution and does not certify the capture boundary. The checkpoint is the unaccepted symmetric-action diagnostic export, and the MAVSim plant differs from the training dynamics.

## Contents

- `raw_controller_log.csv`: complete logger output, including warmup and post-control samples.
- `active_policy_samples.csv`: policy and extension samples only.
- `publication_trajectory_data.csv`: compact data behind the publication figure.
- `metrics.json`: numerical summary and provenance.
- `run_config.json`: exact experimental configuration.
- `results_table.csv`: journal-ready numerical table.
- `figure_active20_publication.png/.pdf`: publication figure.
- `journal_section.tex`: ready-to-include LaTeX text and figure block.
- `CHECKSUMS.sha256`: integrity hashes for every packaged artifact.
