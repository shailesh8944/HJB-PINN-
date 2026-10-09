# KCS 35-degree Nomoto identification

This workflow independently checks the selected published Nomoto-I parameters
against six KCS free-running traces at +35 and -35 degrees.

Run from `hji_verification/five_state`:

```bash
../../.kcs-verification-venv/bin/python identification/fit_nomoto_35.py
```

Inputs and their source URLs and hashes are in `data/`. Outputs are written to
`results/identified_parameters.json`, `results/digitized_curves.csv`, and
`results/nomoto_35_identification.png`.

The speed-aware fit uses the measured time-varying speed because a 35-degree
KCS turn loses more than half its initial speed. The fixed-speed fit is retained
only to demonstrate the parameter bias created by omitting this speed loss.
