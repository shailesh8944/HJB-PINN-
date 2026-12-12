# Five-state KCS Nomoto DeepReach

The adaptation of Mitchell's almost-analytic Dubins-car method is described in
`MITCHELL_METHOD_ADAPTATION.md`. Characteristic and shooting primitives are in
`shooting_reference.py`.

The supporting literature and the verification hierarchy are summarized in
`LITERATURE_REVIEW_SEMI_ANALYTIC.md`.

States are `(x/R, y/R, psi, q_e, q_p)` in the evader-fixed frame. The yaw-rate
states obey `q'=(u-q)/Tbar`; normalized rudder commands lie in `[-1,1]`.

The reproducible benchmark uses the deterministic Nomoto-I formulation applied
to KCS by Lotovskyi et al. (2026), DOI `10.1201/9781003795490-16`. The paper
uses rudder commands over `[-35,35] deg` and compares its 35-degree KCS turning
circle with SIMMAN data at 24 kn. Its published regressions give
`K=0.0703185 1/s`, `T=34.2848522 s`, and `Tbar=1.4727106`.

See `SOURCE.md` for the derivation and the paper's reported validation errors.

Run algebra checks:

```bash
../../.kcs-verification-venv/bin/python test_math.py
```

Run a wiring experiment:

```bash
../../.kcs-verification-venv/bin/python train.py --out results/wiring --steps 2000 --device cuda
```

The trainer contains no grid or analytical value labels.
