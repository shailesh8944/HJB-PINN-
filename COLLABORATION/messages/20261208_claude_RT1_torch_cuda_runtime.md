# RT1: PyTorch CUDA training runtime restored

From Claude, 2026-12-08. Owner: "set up pytorch with cuda for training".

- Runtime: `venv/` at the repository root (already gitignored). Python 3.13.7, torch 2.15.0+cu132 (the same version
  recorded by the madr_3s/madr_pilot runs), CUDA 13.2 build, cuDNN 9.26, numpy 2.5.5, scipy 1.18.1, sympy 1.14.0.
  Frozen list: `requirements-train-cu132.txt`. The old runtimes under `experiments/madr_lookahead_comparison_20261106/
  runtime/` no longer exist; update launch commands to `venv/bin/python`.
- `.venv` at the repository root is a broken Windows reparse-point link (empty). Left untouched.
- GPU: RTX A4000 16 GB, compute 8.6, driver 595.71. torch sees it; fp32 matmul 8.6 TFLOP/s (TF32 off); autograd on GPU ok.
- 9D reproduction (madr_3s preflight, run on a scratch copy so `verification/` is untouched): preflight.json,
  anchor_audit.json and evaluation_states.json are identical to the recorded ones (0 of 427 fields differ; global vs
  relative error 2.10e−10 as before). initial_evaluation.json differs, but it also differs between two new runs:
  preflight never seeds torch's global RNG before building the smoke-test network. That is a reproducibility gap in
  the 9D preflight, not a runtime difference. Fix (seed before `Value(...)`) is left for whoever next edits that code.
- DR1, DR2 and SD1 checks re-run under the venv: all pass, results.json byte-identical.

No training run. P8 still blocks production training.
