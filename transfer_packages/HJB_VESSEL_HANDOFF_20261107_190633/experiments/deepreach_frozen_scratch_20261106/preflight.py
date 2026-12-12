#!/usr/bin/env python3
"""Fail-closed launch checks for the clean frozen-plant experiment."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "experiment.json"
SOURCE = ROOT / "source"
REQUIRED_SOURCE = (
    "config.py", "hydrodynamics.py", "vessel_dynamics.py", "value_network.py",
    "controlled_tests.py", "equivariant_value.py", "train_frozen.py",
)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_teacher(cfg):
    gate = cfg["teacher_gate"]
    dataset = ROOT / gate["dataset"]
    record = ROOT / gate["verification"]
    if not dataset.is_file() or not record.is_file():
        return False, "verified teacher dataset or verification record is absent"
    evidence = json.loads(record.read_text())
    required_true = (
        "finite", "domain_contained", "multistart_agreement",
        "reflection_pass", "dt_refinement_pass", "independent_best_responses",
    )
    missing = [k for k in required_true if evidence.get(k) is not True]
    if missing:
        return False, "verification fields are not true: " + ", ".join(missing)
    if float(evidence.get("max_exploitability", math.inf)) > gate["max_exploitability"]:
        return False, "exploitability exceeds the prespecified threshold"
    if float(evidence.get("max_reflection_value_error", math.inf)) > gate["max_reflection_value_error"]:
        return False, "reflection value error exceeds the threshold"
    if float(evidence.get("max_reflection_costate_error", math.inf)) > gate["max_reflection_costate_error"]:
        return False, "reflection costate error exceeds the threshold"
    if float(evidence.get("max_dt_value_error_m", math.inf)) > gate["max_dt_value_error_m"]:
        return False, "time-step refinement error exceeds the threshold"
    if evidence.get("dataset_sha256") != sha256(dataset):
        return False, "teacher dataset hash does not match its verification record"
    data = np.load(dataset, allow_pickle=False)
    if not {"states", "horizons", "values"}.issubset(data.files):
        return False, "teacher dataset lacks states, horizons or values"
    states, horizons, values = data["states"], data["horizons"], data["values"]
    if states.ndim != 2 or states.shape[1] != 9:
        return False, "teacher states must have shape [N,9]"
    if horizons.ndim != 1 or values.shape != (states.shape[0], horizons.size):
        return False, "teacher value table has inconsistent dimensions"
    if not np.isfinite(states).all() or not np.isfinite(horizons).all() or not np.isfinite(values).all():
        return False, "teacher dataset contains non-finite data"
    return True, f"verified teacher gate passed for {states.shape[0]} states"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-teacher", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(CONFIG.read_text())
    missing = [name for name in REQUIRED_SOURCE if not (SOURCE / name).is_file()]
    if missing:
        raise SystemExit("missing source files: " + ", ".join(missing))
    hashes = {name: sha256(SOURCE / name) for name in REQUIRED_SOURCE}
    recorded = json.loads((SOURCE / "source_manifest.json").read_text())
    if hashes != recorded["sha256"]:
        raise SystemExit("source snapshot hash mismatch; refusing launch")
    teacher_ok, teacher_message = check_teacher(cfg)
    torch_available = importlib.util.find_spec("torch") is not None
    cuda_available = False
    if torch_available:
        import torch
        cuda_available = torch.cuda.is_available()
    result = {
        "source_integrity": True,
        "from_scratch": cfg["from_scratch"],
        "torch_available": torch_available,
        "cuda_available": cuda_available,
        "teacher_gate": teacher_ok,
        "teacher_message": teacher_message,
        "production_launch_allowed": teacher_ok and torch_available and cuda_available,
    }
    print(json.dumps(result, indent=2))
    if args.require_teacher and not teacher_ok:
        raise SystemExit(2)
    if args.require_teacher and not torch_available:
        raise SystemExit("PyTorch is not installed in the selected Python environment")
    if args.require_teacher and not cuda_available:
        raise SystemExit("CUDA is not available in the selected PyTorch environment")


if __name__ == "__main__":
    main()
