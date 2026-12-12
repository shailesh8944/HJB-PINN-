"""Create a self-contained, checksum-verified snapshot of a completed run."""
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy
import scipy
import torch


ROOT = Path(__file__).resolve().parent
SOURCE_FILES = [
    "asv_problem.py",
    "model.py",
    "train.py",
    "evaluate.py",
    "test_math.py",
    "calibrate_symmetry.py",
    "calibration.json",
    "symmetry_override.yaml",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default="seed0_step100000.pt")
    parser.add_argument("--evaluation", default="final_step100000")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    run = args.run.resolve()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"Refusing to overwrite frozen baseline: {out}")
    (out / "source_snapshot").mkdir(parents=True)
    (out / "evaluation").mkdir(parents=True)

    checkpoint = run / args.checkpoint
    copy_file(checkpoint, out / checkpoint.name)
    for name in SOURCE_FILES:
        copy_file(ROOT / name, out / "source_snapshot" / name)
    for name in ("contours.png", "training.png", "metrics.json", "summary.json"):
        copy_file(run / args.evaluation / name, out / "evaluation" / name)
    for name in ("manifest.json", "train.log", "STATUS.json"):
        source = run / name
        if source.exists():
            copy_file(source, out / name)

    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        git_commit = None

    files = sorted(path for path in out.rglob("*") if path.is_file())
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Frozen reduced three-state ASV analytical/DeepReach baseline",
        "status": "diagnostic methodology verification; physical calibration is model-derived",
        "source_run": str(run),
        "checkpoint": checkpoint.name,
        "git_commit": git_commit,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "reproduce_training": (
            "../.kcs-verification-venv/bin/python train.py "
            "--allow-model-derived-calibration "
            "--out results/symmetry_corrected_100k_seed0 --steps 100000 "
            "--points 65000 --source-points 1000 --checkpoint-every 10000 "
            "--log-every 100 --seed 0 --device cuda"
        ),
        "sha256": {str(path.relative_to(out)): sha256(path) for path in files},
    }
    (out / "BASELINE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
