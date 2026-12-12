#!/usr/bin/env python3
"""Freeze raw-HJI targets around the two assisted MAVSIM false-safe cases.

This script creates no teacher labels.  It records the accepted ensemble's raw
value, costate and Isaacs controls on reflection-closed perturbations of the
observed initial states.  These states are inputs to an independent game
solver; MAVSIM outcomes and assisted commands are evidence only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CTRL = ROOT / "mavsim_deepreach_controller"
sys.path.insert(0, str(CTRL))
from deepreach_policy import DeepReachPolicy, REFLECT  # noqa: E402

OUT = Path(__file__).resolve().parent
HORIZON = 15.0
PLANT_HASH = "a868286c610735f8fac7fba7b3fe2b63f34867940bac8a949a0e3f0130c12c02"
RUNS = {
    "headon_4m": CTRL / "journal_results/scenarios_20261102/20261105_230237_symmetrised/raw_controller_log.csv",
    "minus145_4m": CTRL / "journal_results/scenarios_20261102/20261105_225801_symmetrised/raw_controller_log.csv",
}
MODELS = sorted(CTRL.glob("model_ens_*.npz"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def observed_state(path: Path) -> tuple[np.ndarray, dict]:
    rows = list(csv.DictReader(path.open()))
    row = next(r for r in rows if r["phase"] == "policy")
    z = np.array([float(row[k]) for k in
                  ("X", "Y", "psi_rel", "ue", "ve", "up", "vp", "re", "rp")])
    evidence = {
        "source": str(path),
        "sim_time_s": float(row["sim_time_s"]),
        "observed_initial_value": float(row["V"]),
        "observed_initial_separation_m": float(row["separation_m"]),
    }
    return z, evidence


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def perturbations(anchor: np.ndarray):
    # The axes that exposed the failure: near symmetry, range boundary and
    # low-speed startup.  Values stay within the trained domain.
    for dh in (-5., -1., 0., 1., 5.):
        for db in (-2., 0., 2.):
            for dr in (-.25, 0., .25):
                z = anchor.copy()
                r = max(1.05, math.hypot(z[0], z[1]) + dr)
                b = math.atan2(z[1], z[0]) + math.radians(db)
                z[0], z[1] = r*math.cos(b), r*math.sin(b)
                z[2] = wrap(z[2] + math.radians(dh))
                yield dh, db, dr, z


def main():
    if len(MODELS) != 6:
        raise SystemExit(f"expected six accepted ensemble exports, found {len(MODELS)}")
    policy = DeepReachPolicy(",".join(map(str, MODELS)), symmetrise=True)
    rows, anchors = [], {}
    seen = set()
    for anchor_id, path in RUNS.items():
        z0, evidence = observed_state(path)
        anchors[anchor_id] = {"z": z0.tolist(), **evidence}
        for dh, db, dr, z in perturbations(z0):
            for reflected in (False, True):
                q = z*REFLECT if reflected else z
                key = tuple(np.round(q, 10))
                if key in seen:
                    continue
                seen.add(key)
                value, grad = policy.value_gradient(q, HORIZON)
                tp, te = policy.controls(grad)
                rows.append({
                    "id": f"{anchor_id}_dh{dh:+g}_db{db:+g}_dr{dr:+.2f}_R{int(reflected)}",
                    "anchor": anchor_id,
                    "reflection": reflected,
                    "z": q.tolist(),
                    "raw_hji": {
                        "value_m": float(value),
                        "gradient": grad.tolist(),
                        "pursuer_tau": tp.tolist(),
                        "evader_tau": te.tolist(),
                    },
                    "teacher": None,
                    "teacher_status": "requires independent bounded-exploitability solve",
                })

    manifest = {
        "status": "audit_targets_only_no_teacher_labels",
        "purpose": "raw-HJI false-safe repair pilot",
        "horizon_s": HORIZON,
        "capture_radius_m": 1.0,
        "state_convention": ["X", "Y", "psi_rel", "u_e", "v_e", "u_p", "v_p", "r_e", "r_p"],
        "plant": "frozen symmetric no-Coriolis",
        "plant_hash": PLANT_HASH,
        "models": [{"path": str(p), "sha256": sha256(p)} for p in MODELS],
        "anchors": anchors,
        "n_states": len(rows),
        "states": rows,
        "prohibitions": [
            "MAVSIM outcome is not a teacher value",
            "branch-selector output is not a teacher action",
            "yaw-hold output is not a teacher action",
            "line-of-sight steering is not a teacher action",
        ],
        "acceptance": {
            "independent_exploitability_gap_max_m": 0.05,
            "reflection_value_error_max_m": 1e-6,
            "reflection_action_sign_consistency_required": True,
            "dt_s": [0.05, 0.02],
            "domain_exits_allowed": 0,
        },
    }
    (OUT / "target_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    values = np.array([r["raw_hji"]["value_m"] for r in rows])
    report = {
        "n_states": len(rows),
        "value_min_m": float(values.min()),
        "value_max_m": float(values.max()),
        "predicted_capture_count": int((values <= 0).sum()),
        "predicted_escape_count": int((values > 0).sum()),
        "anchors": anchors,
        "next_gate": "independent bounded-exploitability solutions; no training before pass",
    }
    (OUT / "audit_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
