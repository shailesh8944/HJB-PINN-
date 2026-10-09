"""Isolate PDE-weight effects from exactly matched pretrained checkpoints."""
import argparse
import copy
import json
import time
from pathlib import Path

import torch

from controlled_tests import joint, load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pretraining-study", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a new output directory")
    source = json.loads((args.pretraining_study / "manifest.json").read_text())
    settings = source["settings"]
    args.joint_steps, args.batch, args.horizon = settings["joint_steps"], settings["batch"], settings["horizon"]
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    manifest = dict(settings=dict(settings, device=args.device, source=str(args.pretraining_study)),
                    pretraining=[], runs=[], status="running")
    started = time.monotonic()
    for pretrain in source["pretraining"]:
        if pretrain["name"] != "scaled":
            continue
        model, ck = load_model(pretrain["stages"][-1]["checkpoint"], args.device)
        for factor, name in [(0.1, "scaled_gentle_lambda10"), (0.01, "scaled_gentle_lambda100"),
                             (0., "terminal_only_control")]:
            cfg = dict(ck["experiment"], name=name, pde_weight=ck["experiment"]["pde_weight"] * factor,
                       lr=settings["lr"] / 10, curric_frac=1., weight_factor=factor,
                       source_checkpoint=pretrain["stages"][-1]["checkpoint"])
            directory = args.out / f"seed{cfg['seed']}_{name}"
            directory.mkdir()
            branch = copy.deepcopy(model)
            opt = torch.optim.Adam(branch.parameters(), lr=cfg["lr"])
            opt.load_state_dict(copy.deepcopy(ck["opt"]))
            stages = joint(branch, opt, cfg, args, directory, args.device)
            manifest["runs"].append(dict(name=name, seed=cfg["seed"], config=cfg, stages=stages))
            (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    manifest.update(status="complete", elapsed_seconds=time.monotonic() - started)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"COMPLETE: {manifest['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
