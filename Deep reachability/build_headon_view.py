"""Inject computed scene data into the inspectable encounter visualization."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    scenes = json.loads(args.scenes.read_text())
    template = Path(__file__).with_name("headon_view.html").read_text()
    encoded = json.dumps(scenes, separators=(",", ":")).replace("</", "<\\/")
    result = template.replace("__SCENES_JSON__", encoded)
    if len(result.encode()) >= 1_000_000:
        raise ValueError("inline visualization exceeds 1 MB")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(result)
    print(f"{args.out}: {len(result.encode())} bytes; {len(scenes['items'])} saved stages")


if __name__ == "__main__":
    main()
