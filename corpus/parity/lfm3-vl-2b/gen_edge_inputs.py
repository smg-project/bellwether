"""The seeded edge pictures of the image processor rows: sizes at and past the bounds the processors name.

``python -I gen_edge_inputs.py --out <dir>`` writes ``<name>.rgb`` (height x width x 3 bytes, row by row) under
``<dir>``; ``--lists <dir>`` writes their class list ``images.jsonl`` with every file's byte count and sha256. The
pixels are made by the two recipes of ``gen_inputs.py`` beside this file. A one-pixel picture sits under every
minimum; a 1 x 250 and a 250 x 1 picture pass an aspect ratio of 200 and a 199 x 1 picture sits under it; the
4097 x 4096 picture passes every maximum (50 MB, made, not stored).
"""

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("gen_inputs", HERE / "gen_inputs.py")
gen_inputs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gen_inputs)

# name, width, height, recipe
EDGES = (
    ("edge_1x1", 1, 1, "lcg"),
    ("edge_1x250", 1, 250, "gradient"),
    ("edge_250x1", 250, 1, "lcg"),
    ("edge_199x1", 199, 1, "gradient"),
    ("edge_4097x4096", 4097, 4096, "gradient"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the directory the raw files are written under")
    parser.add_argument("--lists", type=Path, help="write images.jsonl under this directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    images = []
    for name, width, height, recipe in EDGES:
        data = gen_inputs.picture(width, height, recipe).tobytes()
        (args.out / f"{name}.rgb").write_bytes(data)
        how = "gradient" if recipe == "gradient" else f"lcg seeded with {gen_inputs.PICTURE_SEED}"
        images.append(gen_inputs.entry(name, f"{name}.rgb", data, {"class": recipe, "w": width, "h": height}, how))
    if args.lists is not None:
        (args.lists / "images.jsonl").write_text("".join(json.dumps(e) + "\n" for e in images), encoding="utf-8")
    print(f"{len(images)} edge pictures under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
