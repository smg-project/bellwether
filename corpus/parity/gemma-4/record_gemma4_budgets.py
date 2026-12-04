"""Record what the Gemma 4 image processor computes at the soft-token budgets the stored fingerprints leave out.

gemma4_preprocess_fingerprints.json holds every image case at the budgets 280 and 70. The class accepts 70, 140, 280,
560 and 1120; this records the synthetic cases of that file's generator at 140, 560 and 1120, by the generator's own
seeded images, processor settings and digests, which it loads from the file beside this one. The first row names the
budgets, the generator's sha256 and the library pins.

    python -I -B record_gemma4_budgets.py --out <file>
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy
import torch
import transformers

BUDGETS = (140, 560, 1120)
GENERATOR = Path(__file__).with_name("generate_gemma4_preprocess_fingerprints.py")


def load_generator():
    spec = importlib.util.spec_from_file_location("generate_gemma4_preprocess_fingerprints", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gen = load_generator()
    rows = [
        {
            "kind": "pins",
            "reference": (
                "transformers/models/gemma4/image_processing_gemma4.py (torchvision backend), by the generator"
            ),
            "generator": GENERATOR.name,
            "generator_sha256": hashlib.sha256(GENERATOR.read_bytes()).hexdigest(),
            "budgets": list(BUDGETS),
            "processor": {"patch_size": gen.PATCH_SIZE, "pooling_kernel_size": gen.POOLING_KERNEL_SIZE},
            "libraries": {
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "numpy": numpy.__version__,
            },
        }
    ]
    for budget in BUDGETS:
        for name, width, height, seed in gen.SYNTHETIC_CASES:
            # the case name and source in the generator's own form
            rows.append(gen.record(f"{name}_{budget}", {"seed": seed}, [gen.seeded_image(width, height, seed)], budget))
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"{len(rows) - 1} rows at budgets {list(BUDGETS)} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
