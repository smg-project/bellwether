"""Record what the image section of an Inkling processor_config.json computes for seeded pictures of many sizes.

The section names InklingImageProcessor, which the library itself defines; the class is built with every value of
the section but its type. Each picture is the seeded pattern R=(x*7+y*3)%256, G=(x*5+y*11)%256, B=(x+y*2)%256, each
plus the seed with u8 wraparound. The sizes take widths and heights on both sides of a multiple of the patch side,
because the class adds a column of patches where the width is an exact multiple. The first row names the checkpoint,
the revision, the sha256 of the configuration file, the arguments passed and the library pins. No code of the
checkpoint is run.

    python -I -B record_inkling_images.py --processor-config <file> --checkpoint <id> --revision <commit> --out <file>
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
import transformers
from PIL import Image
from transformers.models.inkling.image_processing_inkling import InklingImageProcessor

# (name, width, height, seed)
CASES = [
    ("seeded_1x1", 1, 1, 0),
    ("seeded_39x39", 39, 39, 1),
    ("seeded_40x40", 40, 40, 2),
    ("seeded_41x41", 41, 41, 3),
    ("seeded_80x40", 80, 40, 4),
    ("seeded_79x81", 79, 81, 5),
    ("seeded_200x150", 200, 150, 6),
    ("seeded_333x77", 333, 77, 7),
    ("seeded_640x480", 640, 480, 8),
    ("seeded_1000x7", 1000, 7, 9),
]


def seeded_image(width: int, height: int, seed: int) -> Image.Image:
    y, x = np.mgrid[0:height, 0:width].astype(np.uint32)
    rgb = np.stack([(x * 7 + y * 3) % 256, (x * 5 + y * 11) % 256, (x + y * 2) % 256], axis=-1)
    return Image.fromarray(((rgb + seed) % 256).astype(np.uint8))


def digests(values: torch.Tensor) -> dict:
    """sha256 of the float32 values and of their bfloat16 rounding, little-endian, in the order of the shape."""
    f32 = values.contiguous().numpy().astype("<f4").tobytes()
    bf16 = values.contiguous().to(torch.bfloat16).view(torch.int16).numpy().astype("<i2").tobytes()
    return {
        "shape": list(values.shape),
        "f32_sha256": hashlib.sha256(f32).hexdigest(),
        "bf16_sha256": hashlib.sha256(bf16).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processor-config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.processor_config.read_bytes()
    section = json.loads(raw)["image_processor"]
    kwargs = {k: v for k, v in sorted(section.items()) if k != "image_processor_type"}
    processor = InklingImageProcessor(**kwargs)
    rows = [
        {
            "kind": "pins",
            "reference": "the library's InklingImageProcessor, which the section names, given its values",
            "checkpoint": args.checkpoint,
            "revision": args.revision,
            "processor_config_sha256": hashlib.sha256(raw).hexdigest(),
            "kwargs": kwargs,
            "libraries": {
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "numpy": np.__version__,
            },
        }
    ]
    for name, width, height, seed in CASES:
        image = seeded_image(width, height, seed)
        out = processor(images=[image], return_tensors="pt")
        rows.append(
            {
                "name": name,
                "width": width,
                "height": height,
                "seed": seed,
                "image_rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "pixel_values": digests(out["pixel_values"]),
                "num_patches": out["num_patches"].tolist(),
            }
        )
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"{len(rows) - 1} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
