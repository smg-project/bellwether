"""The seeded inputs of the LFM3-VL processor rows: six pictures and eight clips as raw RGB bytes.

``python -I gen_inputs.py --out <dir>`` writes ``<name>.rgb`` (a picture: height x width x 3 bytes, row by row)
and ``<name>.raw`` (a clip: its frames one after the other, each as a picture) under ``<dir>``;
``--lists <dir>`` writes the class lists ``images.jsonl`` and ``videos.jsonl`` with every file's byte count and
sha256. Only numpy is needed, and nothing is decoded: a consumer hands the bytes to its preprocessing as pixels.

Two recipes make the pixels. ``gradient``: the pixel at column x of row y is ``(y % 256, x % 256, (x + y) % 256)``.
``lcg``: the linear congruential generator ``state = state * 1664525 + 1013904223 (mod 2**32)`` is stepped once for
every channel of every pixel, row by row, and the channel is the state's top byte. A picture is one recipe; the
first frame of a clip is the gradient and frame ``i`` (from 1) is ``lcg`` seeded with ``60 + i``.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MULTIPLIER, INCREMENT = 1_664_525, 1_013_904_223

# name, width, height, recipe
PICTURES = (
    ("pica_200x150", 200, 150, "gradient"),
    ("picb_640x480", 640, 480, "lcg"),
    ("picc_1000x700", 1000, 700, "gradient"),
    ("picd_37x29", 37, 29, "lcg"),
    ("pice_2048x1536", 2048, 1536, "lcg"),
    ("picf_333x1001", 333, 1001, "gradient"),
)
PICTURE_SEED = 7

# name, width, height, frames
CLIPS = (
    ("clipa_640x480x4", 640, 480, 4),
    ("clipb_320x240x4", 320, 240, 4),
    ("clipc_96x64x4", 96, 64, 4),
    ("clipd_320x240x5", 320, 240, 5),
    ("clipe_322x238x1", 322, 238, 1),
    ("clipf_640x480x7", 640, 480, 7),
    ("clipg_20x12x4", 20, 12, 4),
    ("cliph_352x288x8", 352, 288, 8),
)
CLIP_SEED = 60


def gradient(width: int, height: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    return np.stack([y % 256, x % 256, (x + y) % 256], axis=-1).astype(np.uint8)


def lcg(width: int, height: int, seed: int) -> np.ndarray:
    """The generator's first ``width * height * 3`` top bytes, by its closed form in arithmetic modulo 2**32:
    after n steps the state is ``a**n * seed + c * (1 + a + ... + a**(n - 1))``."""
    count = width * height * 3
    powers = np.cumprod(np.full(count, MULTIPLIER, dtype=np.uint32), dtype=np.uint32)
    sums = np.cumsum(np.concatenate((np.ones(1, dtype=np.uint32), powers[:-1])), dtype=np.uint32)
    states = powers * np.uint32(seed) + sums * np.uint32(INCREMENT)
    return (states >> np.uint32(24)).astype(np.uint8).reshape(height, width, 3)


def picture(width: int, height: int, recipe: str) -> np.ndarray:
    return gradient(width, height) if recipe == "gradient" else lcg(width, height, PICTURE_SEED)


def clip(width: int, height: int, frames: int) -> np.ndarray:
    return np.stack([gradient(width, height) if i == 0 else lcg(width, height, CLIP_SEED + i) for i in range(frames)])


def entry(name: str, file: str, data: bytes, tags: dict, recipe: str) -> dict:
    return {
        "name": name,
        "file": file,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "tags": tags,
        "recipe": recipe,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the directory the raw files are written under")
    parser.add_argument("--lists", type=Path, help="write images.jsonl and videos.jsonl under this directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    images, videos = [], []
    for name, width, height, recipe in PICTURES:
        data = picture(width, height, recipe).tobytes()
        (args.out / f"{name}.rgb").write_bytes(data)
        how = "gradient" if recipe == "gradient" else f"lcg seeded with {PICTURE_SEED}"
        images.append(entry(name, f"{name}.rgb", data, {"class": recipe, "w": width, "h": height}, how))
    for name, width, height, frames in CLIPS:
        data = clip(width, height, frames).tobytes()
        (args.out / f"{name}.raw").write_bytes(data)
        how = "frame 0 gradient" + (f", frame i lcg seeded with {CLIP_SEED} + i" if frames > 1 else "")
        tags = {"class": "clip", "w": width, "h": height, "frames": frames}
        videos.append(entry(name, f"{name}.raw", data, tags, how))
    if args.lists is not None:
        for file, entries in (("images.jsonl", images), ("videos.jsonl", videos)):
            (args.lists / file).write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    print(f"{len(images)} pictures and {len(videos)} clips under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
