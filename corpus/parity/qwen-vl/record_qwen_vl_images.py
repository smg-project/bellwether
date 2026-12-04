"""Record what the image processor class a Qwen-VL checkpoint names computes for the pictures of a class list.

Each checkpoint's preprocessor_config.json names a class the library itself defines (Qwen2VLImageProcessor, or its
older name with the Fast suffix, which the library maps to the same class); the class is built with every key of
that file but those that name a class. No code of the checkpoint is run. A picture is handed as a Pillow RGB image,
checked first against the sha256 its class list names. The rows hold the grid, the shape and the digests of
pixel_values.

    python -I -B record_qwen_vl_images.py --inputs <dir> --lists <dir> --preprocessor-config <file> \
        --checkpoint <id> --revision <commit> --out <file>
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import PIL
import torch
import transformers
from PIL import Image

CLASS_KEYS = ("image_processor_type", "processor_class", "auto_map")


def digests(values: torch.Tensor) -> dict:
    values = values.to(torch.float32).contiguous()
    return {
        "f32_sha256": hashlib.sha256(values.numpy().tobytes()).hexdigest(),
        "f16_sha256": hashlib.sha256(values.to(torch.float16).numpy().tobytes()).hexdigest(),
        "bf16_sha256": hashlib.sha256(values.to(torch.bfloat16).view(torch.int16).numpy().tobytes()).hexdigest(),
    }


def answer(call) -> dict:
    try:
        out = call()
    except Exception as err:  # the class's own refusal is a row of its own
        return {"refused": f"{type(err).__name__}: {err}"}
    values = out["pixel_values"]
    return {
        "grid_thw": [int(v) for v in torch.as_tensor(out["image_grid_thw"]).reshape(-1).tolist()],
        "shape": list(values.shape),
        **digests(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--lists", type=Path, required=True)
    parser.add_argument("--preprocessor-config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.preprocessor_config.read_bytes()
    config = json.loads(raw)
    cls = getattr(transformers, config["image_processor_type"])
    kwargs = {k: v for k, v in config.items() if k not in CLASS_KEYS}
    rows = [
        {
            "kind": "pins",
            "reference": "the image processor class the checkpoint names, built with its preprocessor_config.json",
            "checkpoint": args.checkpoint,
            "revision": args.revision,
            "preprocessor_config_sha256": hashlib.sha256(raw).hexdigest(),
            "libraries": {
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "pillow": PIL.__version__,
                "numpy": np.__version__,
            },
            "processor": {"image_class": cls.__name__, "kwargs": kwargs, "keys_left_out": list(CLASS_KEYS)},
        }
    ]
    for line in (args.lists / "images.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        data = (args.inputs / entry["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise SystemExit(f"{entry['file']}: not the bytes the class list names")
        width, height = entry["tags"]["w"], entry["tags"]["h"]
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        row = {"name": entry["name"], "decoded_wh": [width, height], "rgb_sha256": entry["sha256"]}
        row.update(answer(lambda p=pixels: cls(**kwargs)(images=[Image.fromarray(p)], return_tensors="pt")))
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    refused = sum("refused" in row for row in rows)
    print(f"{args.out.name}: {len(rows) - 1} rows, {refused} refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
