"""Record what the Gemma 4 video processor computes for the clips of a class list.

The reference is the library's own Gemma4VideoProcessor, built with every value of the `video_processor` section of
the checkpoint's processor_config.json but those that name a class. No code of the checkpoint is run. A clip is handed
as its frames, a uint8 tensor of frames x height x width x 3, checked first against the sha256 its class list names,
with do_sample_frames=False so no frame is picked or dropped. The rows hold the shape and the digests of
pixel_values_videos (padded to the budget's patches, as the class pads them), the soft-token count, the patch grid
the real positions span (width x height) and the digest of the position ids.

    python -I -B record_gemma4_videos.py --inputs <dir> --lists <dir> --processor-config <file> \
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
from transformers.models.gemma4.video_processing_gemma4 import Gemma4VideoProcessor

CLASS_KEYS = ("video_processor_type", "processor_class", "auto_map")


def digests(values: torch.Tensor) -> dict:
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
    values = out["pixel_values_videos"]
    positions = torch.as_tensor(out["video_position_ids"]).to(torch.int64).contiguous()
    real = positions[0, 0][(positions[0, 0] >= 0).all(dim=-1)]
    return {
        "shape": list(values.shape),
        **digests(values),
        "num_soft_tokens": int(torch.as_tensor(out["num_soft_tokens_per_video"]).reshape(-1)[0]),
        "patch_grid_wh": [int(real[:, 0].max()) + 1, int(real[:, 1].max()) + 1] if len(real) else [0, 0],
        "position_ids_sha256": hashlib.sha256(positions.numpy().tobytes()).hexdigest(),
    }


def entries(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def checked_bytes(inputs: Path, entry: dict) -> bytes:
    data = (inputs / entry["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise SystemExit(f"{entry['file']}: not the bytes the class list names")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True, help="the directory of the raw clips")
    parser.add_argument("--lists", type=Path, required=True, help="the directory that holds videos.jsonl")
    parser.add_argument("--processor-config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.processor_config.read_bytes()
    section = json.loads(raw)["video_processor"]
    kwargs = {key: value for key, value in section.items() if key not in CLASS_KEYS}
    rows = [
        {
            "kind": "pins",
            "reference": "the library's Gemma4VideoProcessor, built with the video_processor section of the config",
            "checkpoint": args.checkpoint,
            "revision": args.revision,
            "processor_config_sha256": hashlib.sha256(raw).hexdigest(),
            "libraries": {
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "pillow": PIL.__version__,
                "numpy": np.__version__,
            },
            "processor": {
                "video_class": Gemma4VideoProcessor.__name__,
                "kwargs": kwargs,
                "keys_left_out": list(CLASS_KEYS),
            },
            "video_call": {"do_sample_frames": False},
        }
    ]
    processor = Gemma4VideoProcessor(**kwargs)
    for entry in entries(args.lists / "videos.jsonl"):
        data = checked_bytes(args.inputs, entry)
        width, height, count = entry["tags"]["w"], entry["tags"]["h"], entry["tags"]["frames"]
        frames = np.frombuffer(data, dtype=np.uint8).reshape(count, height, width, 3).copy()
        row = {"name": entry["name"], "frame_wh": [width, height], "total_frames": count}
        row.update(
            answer(
                lambda f=frames: processor(
                    videos=[torch.from_numpy(f)],
                    do_sample_frames=False,
                    return_tensors="pt",
                )
            )
        )
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    refused = sum("refused" in row for row in rows)
    print(f"{args.out.name}: {len(rows) - 1} rows, {refused} refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
