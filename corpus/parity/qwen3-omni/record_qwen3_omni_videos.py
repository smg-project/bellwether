"""Record what the video processor the library builds for Qwen3-Omni computes for the clips of a class list.

The checkpoint holds no video_preprocessor_config.json, so the library builds Qwen2VLVideoProcessor from its
preprocessor_config.json; this recorder asks it the same way (from_pretrained on a folder that holds that one file, no
network). The checkpoint's processor passes the video arguments of its own defaults to that class (a per-frame pixel
budget of its own), less the keys it takes for itself before the call; this recorder reads those defaults from the
library's Qwen3OmniMoeProcessorKwargs and passes them the same way. No code of the checkpoint is run. A clip is handed
as its frames, a uint8 tensor of frames x height x width x 3, checked first against the sha256 its class list names,
with do_sample_frames=False so no frame is picked or dropped. The rows hold the grid, the shape and the digests of
pixel_values_videos.

    python -I -B record_qwen3_omni_videos.py --inputs <dir> --lists <dir> --config-dir <dir> \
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
from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import Qwen3OmniMoeProcessorKwargs

# The video arguments the processor takes for itself before it calls the video processor.
TAKEN_BY_THE_PROCESSOR = ("seconds_per_chunk", "position_id_per_seconds", "use_audio_in_video")

BUILT_KEYS = (
    "size",
    "patch_size",
    "temporal_patch_size",
    "merge_size",
    "image_mean",
    "image_std",
    "do_resize",
    "do_rescale",
    "rescale_factor",
    "do_normalize",
    "do_convert_rgb",
    "resample",
)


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
    return {
        "grid_thw": [int(v) for v in out["video_grid_thw"].reshape(-1).tolist()],
        "shape": list(values.shape),
        **digests(values),
    }


def entries(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def checked_bytes(inputs: Path, entry: dict) -> bytes:
    data = (inputs / entry["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise SystemExit(f"{entry['file']}: not the bytes the class list names")
    return data


def plain(value):
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    return value if isinstance(value, (int, float, str, bool, list, type(None))) else str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True, help="the directory of the raw clips")
    parser.add_argument("--lists", type=Path, required=True, help="the directory that holds videos.jsonl")
    parser.add_argument("--config-dir", type=Path, required=True, help="a directory holding preprocessor_config.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    raw = (args.config_dir / "preprocessor_config.json").read_bytes()
    processor = Qwen2VLVideoProcessor.from_pretrained(args.config_dir, local_files_only=True)
    defaults = Qwen3OmniMoeProcessorKwargs._defaults["videos_kwargs"]
    video_kwargs = {key: value for key, value in defaults.items() if key not in TAKEN_BY_THE_PROCESSOR}
    pins = {
        "kind": "pins",
        "reference": (
            "the Qwen2VLVideoProcessor the library builds from the checkpoint's preprocessor_config.json, "
            "called with the video arguments of the library's Qwen3OmniMoeProcessor"
        ),
        "checkpoint": args.checkpoint,
        "revision": args.revision,
        "preprocessor_config_sha256": hashlib.sha256(raw).hexdigest(),
        "libraries": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "pillow": PIL.__version__,
            "numpy": np.__version__,
        },
        "processor": {
            "video_class": type(processor).__name__,
            "built": {key: plain(getattr(processor, key, None)) for key in BUILT_KEYS},
        },
        "video_call": {"do_sample_frames": False, **plain(video_kwargs)},
        "left_out_of_the_call": list(TAKEN_BY_THE_PROCESSOR),
    }
    rows = [pins]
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
                    **video_kwargs,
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
