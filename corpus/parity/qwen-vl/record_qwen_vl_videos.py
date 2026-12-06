"""Record what the video processor the library builds for a Qwen-VL checkpoint computes for the clips of a class list.

The checkpoints hold no video_preprocessor_config.json, so the library builds Qwen2VLVideoProcessor from their
preprocessor_config.json; this recorder asks it the same way (from_pretrained on a folder that holds that one file, no
network). No code of the checkpoint is run. A clip is handed as its frames, a uint8 tensor of frames x height x width
x 3, checked first against the sha256 its class list names, with do_sample_frames=False so no frame is picked or
dropped. The rows hold the grid, the shape and the digests of pixel_values_videos.

Qwen2_5OmniProcessor hands that class the video arguments of its own defaults (a per-frame size of its own), less the
keys it takes for itself before the call; --omni-call reads those defaults from the library's
Qwen2_5OmniProcessorKwargs and passes them the same way.

    python -I -B record_qwen_vl_videos.py --inputs <dir> --lists <dir> --config-dir <dir> \
        --checkpoint <id> --revision <commit> --out <file> [--omni-call]
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import PIL
import torch
import transformers
from transformers.models.qwen2_5_omni.processing_qwen2_5_omni import Qwen2_5OmniProcessorKwargs
from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

# The video arguments Qwen2_5OmniProcessor takes for itself before it calls the video processor.
TAKEN_BY_THE_OMNI_PROCESSOR = ("seconds_per_chunk", "position_id_per_seconds", "use_audio_in_video")

BUILT_KEYS = (
    "size",
    "min_pixels",
    "max_pixels",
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
    return value if isinstance(value, (int, float, str, bool, list, dict, type(None))) else str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True, help="the directory of the raw clips")
    parser.add_argument("--lists", type=Path, required=True, help="the directory that holds videos.jsonl")
    parser.add_argument("--config-dir", type=Path, required=True, help="a directory holding preprocessor_config.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cap-pixels-per-frame",
        choices=("unset", "true", "false"),
        default="unset",
        help="the call's cap_pixels_per_frame; unset keeps the library's default",
    )
    parser.add_argument(
        "--omni-call",
        action="store_true",
        help="pass the video arguments of the library's Qwen2_5OmniProcessor, less the keys it takes for itself",
    )
    args = parser.parse_args()
    cap = {} if args.cap_pixels_per_frame == "unset" else {"cap_pixels_per_frame": args.cap_pixels_per_frame == "true"}
    omni = {}
    if args.omni_call:
        defaults = Qwen2_5OmniProcessorKwargs._defaults["videos_kwargs"]
        omni = {key: value for key, value in defaults.items() if key not in TAKEN_BY_THE_OMNI_PROCESSOR}
    call = {**cap, **omni}

    raw = (args.config_dir / "preprocessor_config.json").read_bytes()
    processor = Qwen2VLVideoProcessor.from_pretrained(args.config_dir, local_files_only=True)
    reference = "the Qwen2VLVideoProcessor the library builds from the checkpoint's preprocessor_config.json"
    if args.omni_call:
        reference += ", called with the video arguments of the library's Qwen2_5OmniProcessor"
    pins = {
        "kind": "pins",
        "reference": reference,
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
        "video_call": {"do_sample_frames": False, **call},
    }
    if args.omni_call:
        pins["left_out_of_the_call"] = list(TAKEN_BY_THE_OMNI_PROCESSOR)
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
                    **call,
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
