"""Record what the video processor the library builds for a Qwen-VL checkpoint computes for the clips of a class list.

The checkpoints hold no video_preprocessor_config.json, so the library builds Qwen2VLVideoProcessor from their
preprocessor_config.json; this recorder asks it the same way (from_pretrained on a folder that holds that one file, no
network). No code of the checkpoint is run. A clip is handed as its frames, a uint8 tensor of frames x height x width
x 3, checked first against the sha256 its class list names, with do_sample_frames=False so no frame is picked or
dropped. The rows hold the grid, the shape and the digests of pixel_values_videos.

Qwen2_5OmniProcessor hands that class the video arguments of its own defaults (a per-frame size of its own), less the
keys it takes for itself before the call; --omni-call reads those defaults from the library's
Qwen2_5OmniProcessorKwargs and passes them the same way.

--frame-picks RATE asks the class's own sample_frames which frames it picks at RATE frames a second from a clip of a
given length and source rate, told by the metadata alone: no clip is read or decoded, so --inputs and --lists are not
asked. The grid is every length up to 64 frames and one hour, at the common source rates; a row holds the picks or the
class's own refusal.

A checkpoint that holds a video_preprocessor_config.json of its own is asked with --video-config: the class is the one
that file names (its video_processor_type), built from that file alone, and the first row names its sha256.

    python -I -B record_qwen_vl_videos.py --inputs <dir> --lists <dir> --config-dir <dir> \
        --checkpoint <id> --revision <commit> --out <file> [--omni-call] [--video-config]
    python -I -B record_qwen_vl_videos.py --config-dir <dir> --checkpoint <id> --revision <commit> \
        --out <file> --frame-picks <rate>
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
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
from transformers.video_utils import VideoMetadata

# The classes --video-config builds, by the video_processor_type its file names.
VIDEO_CLASSES = {cls.__name__: cls for cls in (Qwen2VLVideoProcessor, Qwen3VLVideoProcessor)}

# The video arguments Qwen2_5OmniProcessor takes for itself before it calls the video processor.
TAKEN_BY_THE_OMNI_PROCESSOR = ("seconds_per_chunk", "position_id_per_seconds", "use_audio_in_video")

# The keys of the class that decide its picks, beside the built keys, in the pins of the picks rows.
SAMPLING_KEYS = ("min_frames", "max_frames", "fps", "num_frames")

# The grid of the picks rows: every clip length up to 64 frames and one hour, at each common source rate (the NTSC
# rates as 24000/1001, 30000/1001 and 60000/1001).
PICK_RATES = (
    1.0,
    5.0,
    8.0,
    10.0,
    12.0,
    15.0,
    24000 / 1001,
    24.0,
    25.0,
    30000 / 1001,
    30.0,
    50.0,
    60000 / 1001,
    60.0,
    120.0,
)
PICK_LENGTHS = tuple(range(65))
PICK_SECONDS = 3600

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


def frame_picks(processor, total: int, fps: float, rate: float) -> dict:
    row = {"total_frames": total, "source_fps": fps}
    try:
        indices = processor.sample_frames(metadata=VideoMetadata(total_num_frames=total, fps=fps), fps=rate)
    except Exception as err:  # the class's own refusal is a row of its own
        return {**row, "refused": f"{type(err).__name__}: {err}"}
    return {**row, "picks": [int(v) for v in indices.tolist()]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, help="the directory of the raw clips")
    parser.add_argument("--lists", type=Path, help="the directory that holds videos.jsonl")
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
    parser.add_argument(
        "--frame-picks",
        type=float,
        metavar="RATE",
        help="record the frames sample_frames picks at RATE frames a second over the grid, not the clips",
    )
    parser.add_argument(
        "--video-config",
        action="store_true",
        help="build the class the folder's video_preprocessor_config.json names from that file",
    )
    args = parser.parse_args()
    if args.frame_picks is None:
        missing = [flag for flag, value in (("--inputs", args.inputs), ("--lists", args.lists)) if value is None]
        if missing:
            parser.error("the following arguments are required: " + ", ".join(missing))
    elif args.omni_call or args.cap_pixels_per_frame != "unset":
        parser.error("--frame-picks reads no clip: it takes neither --omni-call nor --cap-pixels-per-frame")
    cap = {} if args.cap_pixels_per_frame == "unset" else {"cap_pixels_per_frame": args.cap_pixels_per_frame == "true"}
    omni = {}
    if args.omni_call:
        defaults = Qwen2_5OmniProcessorKwargs._defaults["videos_kwargs"]
        omni = {key: value for key, value in defaults.items() if key not in TAKEN_BY_THE_OMNI_PROCESSOR}
    call = {**cap, **omni}

    config_name = "video_preprocessor_config.json" if args.video_config else "preprocessor_config.json"
    raw = (args.config_dir / config_name).read_bytes()
    video_class = Qwen2VLVideoProcessor
    if args.video_config:
        named = json.loads(raw).get("video_processor_type")
        if named not in VIDEO_CLASSES:
            parser.error(f"{config_name} names {named!r}, not one of {sorted(VIDEO_CLASSES)}")
        video_class = VIDEO_CLASSES[named]
    processor = video_class.from_pretrained(args.config_dir, local_files_only=True)
    reference = f"the {video_class.__name__} the library builds from the checkpoint's {config_name}"
    if args.omni_call:
        reference += ", called with the video arguments of the library's Qwen2_5OmniProcessor"
    built = BUILT_KEYS
    if args.frame_picks is not None:
        reference = "the frames sample_frames picks, from a clip's length and rate alone, in " + reference
        built += SAMPLING_KEYS
    pins = {
        "kind": "pins",
        "reference": reference,
        "checkpoint": args.checkpoint,
        "revision": args.revision,
        config_name.removesuffix(".json") + "_sha256": hashlib.sha256(raw).hexdigest(),
        "libraries": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "pillow": PIL.__version__,
            "numpy": np.__version__,
        },
        "processor": {
            "video_class": type(processor).__name__,
            "built": {key: plain(getattr(processor, key, None)) for key in built},
        },
    }
    if args.frame_picks is None:
        pins["video_call"] = {"do_sample_frames": False, **call}
    else:
        pins["sampling_call"] = {"fps": args.frame_picks}
    if args.omni_call:
        pins["left_out_of_the_call"] = list(TAKEN_BY_THE_OMNI_PROCESSOR)
    rows = [pins]
    if args.frame_picks is not None:
        for fps in PICK_RATES:
            for total in (*PICK_LENGTHS, round(PICK_SECONDS * fps)):
                rows.append(frame_picks(processor, total, fps, args.frame_picks))
    for entry in () if args.frame_picks is not None else entries(args.lists / "videos.jsonl"):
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
