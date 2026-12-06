"""Record what the GLM-5-Next processor classes of the library compute for seeded pictures and clips.

The reference is the library's own Glm5NextImageProcessor and Glm5NextVideoProcessor, each built
with every key of its section of the checkpoint's processor_config.json but those that name a class. No code of the
checkpoint is run. A picture is handed as a Pillow RGB image; a clip as its frames with do_sample_frames=False at
the section's fps, so no frame is picked or dropped. The inputs are the raw RGB files of a seeded generator; each is
checked against the sha256 its class list names before it is used.

--frame-picks RATE asks the video class's own sample_frames which frames it picks at RATE frames a second from a
clip of a given length and source rate, told by the metadata alone, its duration the length over the rate as the
library's own video loaders state it: no clip is read or decoded, so --inputs and --lists are not asked, and the
frame picks file alone is written. The grid is that of ../qwen-vl: every length up to 64 frames and one hour, at the
common source rates; a row holds the picks or the class's own refusal.

    python -I -B record_glm53_flash.py --inputs <dir> --lists <dir> --processor-config <file> \
        --checkpoint <id> --model-type <type> --revision <commit> --out <dir>
    python -I -B record_glm53_flash.py --processor-config <file> --checkpoint <id> --model-type <type> \
        --revision <commit> --out <dir> --frame-picks <rate>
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
from transformers.models.glm5_next.image_processing_glm5_next import Glm5NextImageProcessor
from transformers.models.glm5_next.video_processing_glm5_next import Glm5NextVideoProcessor
from transformers.video_utils import VideoMetadata

CLASS_KEYS = ("image_processor_type", "video_processor_type", "auto_map", "processor_class")

# The keys of the video class that decide its picks, in the pins of the picks rows.
SAMPLING_KEYS = ("fps", "max_frames", "max_duration")

# The grid of the picks rows, that of ../qwen-vl: every clip length up to 64 frames and one hour, at each common
# source rate (the NTSC rates as 24000/1001, 30000/1001 and 60000/1001).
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


def section(config: dict, key: str) -> dict:
    return {k: v for k, v in config[key].items() if k not in CLASS_KEYS}


def digests(values: torch.Tensor) -> dict:
    values = values.to(torch.float32).contiguous()
    return {
        "f32_sha256": hashlib.sha256(values.numpy().tobytes()).hexdigest(),
        "f16_sha256": hashlib.sha256(values.to(torch.float16).numpy().tobytes()).hexdigest(),
        "bf16_sha256": hashlib.sha256(values.to(torch.bfloat16).view(torch.int16).numpy().tobytes()).hexdigest(),
    }


def answer(call, values_key: str, grid_key: str) -> dict:
    try:
        out = call()
    except Exception as err:  # the class's own refusal is a row of its own
        return {"refused": f"{type(err).__name__}: {err}"}
    values = out[values_key]
    return {
        "grid_thw": [int(v) for v in out[grid_key].reshape(-1).tolist()],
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


def frame_picks(processor: Glm5NextVideoProcessor, total: int, fps: float, rate: float) -> dict:
    row = {"total_frames": total, "source_fps": fps}
    metadata = VideoMetadata(total_num_frames=total, fps=fps, duration=total / fps)
    try:
        indices = processor.sample_frames(metadata=metadata, fps=rate)
    except Exception as err:  # the class's own refusal is a row of its own
        return {**row, "refused": f"{type(err).__name__}: {err}"}
    return {**row, "picks": [int(v) for v in indices.tolist()]}


def record_frame_picks(out: Path, pins: dict, video_section: dict, rate: float) -> int:
    processor = Glm5NextVideoProcessor(**video_section)
    pins = {key: value for key, value in pins.items() if key != "video_call"}
    pins["reference"] = (
        "the frames the library's Glm5NextVideoProcessor.sample_frames picks from a clip's length and rate alone,"
        " the class built with the checkpoint's video section"
    )
    pins["processor"]["built"] = {key: getattr(processor, key, None) for key in SAMPLING_KEYS}
    pins["sampling_call"] = {"fps": rate, "duration": "total_frames / source_fps"}
    rows = [pins]
    for fps in PICK_RATES:
        for total in (*PICK_LENGTHS, round(PICK_SECONDS * fps)):
            rows.append(frame_picks(processor, total, fps, rate))
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"transformers-{transformers.__version__}-frame-picks.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"{path.name}: {len(rows) - 1} rows, {sum('refused' in row for row in rows)} refused")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--lists", type=Path)
    parser.add_argument("--processor-config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-type", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--frame-picks",
        type=float,
        metavar="RATE",
        help="record the frames sample_frames picks at RATE frames a second over the grid, not the inputs",
    )
    args = parser.parse_args()
    if args.frame_picks is None:
        missing = [flag for flag, value in (("--inputs", args.inputs), ("--lists", args.lists)) if value is None]
        if missing:
            parser.error("the following arguments are required: " + ", ".join(missing))
    raw = args.processor_config.read_bytes()
    config = json.loads(raw)
    image_section, video_section = section(config, "image_processor"), section(config, "video_processor")
    pins = {
        "kind": "pins",
        "reference": "the library's GLM-5-Next processor classes, built with the checkpoint's sections",
        "checkpoint": args.checkpoint,
        "revision": args.revision,
        "model_type": args.model_type,
        "processor_config_sha256": hashlib.sha256(raw).hexdigest(),
        "libraries": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "pillow": PIL.__version__,
            "numpy": np.__version__,
        },
        "processor": {
            "image_class": Glm5NextImageProcessor.__name__,
            "image_section": image_section,
            "video_class": Glm5NextVideoProcessor.__name__,
            "video_section": video_section,
            "keys_left_out": list(CLASS_KEYS),
        },
        "video_call": {"do_sample_frames": False, "fps": video_section["fps"]},
    }
    if args.frame_picks is not None:
        return record_frame_picks(args.out, pins, video_section, args.frame_picks)
    images = [pins]
    for entry in entries(args.lists / "images.jsonl"):
        data = checked_bytes(args.inputs, entry)
        width, height = entry["tags"]["w"], entry["tags"]["h"]
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        row = {"name": entry["name"], "decoded_wh": [width, height], "rgb_sha256": entry["sha256"]}
        row.update(
            answer(
                lambda p=pixels: Glm5NextImageProcessor(**image_section)(
                    images=[Image.fromarray(p)], return_tensors="pt"
                ),
                "pixel_values",
                "image_grid_thw",
            )
        )
        images.append(row)
    videos = [pins]
    for entry in entries(args.lists / "videos.jsonl"):
        data = checked_bytes(args.inputs, entry)
        width, height, count = entry["tags"]["w"], entry["tags"]["h"], entry["tags"]["frames"]
        frames = np.frombuffer(data, dtype=np.uint8).reshape(count, height, width, 3).copy()
        row = {"name": entry["name"], "frame_wh": [width, height], "total_frames": count}
        row.update(
            answer(
                lambda f=frames, n=count: Glm5NextVideoProcessor(**video_section)(
                    videos=[torch.from_numpy(f)],
                    video_metadata=[VideoMetadata(total_num_frames=n, fps=video_section["fps"])],
                    do_sample_frames=False,
                    return_tensors="pt",
                ),
                "pixel_values_videos",
                "video_grid_thw",
            )
        )
        videos.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    for kind, rows in (("images", images), ("videos", videos)):
        path = args.out / f"transformers-{transformers.__version__}-{kind}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        refused = sum("refused" in row for row in rows)
        print(f"{path.name}: {len(rows) - 1} rows, {refused} refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
