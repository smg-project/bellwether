"""Record what the GLM-5-Next processor classes of the library compute for seeded pictures and clips.

The reference is the library's own Glm5NextImageProcessor and Glm5NextVideoProcessor, each built
with every key of its section of the checkpoint's processor_config.json but those that name a class. No code of the
checkpoint is run. A picture is handed as a Pillow RGB image; a clip as its frames with do_sample_frames=False at
the section's fps, so no frame is picked or dropped. The inputs are the raw RGB files of a seeded generator; each is
checked against the sha256 its class list names before it is used.

    python -I -B record_glm53_flash.py --inputs <dir> --lists <dir> --processor-config <file> \
        --checkpoint <id> --model-type <type> --revision <commit> --out <dir>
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--lists", type=Path, required=True)
    parser.add_argument("--processor-config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-type", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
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
