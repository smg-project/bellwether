"""The reference rows of the LFM3-VL processor sections: what the library's own classes compute for the inputs.

``python -I record.py --inputs <dir of gen_inputs.py> --processor-config <processor_config.json> --checkpoint <id>
--revision <commit> --model-type <type> --out <dir>`` writes ``transformers-<release>-images.jsonl`` and
``transformers-<release>-videos.jsonl`` under ``<dir>``: a pins line first, then one line per input of the class
lists beside this file.

The checkpoint's ``processor_config.json`` holds an image section and a video section in the shape of the Qwen
vision-language processors, and names processor classes of its own that only its remote code defines. That code is
not run here. The image section builds the library's ``Qwen2VLImageProcessor`` and the video section its
``Qwen3VLVideoProcessor``, each with every key of the section but those that name a class. A picture is handed as a
Pillow RGB image; a clip as its frames with ``do_sample_frames=False``, so no frame is picked or dropped, and with
the section's ``fps`` as the clip's rate.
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
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
from transformers.video_utils import VideoMetadata

HERE = Path(__file__).resolve().parent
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
    except Exception as err:
        return {"refused": f"{type(err).__name__}: {err}"}
    values = out[values_key]
    return {
        "grid_thw": [int(v) for v in out[grid_key].reshape(-1).tolist()],
        "shape": list(values.shape),
        **digests(values),
    }


def entries(file: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / file).read_text(encoding="utf-8").splitlines()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--processor-config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--model-type", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.processor_config.read_bytes()
    config = json.loads(raw)
    image_section, video_section = section(config, "image_processor"), section(config, "video_processor")
    pins = {
        "kind": "pins",
        "reference": "the library's Qwen vision-language processor classes, built with the checkpoint's sections",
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
            "image_class": Qwen2VLImageProcessor.__name__,
            "image_section": image_section,
            "video_class": Qwen3VLVideoProcessor.__name__,
            "video_section": video_section,
            "keys_left_out": list(CLASS_KEYS),
        },
        "video_call": {"do_sample_frames": False, "fps": video_section["fps"]},
    }
    images = [pins]
    for entry in entries("images.jsonl"):
        data = (args.inputs / entry["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise SystemExit(f"{entry['file']}: not the bytes the class list names")
        width, height = entry["tags"]["w"], entry["tags"]["h"]
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        row = {"name": entry["name"], "decoded_wh": [width, height], "rgb_sha256": entry["sha256"]}
        row.update(
            answer(
                lambda p=pixels: Qwen2VLImageProcessor(**image_section)(
                    images=[Image.fromarray(p)], return_tensors="pt"
                ),
                "pixel_values",
                "image_grid_thw",
            )
        )
        images.append(row)
    videos = [pins]
    for entry in entries("videos.jsonl"):
        data = (args.inputs / entry["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise SystemExit(f"{entry['file']}: not the bytes the class list names")
        width, height, count = entry["tags"]["w"], entry["tags"]["h"], entry["tags"]["frames"]
        frames = np.frombuffer(data, dtype=np.uint8).reshape(count, height, width, 3).copy()
        row = {"name": entry["name"], "frame_wh": [width, height], "total_frames": count}
        row.update(
            answer(
                lambda f=frames, n=count: Qwen3VLVideoProcessor(**video_section)(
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
