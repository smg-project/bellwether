"""Record what the Kimi-K2.5 processor classes of the library compute for seeded pictures and clips.

The checkpoint's preprocessor_config.json names classes that only its remote code defines, and holds its values in
one media_proc_cfg section. That code is not run. The reference is the library's own Kimi_K25ImageProcessor and
Kimi_K25VideoProcessor, each given the checkpoint's values under the names the class reads (the pins row lists every
pair, and every key of the section it does not pass). A picture is handed as a Pillow RGB image; a clip as its frames
with do_sample_frames=False at the section's sample_fps, so no frame is picked or dropped. Each input is checked
against the sha256 its class list names before it is used.

    python -I -B record_kimi_k25.py --inputs <dir> --lists <dir> --preprocessor-config <file> \
        --checkpoint <id> --revision <commit> --out <dir>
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
from transformers.models.kimi_k25.image_processing_kimi_k25 import Kimi_K25ImageProcessor
from transformers.models.kimi_k25.video_processing_kimi_k25 import Kimi_K25VideoProcessor
from transformers.video_utils import VideoMetadata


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
    row = {
        "grid_thw": [int(v) for v in out[grid_key].reshape(-1).tolist()],
        "shape": list(values.shape),
        **digests(values),
    }
    if "num_chunks_per_video" in out:
        row["num_chunks"] = [int(v) for v in torch.as_tensor(out["num_chunks_per_video"]).reshape(-1).tolist()]
    return row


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
    parser.add_argument("--preprocessor-config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.preprocessor_config.read_bytes()
    cfg = json.loads(raw)["media_proc_cfg"]
    side = cfg["patch_limit_on_one_side"]
    image_kwargs = {
        "size": {"max_height": side, "max_width": side},
        "max_patches": cfg["in_patch_limit"],
        "patch_size": cfg["patch_size"],
        "merge_size": cfg["merge_kernel_size"],
        "image_mean": cfg["image_mean"],
        "image_std": cfg["image_std"],
    }
    video_kwargs = {
        **image_kwargs,
        "max_patches": cfg["in_patch_limit_each_frame"],
        "temporal_patch_size": cfg["temporal_merge_kernel_size"],
        "fps": cfg["sample_fps"],
    }
    pairs = {
        "size.max_height, size.max_width": "patch_limit_on_one_side",
        "image max_patches": "in_patch_limit",
        "video max_patches": "in_patch_limit_each_frame",
        "patch_size": "patch_size",
        "merge_size": "merge_kernel_size",
        "temporal_patch_size": "temporal_merge_kernel_size",
        "fps": "sample_fps",
        "image_mean, image_std": "image_mean, image_std",
    }
    passed = {
        "patch_limit_on_one_side",
        "in_patch_limit",
        "in_patch_limit_each_frame",
        "patch_size",
        "merge_kernel_size",
        "temporal_merge_kernel_size",
        "sample_fps",
        "image_mean",
        "image_std",
    }
    pins = {
        "kind": "pins",
        "reference": "the library's Kimi-K2.5 processor classes, given the checkpoint's media_proc_cfg values",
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
            "image_class": Kimi_K25ImageProcessor.__name__,
            "image_kwargs": image_kwargs,
            "video_class": Kimi_K25VideoProcessor.__name__,
            "video_kwargs": video_kwargs,
            "class_kwarg_from_section_key": pairs,
            "section_keys_not_passed": {k: v for k, v in cfg.items() if k not in passed},
        },
        "video_call": {"do_sample_frames": False, "fps": cfg["sample_fps"]},
    }
    images = [pins]
    for entry in entries(args.lists / "images.jsonl"):
        data = checked_bytes(args.inputs, entry)
        width, height = entry["tags"]["w"], entry["tags"]["h"]
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        row = {"name": entry["name"], "decoded_wh": [width, height], "rgb_sha256": entry["sha256"]}
        row.update(
            answer(
                lambda p=pixels: Kimi_K25ImageProcessor(**image_kwargs)(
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
                lambda f=frames, n=count: Kimi_K25VideoProcessor(**video_kwargs)(
                    videos=[torch.from_numpy(f)],
                    video_metadata=[VideoMetadata(total_num_frames=n, fps=cfg["sample_fps"])],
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
