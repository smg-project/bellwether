"""Record what the feature_extractor section of a Qwen3-ASR processor_config.json computes for seeded clips.

The section names Qwen3ASRFeatureExtractor, which the library itself defines. The class is built with the section's
values; the two values the class derives itself (n_samples and nb_max_frames) are checked against the section and
named in the first row. Each clip is handed alone in the processor's own call form (Qwen3ASRProcessor's audio
defaults: padding to the longest, no truncation, the mask returned, n_window from the section), and the audio token
count is the processor's own count over the mask (Qwen3ASRProcessor._get_audio_token_length). No code of the
checkpoint is run.

The clips are made here from integers alone, so that any consumer can make the same samples: a 32-bit linear
congruential sequence (s = 1664525 * s + 1013904223 mod 2**32, seeded per clip) gives a noise term of 12 bits, a
triangle wave of the clip's period and amplitude is added, the sum is clamped to int16, and a sample is that int16
divided by 32768 as float32. Each row names the sha256 of the clip's float32 bytes.

With --edge the clips are the edge clips in place of the standing ones: one sample, a hop less one sample and one
hop, one window, the section's min_length less one sample, a second less a hop and a second and a hop, a second of
silence (a row with no seed: every sample is zero) and a second clipped at the int16 extremes.

    python -I -B record_qwen3_asr_audio.py --processor-config <file> --checkpoint <id> --revision <commit> --out <file>
        [--edge]
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import Qwen3ASRFeatureExtractor, Qwen3ASRProcessor

# name, samples (16 kHz), seed, triangle period in samples, triangle amplitude
CLIPS = (
    ("clip_0.1s", 1600, 1, 40, 8000),
    ("clip_0.5s", 8000, 2, 73, 12000),
    ("clip_0.5s_and_1", 8001, 3, 160, 4000),
    ("clip_1s", 16000, 4, 29, 16000),
    ("clip_2.5s", 40000, 5, 250, 10000),
    ("clip_7s", 112000, 6, 97, 6000),
    ("clip_30s", 480000, 7, 50, 9000),
    ("clip_31s", 496000, 8, 333, 7000),
)

# the edge clips (--edge), in the same form; a clip with no seed is silence
EDGE_CLIPS = (
    ("edge_1_sample", 1, 21, 40, 8000),
    ("edge_159", 159, 22, 73, 12000),
    ("edge_160", 160, 23, 160, 4000),
    ("edge_400", 400, 24, 29, 16000),
    ("edge_7999", 7999, 25, 250, 10000),
    ("edge_15840", 15840, 26, 97, 6000),
    ("edge_16160", 16160, 27, 50, 9000),
    ("edge_silence_1s", 16000, None, None, 0),
    ("edge_clipped_1s", 16000, 28, 64, 200000),
)

# what the class derives from other values of the section; each is checked, never passed
DERIVED = ("n_samples", "nb_max_frames")
NOT_A_VALUE = ("feature_extractor_type",)


def clip(samples: int, seed: int | None, period: int | None, amplitude: int) -> np.ndarray:
    if seed is None:
        return np.zeros(samples, dtype=np.float32)
    out = np.empty(samples, dtype=np.int16)
    s = seed
    half = period // 2
    for n in range(samples):
        s = (1664525 * s + 1013904223) % 2**32
        noise = (s >> 20) - 2048
        phase = n % period
        tri = (phase if phase < half else period - phase) * 2 * amplitude // period - amplitude // 2
        out[n] = max(-32768, min(32767, tri + noise))
    return out.astype(np.float32) / np.float32(32768.0)


def digests(values: torch.Tensor) -> dict:
    values = values.to(torch.float32).contiguous()
    return {
        "f32_sha256": hashlib.sha256(values.numpy().tobytes()).hexdigest(),
        "f16_sha256": hashlib.sha256(values.to(torch.float16).numpy().tobytes()).hexdigest(),
        "bf16_sha256": hashlib.sha256(values.to(torch.bfloat16).view(torch.int16).numpy().tobytes()).hexdigest(),
    }


def answer(extractor, wave: np.ndarray, call: dict) -> dict:
    try:
        out = extractor([wave], **call)
    except Exception as err:  # the class's own refusal is a row of its own
        return {"refused": f"{type(err).__name__}: {err}"}
    mask = out["attention_mask"]
    tokens = Qwen3ASRProcessor._get_audio_token_length(None, mask.sum(-1), call["n_window"])
    return {
        "input_features": {"shape": list(out["input_features"].shape), **digests(out["input_features"])},
        "input_features_mask": {"shape": list(mask.shape), "true_count": int(mask.to(torch.int64).sum())},
        "num_audio_tokens": [int(t) for t in tokens],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processor-config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--edge", action="store_true", help="the edge clips in place of the standing ones")
    args = parser.parse_args()
    raw = args.processor_config.read_bytes()
    section = json.loads(raw)["feature_extractor"]
    kwargs = {k: v for k, v in section.items() if k not in DERIVED + NOT_A_VALUE}
    extractor = Qwen3ASRFeatureExtractor(**kwargs)
    derived = {k: getattr(extractor, k) for k in DERIVED}
    mismatched = sorted(k for k in DERIVED if k in section and section[k] != derived[k])
    if mismatched:
        raise SystemExit(f"the class derives other values than the section states: {mismatched}")
    call = {
        "sampling_rate": section["sampling_rate"],
        "padding": True,
        "truncation": False,
        "return_attention_mask": True,
        "n_window": section["n_window"],
        "return_tensors": "pt",
    }
    rows = [
        {
            "kind": "pins",
            "reference": "the library's Qwen3ASRFeatureExtractor, which the section names, given its values, in "
            "Qwen3ASRProcessor's call form; the token count by Qwen3ASRProcessor._get_audio_token_length",
            "checkpoint": args.checkpoint,
            "revision": args.revision,
            "processor_config_sha256": hashlib.sha256(raw).hexdigest(),
            "libraries": {
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "processor": {
                "audio_class": Qwen3ASRFeatureExtractor.__name__,
                "kwargs": kwargs,
                "derived_and_checked": derived,
                "call": "extractor([clip], **call), one clip a call",
                "call_kwargs": call,
            },
        }
    ]
    for name, samples, seed, period, amplitude in EDGE_CLIPS if args.edge else CLIPS:
        wave = clip(samples, seed, period, amplitude)
        row = {
            "name": name,
            "samples": samples,
            "seed": seed,
            "period": period,
            "amplitude": amplitude,
            "clip_f32_sha256": hashlib.sha256(wave.tobytes()).hexdigest(),
        }
        row.update(answer(extractor, wave, call))
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    refused = sum("refused" in row for row in rows)
    print(f"{args.out.name}: {len(rows) - 1} rows, {refused} refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
