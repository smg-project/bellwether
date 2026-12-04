"""Record what the audio section of a Gemma 4 processor_config.json computes for seeded clips.

The section names Gemma4AudioFeatureExtractor, which the library itself defines. The class is built with the section's
values under the names it reads (frame_length and hop_length in samples become frame_length_ms and hop_length_ms);
every pair and every key not passed stand in the first row. No code of the checkpoint is run.

The clips are made here from integers alone, so that any consumer can make the same samples: a 32-bit linear
congruential sequence (s = 1664525 * s + 1013904223 mod 2**32, seeded per clip) gives a noise term of 12 bits, a
triangle wave of the clip's period and amplitude is added, the sum is clamped to int16, and a sample is that int16
divided by 32768 as float32. Each row names the sha256 of the clip's float32 bytes.

    python -I -B record_gemma4_audio.py --processor-config <file> --checkpoint <id> --revision <commit> --out <file>
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import Gemma4AudioFeatureExtractor

# name, samples (16 kHz), seed, triangle period in samples, triangle amplitude
CLIPS = (
    ("clip_0.1s", 1600, 1, 40, 8000),
    ("clip_1s", 16000, 2, 73, 12000),
    ("clip_2.5s", 40000, 3, 160, 4000),
    ("clip_7s", 112000, 4, 29, 16000),
    ("clip_30s", 480000, 5, 250, 10000),
    ("clip_31s", 496000, 6, 97, 6000),
)
PASSED_AS_IS = (
    "dither",
    "feature_size",
    "fft_overdrive",
    "input_scale_factor",
    "max_frequency",
    "mel_floor",
    "min_frequency",
    "padding_value",
    "per_bin_mean",
    "per_bin_stddev",
    "preemphasis",
    "preemphasis_htk_flavor",
    "return_attention_mask",
    "sampling_rate",
)


def clip(samples: int, seed: int, period: int, amplitude: int) -> np.ndarray:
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


def answer(extractor, wave: np.ndarray, rate: int) -> dict:
    try:
        out = extractor([wave], sampling_rate=rate, return_tensors="pt")
    except Exception as err:  # the class's own refusal is a row of its own
        return {"refused": f"{type(err).__name__}: {err}"}
    row = {}
    for key in sorted(out.keys()):
        value = out[key]
        if value.is_floating_point():
            row[key] = {"shape": list(value.shape), **digests(value)}
        else:
            row[key] = {"shape": list(value.shape), "true_count": int(value.to(torch.int64).sum())}
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processor-config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.processor_config.read_bytes()
    section = json.loads(raw)["feature_extractor"]
    rate = section["sampling_rate"]
    kwargs = {k: section[k] for k in PASSED_AS_IS if k in section}
    kwargs["frame_length_ms"] = section["frame_length"] * 1000 / rate
    kwargs["hop_length_ms"] = section["hop_length"] * 1000 / rate
    extractor = Gemma4AudioFeatureExtractor(**kwargs)
    rows = [
        {
            "kind": "pins",
            "reference": "the library's Gemma4AudioFeatureExtractor, which the section names, given its values",
            "checkpoint": args.checkpoint,
            "revision": args.revision,
            "processor_config_sha256": hashlib.sha256(raw).hexdigest(),
            "libraries": {
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "processor": {
                "audio_class": Gemma4AudioFeatureExtractor.__name__,
                "kwargs": kwargs,
                "pairs": {"frame_length": "frame_length_ms", "hop_length": "hop_length_ms"},
                "keys_left_out": sorted(
                    k for k in section if k not in kwargs and k not in ("frame_length", "hop_length")
                ),
                "fft_length_built": getattr(extractor, "fft_length", None),
                "call": "extractor([clip], sampling_rate, return_tensors='pt'), every other argument at its default",
            },
        }
    ]
    for name, samples, seed, period, amplitude in CLIPS:
        wave = clip(samples, seed, period, amplitude)
        row = {
            "name": name,
            "samples": samples,
            "seed": seed,
            "period": period,
            "amplitude": amplitude,
            "clip_f32_sha256": hashlib.sha256(wave.tobytes()).hexdigest(),
        }
        row.update(answer(extractor, wave, rate))
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    refused = sum("refused" in row for row in rows)
    print(f"{args.out.name}: {len(rows) - 1} rows, {refused} refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
