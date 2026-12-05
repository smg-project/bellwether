"""Record what the audio section of an Inkling processor_config.json computes for seeded clips.

The section names InklingFeatureExtractor, which the library itself defines. The class is built with the section's
values under the names it reads; every key not passed stands in the first row. The dMel ids the model reads come
from the library's own InklingProcessor._extract_dmel_bins, called on the features with the file's three top-level
dMel values (the bin centres built as the processor's constructor builds them: a float64 linspace cast to float32);
the processor itself is not built, as it needs a tokenizer. No code of the checkpoint is run.

The clips are the six of the Gemma 4 audio rows, made here from integers alone, so that any consumer can make the
same samples: a 32-bit linear congruential sequence (s = 1664525 * s + 1013904223 mod 2**32, seeded per clip) gives
a noise term of 12 bits, a triangle wave of the clip's period and amplitude is added, the sum is clamped to int16,
and a sample is that int16 divided by 32768 as float32. Two clips of one second follow toward both ends of the dMel
range: all zeros (every id in bin 2, the lowest any clip can reach) and a full-scale square wave (ids up to bin 14;
no clip here reaches bin 15). Each row names the sha256 of the clip's float32 bytes.

    python -I -B record_inkling_audio.py --processor-config <file> --checkpoint <id> --revision <commit> --out <file>
"""

import argparse
import hashlib
import json
import types
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import InklingFeatureExtractor, InklingProcessor

# name, samples (16 kHz), seed, triangle period in samples, triangle amplitude
CLIPS = (
    ("clip_0.1s", 1600, 1, 40, 8000),
    ("clip_1s", 16000, 2, 73, 12000),
    ("clip_2.5s", 40000, 3, 160, 4000),
    ("clip_7s", 112000, 4, 29, 16000),
    ("clip_30s", 480000, 5, 250, 10000),
    ("clip_31s", 496000, 6, 97, 6000),
)
# two more clips of one second, toward both ends of the dMel range: all zeros (every id in bin 2, the lowest any clip
# can reach), and a square wave of period 32 samples at full scale (+32767 for the first half of each period, -32768
# for the second; ids up to bin 14, no clip here reaches bin 15)
EDGES = ("zeros_1s", "square_full_1s")
PASSED_AS_IS = (
    "audio_token_duration_s",
    "feature_size",
    "n_fft",
    "padding_side",
    "padding_value",
    "return_attention_mask",
    "sampling_rate",
    "window_size_multiplier",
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


def answer(extractor, dmel, wave: np.ndarray, rate: int) -> dict:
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
    ids = InklingProcessor._extract_dmel_bins(dmel, out["input_features"]).contiguous()
    row["audio_input_ids"] = {
        "shape": list(ids.shape),
        "dtype": str(ids.dtype).removeprefix("torch."),
        "i32_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        "bin_counts": torch.bincount(ids.flatten().to(torch.int64), minlength=len(dmel.bin_centers)).tolist(),
    }
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processor-config", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.processor_config.read_bytes()
    config = json.loads(raw)
    section = config["feature_extractor"]
    rate = section["sampling_rate"]
    kwargs = {k: section[k] for k in PASSED_AS_IS if k in section}
    extractor = InklingFeatureExtractor(**kwargs)
    values = {k: config[k] for k in ("num_dmel_bins", "dmel_min_value", "dmel_max_value")}
    dmel = types.SimpleNamespace(
        dmel_min_value=values["dmel_min_value"],
        dmel_max_value=values["dmel_max_value"],
        bin_centers=torch.linspace(
            values["dmel_min_value"], values["dmel_max_value"], values["num_dmel_bins"], dtype=torch.float64
        ).to(torch.float32),
    )
    rows = [
        {
            "kind": "pins",
            "reference": "the library's InklingFeatureExtractor, which the section names, given its values",
            "checkpoint": args.checkpoint,
            "revision": args.revision,
            "processor_config_sha256": hashlib.sha256(raw).hexdigest(),
            "libraries": {
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "processor": {
                "audio_class": InklingFeatureExtractor.__name__,
                "kwargs": kwargs,
                "keys_left_out": {k: section[k] for k in sorted(section) if k not in kwargs},
                "built": {
                    "hop_length": extractor.hop_length,
                    "window_size": extractor.window_size,
                    "n_fft": extractor.n_fft,
                },
                "call": "extractor([clip], sampling_rate, return_tensors='pt'), every other argument at its default",
            },
            "dmel": {
                **values,
                "bin_centers_f32": dmel.bin_centers.tolist(),
                "call": "InklingProcessor._extract_dmel_bins on input_features with these values",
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
        row.update(answer(extractor, dmel, wave, rate))
        rows.append(row)
    for name in EDGES:
        if name == "zeros_1s":
            wave = np.zeros(16000, dtype=np.float32)
        else:
            wave = np.where(np.arange(16000) % 32 < 16, 32767, -32768).astype(np.float32) / np.float32(32768.0)
        row = {"name": name, "samples": 16000, "clip_f32_sha256": hashlib.sha256(wave.tobytes()).hexdigest()}
        row.update(answer(extractor, dmel, wave, rate))
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    refused = sum("refused" in row for row in rows)
    print(f"{args.out.name}: {len(rows) - 1} rows, {refused} refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
