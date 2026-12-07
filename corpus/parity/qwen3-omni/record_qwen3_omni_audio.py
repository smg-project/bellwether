"""Record what the audio keys of a Qwen3-Omni preprocessor_config.json compute for seeded clips at the edges.

The file names WhisperFeatureExtractor, which the library itself defines. The class is loaded by the library's own
from_dict over the file's values, the way the processor loads it; the values it derives itself (n_samples and
nb_max_frames) are named in the first row beside what the file states. Each clip is handed alone in the processor's
own call form (Qwen3OmniMoeProcessor's audio defaults: padding to the longest, no truncation, the mask returned), and
the audio token count is the processor module's own count over the mask (_get_feat_extract_output_lengths with the
n_window the processor uses when none is given). No code of the checkpoint is run.

The clips sit at the edges the keys name: one chunk of 2 * n_window frames, one sample and one hop past it, the
n_samples the class derives and one sample past it, the n_samples the file states and one sample past it. They are
made here from integers alone, so that any consumer can make the same samples: a 32-bit linear congruential sequence
(s = 1664525 * s + 1013904223 mod 2**32, seeded per clip) gives a noise term of 12 bits, a triangle wave of the
clip's period and amplitude is added, the sum is clamped to int16, and a sample is that int16 divided by 32768 as
float32. Each row names the sha256 of the clip's float32 bytes.

Each clip is padded with zeros at its end to a whole hop of the class (its hop_length) before the call, as the
serving processor of the family pads it, so a clip of n samples reads ceil(n / hop_length) frames; a row names the
clip's own sample count and the sha256 of its own samples.

With --edge the clips are the edge clips in place of the standing ones: one sample, a hop less one sample and one
hop, one window, half a second less one sample, a second less a hop, a second of silence (a row with no seed: every
sample is zero) and a second clipped at the int16 extremes.

    python -I -B record_qwen3_omni_audio.py --processor-config <file> --checkpoint <id> --revision <commit> --out <file>
        [--edge]
"""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import Qwen3OmniMoeProcessor, WhisperFeatureExtractor
from transformers.models.qwen3_omni_moe import processing_qwen3_omni_moe

# name, samples (16 kHz), seed, triangle period in samples, triangle amplitude
CLIPS = (
    ("clip_1s", 16000, 11, 29, 16000),
    ("clip_1s_and_1", 16001, 12, 73, 12000),
    ("clip_1s_and_hop", 16160, 13, 160, 4000),
    ("clip_30s", 480000, 14, 50, 9000),
    ("clip_30s_and_1", 480001, 15, 97, 6000),
    ("clip_300s", 4800000, 16, 333, 7000),
    ("clip_300s_and_1", 4800001, 17, 250, 10000),
)

# the edge clips (--edge), in the same form; a clip with no seed is silence
EDGE_CLIPS = (
    ("edge_1_sample", 1, 31, 40, 8000),
    ("edge_159", 159, 32, 73, 12000),
    ("edge_160", 160, 33, 160, 4000),
    ("edge_400", 400, 34, 29, 16000),
    ("edge_7999", 7999, 35, 250, 10000),
    ("edge_15840", 15840, 36, 97, 6000),
    ("edge_silence_1s", 16000, None, None, 0),
    ("edge_clipped_1s", 16000, 37, 64, 200000),
)

# what the class derives from other values; what the file states is named beside it
DERIVED = ("n_samples", "nb_max_frames", "chunk_length")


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


def pad_to_hop(wave: np.ndarray, hop: int) -> np.ndarray:
    """The clip padded with zeros at its end to a whole number of hops."""
    short = -len(wave) % hop
    return np.pad(wave, (0, short)) if short else wave


def digests(values: torch.Tensor) -> dict:
    values = values.to(torch.float32).contiguous()
    return {
        "f32_sha256": hashlib.sha256(values.numpy().tobytes()).hexdigest(),
        "f16_sha256": hashlib.sha256(values.to(torch.float16).numpy().tobytes()).hexdigest(),
        "bf16_sha256": hashlib.sha256(values.to(torch.bfloat16).view(torch.int16).numpy().tobytes()).hexdigest(),
    }


def answer(extractor, wave: np.ndarray, call: dict, n_window: int) -> dict:
    try:
        out = extractor([wave], **call)
    except Exception as err:  # the class's own refusal is a row of its own
        return {"refused": f"{type(err).__name__}: {err}"}
    mask = out["attention_mask"]
    tokens = processing_qwen3_omni_moe._get_feat_extract_output_lengths(mask.sum(-1), n_window)
    return {
        "input_features": {"shape": list(out["input_features"].shape), **digests(out["input_features"])},
        "feature_attention_mask": {"shape": list(mask.shape), "true_count": int(mask.to(torch.int64).sum())},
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
    values = json.loads(raw)
    if values.get("feature_extractor_type") != WhisperFeatureExtractor.__name__:
        raise SystemExit(f"the file names {values.get('feature_extractor_type')!r}, not WhisperFeatureExtractor")
    extractor = WhisperFeatureExtractor.from_dict(values)
    audio_defaults = dict(processing_qwen3_omni_moe.Qwen3OmniMoeProcessorKwargs._defaults["audio_kwargs"])
    # the processor pops n_window from its audio kwargs before it calls the feature extractor
    count_default = inspect.signature(processing_qwen3_omni_moe._get_feat_extract_output_lengths).parameters["n_window"]
    n_window = audio_defaults.pop("n_window", count_default.default)
    call = {**audio_defaults, "return_tensors": "pt"}
    rows = [
        {
            "kind": "pins",
            "reference": "the library's WhisperFeatureExtractor, which the file names, loaded by its from_dict over "
            "the file's values, in Qwen3OmniMoeProcessor's audio call form on each clip padded with zeros to a "
            "whole hop, as the serving processor of the family pads it; the token count by the processor "
            "module's _get_feat_extract_output_lengths",
            "checkpoint": args.checkpoint,
            "revision": args.revision,
            "processor_config_sha256": hashlib.sha256(raw).hexdigest(),
            "libraries": {
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "processor": {
                "audio_class": WhisperFeatureExtractor.__name__,
                "load": "WhisperFeatureExtractor.from_dict(file values)",
                "derived": {k: getattr(extractor, k, None) for k in DERIVED},
                "stated_by_file": {k: values.get(k) for k in DERIVED},
                "call": "extractor([clip padded with zeros to a whole hop], **call), one clip a call",
                "pad_to_multiple_of": extractor.hop_length,
                "call_kwargs": call,
                "n_window": n_window,
                "processor_class": Qwen3OmniMoeProcessor.__name__,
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
        row.update(answer(extractor, pad_to_hop(wave, extractor.hop_length), call, n_window))
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    refused = sum("refused" in row for row in rows)
    print(f"{args.out.name}: {len(rows) - 1} rows, {refused} refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
