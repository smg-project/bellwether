#!/usr/bin/env python3
"""Record the batch case of ``audio_mel_reference.json`` as each clip reads alone.

``audio_mel_reference.json`` makes its ``batch_16k`` case over a batch padded to the
longest clip ahead of the transform, so a shorter clip's last frame and the frames past
its length read that padding. An engine feeds the model each clip alone. This recorder
takes the case's stored clips, reads each one alone with the reference extractor, and
lays it in a batch as wide as the longest clip; the frames past a clip's length, which
the mask drops, hold the clip's floor (silence after the log normalisation).

The clips are 16 kHz, so no resampler runs.

Usage::

    python3 record_audio_mel_per_clip.py > audio_mel_per_clip.json
"""

import json
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import WhisperFeatureExtractor

SOURCE = Path(__file__).resolve().parent / "audio_mel_reference.json"
CASE = "batch_16k"


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    case = next(case for case in source["cases"] if case["name"] == CASE)
    n_mels = source["n_mels"]
    hop = source["hop_length"]
    extractor = WhisperFeatureExtractor(
        feature_size=n_mels,
        sampling_rate=source["sample_rate"],
        hop_length=hop,
        n_fft=source["n_fft"],
        chunk_length=30,
        padding_value=0.0,
        dither=0.0,
    )

    clips = [np.asarray(pcm, dtype=np.float32) for pcm in case["pcm_clips"]]
    max_frames = max(clip.shape[0] for clip in clips) // hop
    mels = []
    lengths = []
    for clip in clips:
        # The centred transform less its trailing frame, over the clip's own samples.
        own = np.asarray(extractor._torch_extract_fbank_features(clip), dtype=np.float32)
        frames = clip.shape[0] // hop
        assert own.shape == (n_mels, frames), (own.shape, frames)
        # Silence after the normalisation: the log of the power floor, held at most
        # eight below the clip's peak, then shifted and scaled.
        floor = max(-1.5, float(own.max()) - 2.0)
        mel = np.full((n_mels, max_frames), floor, dtype=np.float32)
        mel[:, :frames] = own
        mels.append(mel)
        lengths.append(frames)

    stacked = np.stack(mels, axis=0)
    document = {
        "recorder": "record_audio_mel_per_clip.py",
        "source": SOURCE.name + ", the pcm_clips of its " + CASE + " case",
        "reference": "transformers.WhisperFeatureExtractor, each clip alone",
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sample_rate": source["sample_rate"],
        "n_mels": n_mels,
        "n_fft": source["n_fft"],
        "hop_length": hop,
        "cases": [
            {
                "name": CASE + "_per_clip",
                "kind": "batch",
                "sample_rate": source["sample_rate"],
                "pcm_clips": case["pcm_clips"],
                "encoder_shape": [len(clips), n_mels, max_frames],
                "mel": [float(value) for value in stacked.reshape(-1).tolist()],
                "mel_sum": float(np.sum(stacked, dtype=np.float64)),
                "feature_attention_mask": [
                    [1 if frame < length else 0 for frame in range(max_frames)] for length in lengths
                ],
                "audio_feature_lengths": lengths,
            }
        ],
    }
    print(json.dumps(document))


if __name__ == "__main__":
    main()
