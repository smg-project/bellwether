# Qwen3-ASR: the audio feature class's outputs over seeded clips

What the `feature_extractor` section of `Qwen/Qwen3-ASR-1.7B-hf`'s `processor_config.json`, read at revision
`bcd2b5b7f32b480ab5790554cfa8347f246a14f3`, computes for eight clips made from integers, so that a consumer can check
its audio preprocessing and its audio token count for the checkpoint's own configuration against a reference.

## Files

| file | content | source |
|---|---|---|
| `transformers-5.17.0-audio.jsonl` | per clip: its sample count and digest, the shape and the sha256 of the float32 features and of their float16 and bfloat16 roundings, the shape and true count of the feature mask, and the audio token count | `record_qwen3_asr_audio.py`; reference: the library's `Qwen3ASRFeatureExtractor` and `Qwen3ASRProcessor`; transformers 5.17.0, torch 2.13.0+cpu, numpy 2.2.6 |
| `edge/transformers-5.17.0-audio.jsonl` | the rows of nine edge clips (the recorder run with `--edge`): one sample, 159, 160, 400, 7,999 (the section's `min_length` less one) and 15,840 and 16,160 samples, a second of silence (a row with no seed) and a second clipped at the int16 extremes; as above | `record_qwen3_asr_audio.py --edge` |

## The rows

The section names `Qwen3ASRFeatureExtractor` and the file names `Qwen3ASRProcessor`, both defined by the library
itself. The class is built with the section's values; the two values it derives itself, `n_samples` and
`nb_max_frames`, are checked against the section. Each clip is handed alone in the processor's call form: padding to
the longest clip, no truncation, the mask returned, and `n_window` from the section. The audio token count is the
processor's own count over the mask (`Qwen3ASRProcessor._get_audio_token_length`). The first line of the rows file
names the checkpoint, the revision, the sha256 of the configuration file, the values passed, the call and the library
pins. No code of the checkpoint is run.

What the rows bind:

- a clip shorter than the section's `min_length` (8000 samples, 0.5 s) is zero-padded to that length before its
  features, and the mask counts the padding as real frames: the 0.1 s clip gives 50 true frames and 7 tokens, as the
  0.5 s clip does;
- the mel time axis is right-padded to a multiple of `2 * n_window` frames (100), the mask false there: the 2.5 s
  clip gives 300 frames, 250 of them true, and 33 tokens;
- a clip longer than `chunk_length` (30 s) is not cut: the 31 s clip gives 3100 frames and 403 tokens.

Each clip is made from integers alone, so that any consumer can make the same samples: a 32-bit linear congruential
sequence (`s = 1664525 * s + 1013904223 mod 2**32`, seeded per clip) gives a noise term of `(s >> 20) - 2048`; a
triangle wave of the clip's period and amplitude is added; the sum is clamped to int16, and a sample is that int16
divided by 32768 as float32. Each row names the seed, the period, the amplitude and the sha256 of the clip's float32
bytes. The eight clips run from 0.1 s to 31 s at 16 kHz.

The digests are of the output's bytes in little-endian order, in the order of its shape. The rows are recorded with
`python -I -B record_qwen3_asr_audio.py --processor-config <file> --checkpoint <id> --revision <commit> --out <file>`.

What the rows leave out: batches (each clip is handed alone, so the padding of a batch to its longest clip is not
recorded) and the prompt (the token count is recorded, not the transcription request around it).
