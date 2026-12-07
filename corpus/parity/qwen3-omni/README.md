# Qwen3-Omni image and audio keys: the library classes' outputs over seeded inputs

What the image keys of `Qwen/Qwen3-Omni-30B-A3B-Thinking`'s `preprocessor_config.json` compute for six seeded
pictures, so that a consumer can check its image preprocessing for the checkpoint's own configuration against a
reference.

The file names `Qwen2VLImageProcessor`, which the library itself defines, beside the keys of an audio feature
extractor. The reference is that class, built with the file's image keys alone (`image_mean`, `image_std`,
`min_pixels`, `max_pixels`, `patch_size`, `merge_size`, `temporal_patch_size`); every other key of the file is listed
as left out. No code of the checkpoint is run. The first line of the rows file names the checkpoint, the revision the
configuration file was read at (`2f443cfc4c54b14a815c0e2bb9a9d6cbcd9a748b`), its sha256, the keys as they were passed,
the keys left out and the library pins.

The file pairs a pixel budget of `min_pixels` 3136 and `max_pixels` 12845056 with a 16 px patch and a mean and
standard deviation of 0.5 on every channel.

## Files

| file | content |
|---|---|
| `images.jsonl` | the class list of the inputs: byte-equal to that of `../lfm3-vl-2b`, whose `gen_inputs.py` makes the files |
| `record_qwen3_omni_images.py` | the recorder (`python -I record_qwen3_omni_images.py --inputs <dir> --lists <dir> --preprocessor-config <file> ...`) |
| `transformers-<release>-images.jsonl` | per picture: its size, the sha256 of its RGB bytes, the grid (`t, h, w`), the output shape, and the sha256 of the float32 output and of its float16 and bfloat16 roundings |
| `edge/images.jsonl` | the class list of five edge pictures: byte-equal to that of `../lfm3-vl-2b/edge`, whose `gen_edge_inputs.py` makes the files |
| `edge/transformers-<release>-images.jsonl` | the rows of those pictures (the recorder run with `--lists edge`), as above; `refused` with the class's own message where it takes no such picture |
| `record_qwen3_omni_audio.py` | the audio recorder (`python -I -B record_qwen3_omni_audio.py --processor-config <file> --checkpoint <id> --revision <commit> --out <file>`); it makes its clips itself |
| `transformers-<release>-audio.jsonl` | per clip: its sample count, the recipe of its samples and the sha256 of their float32 bytes, the feature shape, the sha256 of the float32 features and of their float16 and bfloat16 roundings, the true count of the mask and the audio token count |
| `edge/transformers-<release>-audio.jsonl` | the rows of eight edge clips (the audio recorder run with `--edge`): one sample, 159, 160, 400, 7,999 and 15,840 samples, a second of silence (a row with no seed) and a second clipped at the int16 extremes, as above; `refused` with the class's own message where it takes no such clip (the three shortest: its reflection padding of 200 samples) |
| `videos.jsonl` | the class list of eight clips: byte-equal to that of `../lfm3-vl-2b`, whose `gen_inputs.py` makes the files |
| `record_qwen3_omni_videos.py` | the video recorder (`python -I -B record_qwen3_omni_videos.py --inputs <dir> --lists . --config-dir <dir> --checkpoint <id> --revision <commit> --out <file>`) |
| `transformers-<release>-videos.jsonl` | per clip of `videos.jsonl`: the grid (`t, h, w`), the output shape, and the sha256 of the float32 `pixel_values_videos` and of their float16 and bfloat16 roundings, or the class's refusal |

## The audio rows

The same file names `WhisperFeatureExtractor`, which the library itself defines, for its audio keys. The reference
is that class loaded by its own `from_dict` over the file's values, the way the processor loads it, called on one
clip at a time in `Qwen3OmniMoeProcessor`'s audio call form (padding to the longest, no truncation, the mask
returned), each clip first padded with zeros at its end to a whole hop (160 samples), as the serving processor of
the family pads it; the token count is the processor module's `_get_feat_extract_output_lengths` over the mask,
with the `n_window` of 50 the processor uses when none is given. The first line of the rows file names the call,
the pad, the values the class derives and the values the file states.

The clips sit at the edges those keys name: one chunk of `2 x n_window` (100) frames (1 s), one sample and one hop
past it, 30 s and one sample past it (the `n_samples` the class derives from its default `chunk_length` of 30, as
the file states none), and 300 s and one sample past it (the `n_samples` of 4800000 the file states). Neither bound
cuts a clip in this call form: a clip of `n` samples reads `ceil(n / 160)` frames, all of them true in the mask (1 s:
100 frames, 13 tokens; 1 s and one sample or one hop: 101 frames, 14 tokens; 300 s: 30000 frames, 3900 tokens).

## The video rows

The checkpoint holds no `video_preprocessor_config.json`, so the library builds `Qwen2VLVideoProcessor` from
the `preprocessor_config.json` the image rows read (the same revision and sha256). The checkpoint's processor
hands that class the video arguments of its own defaults, a budget of 128 x 32 x 32 to 768 x 32 x 32 pixels a
frame (`size`) in place of the file's image budget, less the keys it takes for itself before the call
(`seconds_per_chunk`, `position_id_per_seconds`, `use_audio_in_video`). The recorder reads those defaults
from the library's `Qwen3OmniMoeProcessorKwargs`, passes them the same way and hands each clip as its frames
with `do_sample_frames=False`, so no frame is picked or dropped. transformers 5.17.0 warns that a later
release applies a per-frame pixel cap in this path (`cap_pixels_per_frame`); the processor passes none, and
the rows are of that call. The first line of the rows file names the call and the values the class was built
with.

## Reading the numbers

A grid of `[t, h, w]` means `t x h x w` patches of 16 px, written as `t x h x w` rows of `3 x 2 x 16 x 16` (1536)
values in the output, and `t x h x w / 4` tokens after the 2x2 merge. A picture is one temporal patch (`t = 1`), its
frame repeated to fill the temporal patch of two. Each side is rounded to a multiple of 32 px with the area kept
inside the pixel budget: a 37x29 picture is lifted to 64x64 (`[1, 4, 4]`), and a 2048x1536 picture keeps its size
(`[1, 96, 128]`). The digests are of the output's bytes in little-endian order, row after row.

## What these rows leave out

* Clips: frame sampling (each clip is handed as its frames) and batches of more than one clip.
* Audio: clips at other sample rates (every clip is made at 16 kHz) and batches of more than one clip.
