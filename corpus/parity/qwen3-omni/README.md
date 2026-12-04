# Qwen3-Omni image keys: the library class's outputs over seeded pixels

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

## Reading the numbers

A grid of `[t, h, w]` means `t x h x w` patches of 16 px, written as `t x h x w` rows of `3 x 2 x 16 x 16` (1536)
values in the output, and `t x h x w / 4` tokens after the 2x2 merge. A picture is one temporal patch (`t = 1`), its
frame repeated to fill the temporal patch of two. Each side is rounded to a multiple of 32 px with the area kept
inside the pixel budget: a 37x29 picture is lifted to 64x64 (`[1, 4, 4]`), and a 2048x1536 picture keeps its size
(`[1, 96, 128]`). The digests are of the output's bytes in little-endian order, row after row.

## What these rows leave out

* Clips: the file holds no video section.
* Audio: the feature extractor the same file configures is not recorded here.
