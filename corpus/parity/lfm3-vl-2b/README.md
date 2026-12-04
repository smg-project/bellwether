# LFM3-VL processor sections: the library classes' outputs over seeded pixels

What the image section and the video section of `LiquidAI/LFM3-VL-2B`'s `processor_config.json` compute for six
seeded pictures and eight seeded clips, so that a consumer can check its image and video preprocessing for the
checkpoint's own configuration against a reference.

The checkpoint's two sections have the shape of the Qwen vision-language processors (a pixel budget in `size`, a
16 px patch, a 2x2 merge, a temporal patch of 2), and name processor classes that only the checkpoint's remote code
defines. That code is not run. The reference is the library's own classes built with the checkpoint's sections:
`Qwen2VLImageProcessor` with the image section and `Qwen3VLVideoProcessor` with the video section, each given every
key of its section but those that name a class (`image_processor_type`, `video_processor_type`, `auto_map`,
`processor_class`). The first line of each rows file names the checkpoint revision, the sha256 of the configuration
file, the two sections as they were passed and the library pins.

## Files

| file | content |
|---|---|
| `images.jsonl`, `videos.jsonl` | the classes: one line per input with its file name under the generator's output directory, its size, its recipe, and the file's byte count and sha256 |
| `gen_inputs.py` | the seeded generator of the inputs (numpy only; `python -I gen_inputs.py --out <dir>`): raw RGB bytes, a picture row by row, a clip frame after frame |
| `record.py` | the recorder of the rows (`python -I record.py --inputs <dir> --processor-config <file> ...`) |
| `transformers-<release>-images.jsonl` | per picture: its size, the sha256 of its RGB bytes, the grid (`t, h, w`), the output shape, and the sha256 of the float32 output and of its float16 and bfloat16 roundings |
| `transformers-<release>-videos.jsonl` | per clip: the frame size and count, the grid, the shape and the three digests; `refused` with the class's own message where it takes no such clip |
| `gen_edge_inputs.py` | the seeded generator of five edge pictures (`python -I gen_edge_inputs.py --out <dir> --lists edge`): one pixel, 1 x 250, 250 x 1, 199 x 1 and 4097 x 4096 (width x height), made by the recipes of `gen_inputs.py` |
| `edge/images.jsonl`, `edge/videos.jsonl` | the class list of those pictures and an empty clip list: `record.py` reads its lists beside itself, so a copy of it in `edge/` records them |
| `edge/transformers-<release>-images.jsonl` | the rows of those pictures, as above; `refused` with the class's own message where it takes no such picture |

The inputs are not stored here: the generator is deterministic, and the class lists carry every file's sha256, so
a regenerated input is checked before the numbers are used. Nothing is decoded: the bytes are the pixels.

## Reading the numbers

A grid of `[t, h, w]` means `t x h x w` patches of 16 px, written as `t x h x w` rows of `3 x 2 x 16 x 16` values
in the output, and `t x h x w / 4` tokens after the 2x2 merge. A picture is one temporal patch (`t = 1`); a clip of
`n` frames is `ceil(n / 2)`, the last frame repeated when `n` is odd. The digests are of the output's bytes in
little-endian order, row after row.

## What these rows leave out

* The checkpoint's own processor classes: a difference between them and the library classes built with the same
  sections would not show here.
* Frame sampling: a clip is handed as its frames with `do_sample_frames=False`, at the section's `fps`, so the
  rows say nothing of which frames are picked from a file, nor of decoding one.
* The single-frame clip is a `refused` row: the library's video class takes no clip shorter than the temporal
  patch. A consumer that answers such a clip is not contradicted by it.
* A configuration with `cap_pixels_per_frame` set: the checkpoint's section leaves it off.
