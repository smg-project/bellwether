# GLM-5.3-Flash processor sections: the library classes' outputs over seeded pixels

What the image section and the video section of `zai-org/GLM-5.3-Flash`'s `processor_config.json` compute for six
seeded pictures and eight seeded clips, so that a consumer can check its image and video preprocessing for the
checkpoint's own configuration against a reference.

The checkpoint's sections name `Glm5NextImageProcessor` and `Glm5NextVideoProcessor`, which the library itself
defines, so the reference is the class the checkpoint names: each is built with every key of its section but those
that name a class (`image_processor_type`, `video_processor_type`, `auto_map`, `processor_class`). No code of the
checkpoint is run. The first line of each rows file names the checkpoint, the revision the configuration file was
read at (`eb9eb208eb0d988989d07a6a12d0fdeb5f52574a`), its sha256, the two sections as they were passed and the library
pins.

## Files

| file | content |
|---|---|
| `images.jsonl`, `videos.jsonl` | the classes of inputs: byte-equal to those of `../lfm3-vl-2b`, whose `gen_inputs.py` makes the files |
| `record_glm53_flash.py` | the recorder of the rows (`python -I record_glm53_flash.py --inputs <dir> --lists <dir> --processor-config <file> ...`) |
| `transformers-<release>-images.jsonl` | per picture: its size, the sha256 of its RGB bytes, the grid (`t, h, w`), the output shape, and the sha256 of the float32 output and of its float16 and bfloat16 roundings |
| `transformers-<release>-videos.jsonl` | per clip: the frame size and count, the grid, the shape and the three digests; `refused` with the class's own message where it takes no such clip |
| `edge/images.jsonl`, `edge/videos.jsonl` | the class list of five edge pictures, byte-equal to that of `../lfm3-vl-2b/edge`, whose `gen_edge_inputs.py` makes the files, and an empty clip list (the recorder reads one) |
| `edge/transformers-<release>-images.jsonl` | the rows of those pictures (the recorder run with `--lists edge`), as above |

## Reading the numbers

A grid of `[t, h, w]` means `t x h x w` patches of 14 px, written as `t x h x w` rows of `3 x 2 x 14 x 14` values
in the output, and `t x h x w / 4` tokens after the 2x2 merge. A picture is one temporal patch (`t = 1`); a clip of
`n` frames is `ceil(n / 2)`, the last frame repeated when `n` is odd. The digests are of the output's bytes in
little-endian order, row after row.

## What these rows leave out

* Frame sampling: a clip is handed as its frames with `do_sample_frames=False`, at the section's `fps`, so the
  rows say nothing of which frames are picked from a file, nor of decoding one.
