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
| `transformers-<release>-frame-picks.jsonl` | per clip length and source rate of a fixed grid (that of `../qwen-vl`: every length up to 64 frames and one hour, at 15 source rates): the frames the video class picks at 2 frames a second (the recorder run with `--frame-picks 2.0`) |
| `edge/images.jsonl`, `edge/videos.jsonl` | the class list of five edge pictures, byte-equal to that of `../lfm3-vl-2b/edge`, whose `gen_edge_inputs.py` makes the files, and an empty clip list (the recorder reads one) |
| `edge/transformers-<release>-images.jsonl` | the rows of those pictures (the recorder run with `--lists edge`), as above |

## Reading the numbers

A grid of `[t, h, w]` means `t x h x w` patches of 14 px, written as `t x h x w` rows of `3 x 2 x 14 x 14` values
in the output, and `t x h x w / 4` tokens after the 2x2 merge. A picture is one temporal patch (`t = 1`); a clip of
`n` frames is `ceil(n / 2)`, the last frame repeated when `n` is odd. The digests are of the output's bytes in
little-endian order, row after row.

## What these rows leave out

* Frame sampling: a clip is handed as its frames with `do_sample_frames=False`, at the section's `fps`, so the
  video rows say nothing of which frames are picked from a file (the frame picks file does, below), nor of
  decoding one.

## The frame picks

The frames the video class picks itself are recorded apart with `--frame-picks 2.0`: its own `sample_frames`, the
class built with the checkpoint's video section (`fps` 2, `max_frames` 2048, `max_duration` 0), is asked with the
metadata of a clip alone: its length, its source rate and its duration as the length over the rate, as the library's
own video loaders state it. No clip is read or decoded. The class takes a frame each time the clip's clock reaches
the next half second, up to the clip's whole seconds; where that walk takes another count than `trunc(duration x 2)`
(at most 2,048), that many are spread by `numpy.linspace` and truncated instead; each frame is kept once and the
last repeated to an even count. It refuses
no clip of the grid, but a clip shorter than half a second gets no pick (225 rows), and a clip of 0 frames at every
source rate of the grid but 1 gets the picks 0 and -1 (14 rows): a duration of 0 sends the class to
`round((n - 1) / rate) + 1` seconds.

smg samples a clip of this family by the serving engine's own loader for it, not by this class. Its port of the
class, for a clip a generic loader kept whole, equals these picks on all 751 rows where the class picks frames within
the clip; where the class picks none or picks outside the clip, smg keeps the loader's frames and serves the clip.
