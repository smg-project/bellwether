# Kimi-K2.5 media section: the library classes' outputs over seeded pixels

What the `media_proc_cfg` section of `moonshotai/Kimi-K2.5`'s `preprocessor_config.json` computes for six seeded
pictures and eight seeded clips, so that a consumer can check its image and video preprocessing for the checkpoint's
own configuration against a reference.

The checkpoint's configuration names processor classes that only its remote code defines. That code is not run.
The reference is the library's own `Kimi_K25ImageProcessor` and `Kimi_K25VideoProcessor`, each given the section's
values under the names the class reads: `patch_limit_on_one_side` as `size.max_height` and `size.max_width` (patches
per side), `in_patch_limit` as the picture's `max_patches`, `in_patch_limit_each_frame` as the clip's `max_patches`,
`merge_kernel_size` as `merge_size`, `temporal_merge_kernel_size` as `temporal_patch_size`, `sample_fps` as `fps`, and
`patch_size`, `image_mean` and `image_std` as they stand. The first line of each rows file names the checkpoint, the
revision the configuration file was read at (`4d01dfe0332d63057c186e0b262165819efb6611`), its sha256, every pair,
every key of the section that is not passed, and the library pins.

## Files

| file | content |
|---|---|
| `images.jsonl`, `videos.jsonl` | the classes of inputs: byte-equal to those of `../lfm3-vl-2b`, whose `gen_inputs.py` makes the files |
| `record_kimi_k25.py` | the recorder of the rows (`python -I record_kimi_k25.py --inputs <dir> --lists <dir> --preprocessor-config <file> ...`) |
| `transformers-<release>-images.jsonl` | per picture: its size, the sha256 of its RGB bytes, the grid (`t, h, w`), the output shape, and the sha256 of the float32 output and of its float16 and bfloat16 roundings |
| `transformers-<release>-videos.jsonl` | per clip: the frame size and count, the grid, the shape, the chunk count and the three digests; `refused` with the class's own message where it takes no such clip |
| `edge/images.jsonl`, `edge/videos.jsonl` | the class list of four of the five edge pictures of `../lfm3-vl-2b/edge`, whose `gen_edge_inputs.py` makes the files (the 4097 x 4096 picture is held back, see below), and an empty clip list (the recorder reads one) |
| `edge/transformers-<release>-images.jsonl` | the rows of those pictures (the recorder run with `--lists edge`), as above |

## What these rows leave out

* The checkpoint's own processor classes: a difference between them and the library classes given the same values
  would not show here.
* The 4097 x 4096 edge picture: at that size the checkpoint's own processor (Pillow's bicubic resize) and the library
  class (its torchvision resize) part by up to two levels on a fraction of the resized bytes; its row is held back
  until that difference is settled.
* Frame sampling: a clip is handed as its frames with `do_sample_frames=False`, at the section's `sample_fps`, so the
  rows say nothing of which frames are picked from a file, nor of decoding one.
