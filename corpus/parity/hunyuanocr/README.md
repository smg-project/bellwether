# HunyuanOCR image processor: the library class's outputs over seeded pixels

What the image processor that the HunyuanOCR checkpoint names computes for six seeded pictures and five edge
pictures, so that a consumer can check its image preprocessing for the checkpoint's own configuration against a
reference:

| rows file | checkpoint | revision | class |
|---|---|---|---|
| `transformers-<release>-images.jsonl` | `tencent/HunyuanOCR` | `47644ecc4fc854efa4f505155158831f36773ee4` | `HunYuanVLImageProcessor` |

The checkpoint's `preprocessor_config.json` names a class the library itself defines, so the reference is that
class, built with every key of that file but those that name a class (`image_processor_type`, `processor_class`,
`auto_map`; no code of the checkpoint is run). The first line of each rows file names the checkpoint, the revision
the configuration file was read at, its sha256, the keys as they were passed, the backend the library built (the
torchvision one, its default where torchvision is installed), the pixel bounds in force and the library pins. The
revision is the one `../../../fixtures/hunyuanocr` pins.

Two readings of the configuration that a consumer meets:

* It names `resample: 1`, but the class resizes bicubic whatever filter the configuration names.
* It holds `min_pixels` and `max_pixels` beside a `size` of other bounds; the class lays the first two over the
  `size`, so the bounds in force are 262144 to 16777216 pixels.

## Files

| file | content |
|---|---|
| `images.jsonl` | the class list of the inputs: byte-equal to that of `../lfm3-vl-2b`, whose `gen_inputs.py` makes the files |
| `record_hunyuanocr.py` | the recorder (`python -I record_hunyuanocr.py --inputs <dir> --lists <dir> --preprocessor-config <file> ...`) |
| `transformers-<release>-images.jsonl` | per picture: its size, the sha256 of its RGB bytes, the shape of `pixel_values`, the sha256 of the float32 output and of its float16 and bfloat16 roundings, the grid of patches `grid_thw` and the count of placeholder tokens the library's processor writes for that grid, `(h / merge_size) * (w / merge_size + 1) + 2` |
| `edge/images.jsonl` | the class list of five edge pictures, byte-equal to that of `../lfm3-vl-2b/edge`, whose `gen_edge_inputs.py` makes the files |
| `edge/transformers-<release>-images.jsonl` | the rows of those pictures (the recorder run with `--lists edge`), as above; a picture the class refuses holds the refusal |

The digests are of the output's bytes in little-endian order, in the order of its shape.

## What these rows leave out

* The prompt: the token ids a model reads around the placeholder are not recorded; only the count of placeholder
  tokens is.
* Video: the family's processor takes images alone, and no clip is recorded.
