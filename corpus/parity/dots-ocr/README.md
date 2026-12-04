# dots.ocr image processor: the library class's outputs over seeded pixels

What the image processor that the dots.ocr checkpoint names computes for six seeded pictures and five edge
pictures, so that a consumer can check its image preprocessing for the checkpoint's own configuration against a
reference:

| rows file | checkpoint | revision | class |
|---|---|---|---|
| `transformers-<release>-images.jsonl` | `dots-studio/dots.ocr` | `c0111ce6bc07803dbc267932ffef0ae3a51dc951` | `Qwen2VLImageProcessor` |

The checkpoint's `preprocessor_config.json` names a class the library itself defines, so the reference is that
class, built with every key of that file but those that name a class (`image_processor_type`, `processor_class`,
`auto_map`; the processor class it names is code of the checkpoint, and none of it is run). The first line of each
rows file names the checkpoint, the revision the configuration file was read at, its sha256, the keys as they were
passed and the library pins. The checkpoint has no fixture here, and its revision is the commit its `main` named when
the file was read.

## Files

| file | content |
|---|---|
| `images.jsonl` | the class list of the inputs: byte-equal to that of `../lfm3-vl-2b`, whose `gen_inputs.py` makes the files |
| `record_dots_ocr.py` | the recorder (`python -I record_dots_ocr.py --inputs <dir> --lists <dir> --preprocessor-config <file> ...`) |
| `transformers-<release>-images.jsonl` | per picture: its size, the sha256 of its RGB bytes, the shape of `pixel_values`, the sha256 of the float32 output and of its float16 and bfloat16 roundings, the grid of patches `grid_thw` and the count of placeholder tokens that grid takes (`t x h x w / merge_size**2`) |
| `edge/images.jsonl` | the class list of five edge pictures, byte-equal to that of `../lfm3-vl-2b/edge`, whose `gen_edge_inputs.py` makes the files |
| `edge/transformers-<release>-images.jsonl` | the rows of those pictures (the recorder run with `--lists edge`), as above; a picture the class refuses holds the refusal |

The digests are of the output's bytes in little-endian order, in the order of its shape.

## What these rows leave out

* The prompt: the token ids a model reads around the placeholder are not recorded; only the count of placeholder
  tokens is.
* Video: the configuration holds no video section, and no clip is recorded.
