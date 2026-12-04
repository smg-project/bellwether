# llava-family image processors: the library classes' outputs over seeded pixels

What the image processor that each of three checkpoints names computes for six seeded pictures, so that a consumer
can check its image preprocessing for the checkpoint's own configuration against a reference:

| rows file | checkpoint | revision | class |
|---|---|---|---|
| `llava-1.5-7b-hf-transformers-<release>-images.jsonl` | `llava-hf/llava-1.5-7b-hf` | `b234b804b114d9e37bb655e11cbbb5f5e971b7a9` | `CLIPImageProcessor` |
| `llava-v1.6-mistral-7b-hf-transformers-<release>-images.jsonl` | `llava-hf/llava-v1.6-mistral-7b-hf` | `2424fdd47412fccc66d91719126b420e9fbd7065` | `LlavaNextImageProcessor` |
| `pixtral-12b-transformers-<release>-images.jsonl` | `mistral-community/pixtral-12b` | `c2756cbbb9422eba9f6c5c439a214b0392dfc998` | `PixtralImageProcessor` |

Each checkpoint's `preprocessor_config.json` names a class the library itself defines, so the reference is the class
the checkpoint names, built with every key of that file but those that name a class (`image_processor_type`,
`processor_class`, `auto_map`). No code of a checkpoint is run. The first line of each rows file names the
checkpoint, the revision the configuration file was read at, its sha256, the keys as they were passed and the library
pins. The first two revisions are those of the checkpoints' fixtures here; the third checkpoint has no fixture, and its
revision is the commit its `main` named when the file was read.

## Files

| file | content |
|---|---|
| `images.jsonl` | the class list of the inputs: byte-equal to that of `../lfm3-vl-2b`, whose `gen_inputs.py` makes the files |
| `record_llava.py` | the recorder (`python -I record_llava.py --inputs <dir> --lists <dir> --preprocessor-config <file> ...`) |
| the three rows files | per picture: its size, the sha256 of its RGB bytes, the shape of `pixel_values`, `image_sizes` where the class gives them, and the sha256 of the float32 output and of its float16 and bfloat16 roundings |
| `edge/images.jsonl` | the class list of five edge pictures, byte-equal to that of `../lfm3-vl-2b/edge`, whose `gen_edge_inputs.py` makes the files |
| `edge/<checkpoint>-transformers-<release>-images.jsonl` | the rows of those pictures for each of the three checkpoints (the recorder run with `--lists edge`), as above |

The digests are of the output's bytes in little-endian order, in the order of its shape.

## What these rows leave out

* The prompt: the number of image tokens a model reads per picture is not recorded.
