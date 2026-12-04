# Inkling: audio and vision preprocessing fingerprints

Fingerprints of the audio and vision preprocessing for the family: 4 audio cases (the shape, the token counts and an
FNV-1a digest of the int32 output) and 2 vision cases (the shape, the token counts and an FNV-1a digest of the float32
output), each from a seeded synthetic input. And what the library's `InklingImageProcessor` computes for ten
seeded pictures, given the values of the `image_processor` section of `thinkingmachines/Inkling`'s
`processor_config.json` read at revision `828496eeae4c243ff1a22f7f28ff83694f2f7bc9`.

## Files

| file | content | source, as the file states it |
|---|---|---|
| `inkling_preprocess_fingerprints.json` | 4 audio cases and 2 vision cases | none: the file states no reference, no generator and no library version |
| `transformers-5.17.0-images.jsonl` | 10 seeded pictures from 1x1 to 1000x7: per picture its size, seed and digest, the shape and the sha256 of `pixel_values` as float32 and as bfloat16, and the patch count | `record_inkling_images.py`; reference: the library's `InklingImageProcessor`, given the values of the `image_processor` section of `thinkingmachines/Inkling`'s `processor_config.json` at revision `828496eeae4c243ff1a22f7f28ff83694f2f7bc9` (sha256 b4a3962ea5f7ec39f40b5cf14e57ce99776c3dcce4756a110f7a169809e3a04c); transformers 5.17.0, torch 2.13.0+cpu, torchvision 0.28.0+cpu, numpy 2.2.6 |
| `edge/images.jsonl` | the class list of five edge pictures, byte-equal to that of `../lfm3-vl-2b/edge`, whose `gen_edge_inputs.py` makes the files | `../lfm3-vl-2b/gen_edge_inputs.py` |
| `edge/transformers-5.17.0-images.jsonl` | per edge picture: the decoded size and the sha256 of its RGB bytes, the shape and the sha256 of `pixel_values` as float32 and of their float16 and bfloat16 roundings, and the patch count | `record_inkling_images_edge.py` (run with `--lists edge`); `InklingImageProcessor` built with the `image_processor` section of the `processor_config.json` the seeded rows pin; transformers 5.17.0, torch 2.13.0+cpu |

No generator for `inkling_preprocess_fingerprints.json` stands in smg, and the test that reads it there calls itself
a regression check. Until the file is recorded again from the family's reference with its source stated, it shows
that an output did not change, not that it agrees with the reference.

## The image rows

The class cuts a picture into patches of the section's size, 40, without resizing it (the configuration sets no
`rescale_image_frac`): `ceil(height / 40)` rows and `width // 40 + 1` columns, so a width that is an exact multiple of
40 gains a column of padding patches (40x40 gives 2 patches, 39x39 gives 1). The sizes take widths and heights on both
sides of a multiple. Each picture is the seeded pattern R=(x*7+y*3)%256, G=(x*5+y*11)%256, B=(x+y*2)%256, each plus
the seed with u8 wraparound. The rows are recorded with
`python -I -B record_inkling_images.py --processor-config <file> --checkpoint <id> --revision <commit> --out <file>`.

## Wanted

One vision case whose configuration sets `rescale_image_frac`, recorded from the reference by a generator, not written
by hand. The two vision cases here do not rescale, so no case binds the Lanczos filter of that step.
