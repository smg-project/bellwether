# Gemma 4: the processors' outputs

What the Hugging Face image processor of the family computes for 40 images and 2 videos: the
target size, the soft token count, the output and position shapes, and FNV-1a digests of the output as float32 and
bfloat16 and of the positions. And what the audio section of `google/gemma-4-26B-A4B-it`'s `processor_config.json`,
read at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, computes for six clips made from integers.
The 18 synthetic images are also recorded at the soft-token budgets 140, 560 and 1120.

## Files

| file | content | source, as the file states it |
|---|---|---|
| `gemma4_preprocess_fingerprints.json` | 40 image cases and 2 video cases under the processor settings the file carries (`processor`) | `generate_gemma4_preprocess_fingerprints.py`; reference `transformers/models/gemma4/image_processing_gemma4.py` (torchvision backend), sha256 5d280d5448b1c219183a27e95b6aa7178b350275772d07881c91c65f13fa815e; transformers 5.17.0, torch 2.13.0+cu130, numpy 2.2.6 |
| `transformers-5.17.0-audio.jsonl` | per clip: its sample count and digest, the shape and the sha256 of the float32 features and of their float16 and bfloat16 roundings, and the shape and true count of the feature mask | `record_gemma4_audio.py`; reference: the library's `Gemma4AudioFeatureExtractor`, given the values of the `feature_extractor` section of the configuration file above (sha256 32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c); transformers 5.17.0, torch 2.13.0+cpu, numpy 2.2.6 |
| `transformers-5.17.0-image-budgets.jsonl` | the 18 synthetic image cases of `gemma4_preprocess_fingerprints.json` at the soft-token budgets 140, 560 and 1120, which that file leaves out, in its own case form | `record_gemma4_budgets.py`, which runs the generator above at those budgets; transformers 5.17.0, torch 2.13.0+cpu, numpy 2.2.6 |
| `edge/images.jsonl` | the class list of five edge pictures, byte-equal to that of `../lfm3-vl-2b/edge`, whose `gen_edge_inputs.py` makes the files | `../lfm3-vl-2b/gen_edge_inputs.py` |
| `edge/transformers-5.17.0-images.jsonl` | per edge picture: the shape and the sha256 of the float32 pixel values (padded to the budget's patches, as the class pads them) and of their float16 and bfloat16 roundings, the soft-token count, the patch grid the real positions span (width x height) and the sha256 of the position ids | `record_gemma4_images.py` (run with `--lists edge`); `Gemma4ImageProcessor` built with the `image_processor` section of the `processor_config.json` the audio rows pin; transformers 5.17.0, torch 2.13.0+cpu |
| `videos.jsonl` | the class list of eight clips, byte-equal to that of `../lfm3-vl-2b`, whose `gen_inputs.py` makes the files | `../lfm3-vl-2b/gen_inputs.py` |
| `transformers-5.17.0-videos.jsonl` | per clip of `videos.jsonl`: the shape and the sha256 of the float32 `pixel_values_videos` (padded to the budget's patches, as the class pads them) and of their float16 and bfloat16 roundings, the soft-token count, the patch grid the real positions span (width x height) and the sha256 of the position ids, or the class's refusal | `record_gemma4_videos.py`; reference: the library's `Gemma4VideoProcessor`, built with the `video_processor` section of the `processor_config.json` the audio rows read (the same revision and sha256); transformers 5.17.0, torch 2.13.0 CPU |

## The audio rows

The section names `Gemma4AudioFeatureExtractor`, which the library itself defines. The class is given the section's
values under the names it reads: `frame_length` and `hop_length` (in samples) as `frame_length_ms` and
`hop_length_ms`, every other value of the class's arguments as it stands. The first line of the rows file names the
checkpoint, the revision, the sha256 of the configuration file, the arguments passed, the keys left out, the FFT length
the class built, the call, and the library pins. No code of the checkpoint is run.

Each clip is made from integers alone, so that any consumer can make the same samples: a 32-bit linear congruential
sequence (`s = 1664525 * s + 1013904223 mod 2**32`, seeded per clip) gives a noise term of `(s >> 20) - 2048`; a
triangle wave of the clip's period and amplitude is added; the sum is clamped to int16, and a sample is that int16
divided by 32768 as float32. Each row names the seed, the period, the amplitude and the sha256 of the clip's float32
bytes. The six clips run from 0.1 s to 31 s at 16 kHz; the last is longer than the class's 30 s cut.

The digests are of the output's bytes in little-endian order, in the order of its shape. The rows are recorded with
`python -I -B record_gemma4_audio.py --processor-config <file> --checkpoint <id> --revision <commit> --out <file>`.

What the rows leave out: batches (each clip is handed alone, so the padding of a batch to its longest clip is not
recorded) and the prompt (the number of audio tokens a model reads per clip is not recorded).

## The video rows

The `video_processor` section names `Gemma4VideoProcessor`, which the library itself defines; the class is
built with every value of the section but the one that names it. Each clip is handed as its frames with
`do_sample_frames=False`, so the section's `num_frames` and `do_sample_frames` pick no frame. The rows are
recorded with `python -I -B record_gemma4_videos.py --inputs <dir> --lists . --processor-config <file>
--checkpoint <id> --revision <commit> --out <file>`.

## The other budgets

The class accepts the soft-token budgets 70, 140, 280, 560 and 1120, and `gemma4_preprocess_fingerprints.json` records
every image case at 280 and 70. `record_gemma4_budgets.py` loads the generator beside it and records its synthetic
cases at 140, 560 and 1120 with the generator's own seeded images, processor settings, case names and digests; the
first line of the rows file names the budgets, the generator's sha256 and the library pins. The file cases are left
out: the generator reads their images from the gateway repository's layout.
