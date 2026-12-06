# Qwen2-VL and Qwen3-VL: the image and video processors' outputs

What the Hugging Face processors of the two families compute for fixed inputs: the resized size, the patches of
one image, the sampled frames and the grid of a clip, and the video prompt.

## Files

| file | content | source, as the file states it |
|---|---|---|
| `qwen_smart_resize.json` | the resized size of 26 input sizes under each of three sets of limits (`qwen2_vl`, `qwen3_vl`, `minimax_m3`) | `crates/multimodal/scripts/generate_qwen_smart_resize_golden.py` (the generator's path in smg); transformers 5.17.0; `minimax_m3_image_processor_sha256`, the sha256 of the MiniMax M3 image processor file |
| `qwen_pixel_norm.json` | one 448x448 synthetic image per family: the output shape, the grid and FNV-1a digests of the patches as bytes, float32 and bfloat16 | `generate_qwen_pixel_norm_golden.py`; `Qwen2VLImageProcessor`, transformers 5.17.0, torch 2.13.0+cu130, torchvision 0.28.0+cu130, numpy 2.2.6 |
| `qwen_preprocess_fingerprints.json` | 4 image cases and 1 video case: the grid, the shape and the FNV-1a digest of the patch bytes | `generate_qwen_preprocess_fingerprints.py`; pillow 12.3.0, torch 2.13.0+cu130, torchvision 0.28.0+cu130, transformers 5.17.0 |
| `qwen3_vl_video.json` | one 8-frame clip through `Qwen3VLVideoProcessor`: the sampled frames, the grid, the output shape and the token count | `generate_qwen3_vl_video_golden.py`; transformers 5.17.0, torch 2.13.0+cu130, torchvision 0.28.0+cu130 |
| `qwen3_vl_video_prompt.json` | 12 cases of the video prompt: the frames picked at 2 fps between 4 and 768 frames, the grid, the timestamps and the placeholder text | transformers 5.17.0; the file names no generator, `generate_qwen3_vl_video_prompt_golden.py` is the one that writes it |
| `edge/images.jsonl` | the class list of five edge pictures, byte-equal to that of `../lfm3-vl-2b/edge`, whose `gen_edge_inputs.py` makes the files | `../lfm3-vl-2b/gen_edge_inputs.py` |
| `edge/<checkpoint>-transformers-5.17.0-images.jsonl` | per edge picture: the grid, the shape and the sha256 of the float32 pixel values and of their float16 and bfloat16 roundings, or the class's refusal; one file for each of `Qwen/Qwen2-VL-2B-Instruct`, `Qwen/Qwen2.5-VL-3B-Instruct`, `Qwen/Qwen3-VL-4B-Instruct` and `Qwen/Qwen2.5-Omni-3B`, whose `preprocessor_config.json` the first row pins by revision and sha256 | `record_qwen_vl_images.py` (run with `--lists edge`); the class each config names, built with its values; transformers 5.17.0, torch 2.13.0+cpu |
| `images.jsonl` | the class list of six pictures, byte-equal to that of `../lfm3-vl-2b`, whose `gen_inputs.py` makes the files | `../lfm3-vl-2b/gen_inputs.py` |
| `qwen3-vl-4b-instruct-transformers-5.17.0-images.jsonl` | per picture of `images.jsonl`, for Qwen3-VL-4B-Instruct: the grid, the shape and the sha256 of the float32 pixel values and of their float16 and bfloat16 roundings, or the class's refusal | `record_qwen_vl_images.py` (run with `--lists .`); the class the config names, built with its values (the revision and sha256 of the edge rows); transformers 5.17.0, torch 2.13.0 CPU |
| `qwen2.5-omni-3b-transformers-5.17.0-images.jsonl` | per picture of `images.jsonl`, for Qwen2.5-Omni-3B: the grid, the shape and the sha256 of the float32 pixel values and of their float16 and bfloat16 roundings, or the class's refusal | `record_qwen_vl_images.py` (run with `--lists .`); the class the config names, built with its values (the revision and sha256 of the edge rows); transformers 5.17.0, torch 2.13.0 CPU |
| `videos.jsonl` | the class list of eight clips, byte-equal to that of `../lfm3-vl-2b`, whose `gen_inputs.py` makes the files | `../lfm3-vl-2b/gen_inputs.py` |
| `<checkpoint>-transformers-5.17.0-videos.jsonl` | per clip of `videos.jsonl`, for Qwen2-VL-2B-Instruct and Qwen2.5-VL-3B-Instruct: the grid, the shape and the sha256 of the float32 `pixel_values_videos` and of their float16 and bfloat16 roundings, or the class's refusal | `record_qwen_vl_videos.py`; reference: the library's `Qwen2VLVideoProcessor`, built from the checkpoint's `preprocessor_config.json` (the revision and sha256 of the edge rows); transformers 5.17.0, torch 2.13.0 CPU |
| `qwen3-vl-4b-instruct-transformers-5.17.0-videos.jsonl` | per clip of `videos.jsonl`, for Qwen3-VL-4B-Instruct: the grid, the shape and the sha256 of the float32 `pixel_values_videos` and of their float16 and bfloat16 roundings, or the class's refusal | `record_qwen_vl_videos.py` (run with `--video-config`); reference: the library's `Qwen3VLVideoProcessor`, built from the checkpoint's `video_preprocessor_config.json` at the revision of its image rows; transformers 5.17.0, torch 2.13.0 CPU |
| `qwen2.5-omni-3b-transformers-5.17.0-videos.jsonl` | per clip of `videos.jsonl`, for Qwen2.5-Omni-3B: the grid, the shape and the sha256 of the float32 `pixel_values_videos` and of their float16 and bfloat16 roundings, or the class's refusal | `record_qwen_vl_videos.py` (run with `--omni-call`); reference: the library's `Qwen2VLVideoProcessor`, built from the checkpoint's `preprocessor_config.json` (the revision and sha256 of the edge rows) and called with the video arguments of the library's `Qwen2_5OmniProcessor`; transformers 5.17.0, torch 2.13.0 CPU |
| `qwen2.5-vl-3b-instruct-transformers-5.17.0-frame-picks.jsonl` | per clip length and source rate of a fixed grid (every length up to 64 frames and one hour, at 15 source rates): the frames the class picks at 2 frames a second, or the class's refusal | `record_qwen_vl_videos.py` (run with `--frame-picks 2.0`); reference: the library's `Qwen2VLVideoProcessor.sample_frames`, the class built from the checkpoint's `preprocessor_config.json`; transformers 5.17.0, torch 2.13.0 CPU |
| `qwen3-vl-4b-instruct-transformers-5.17.0-frame-picks.jsonl` | per clip length and source rate of the same grid: the frames the class picks at 2 frames a second | `record_qwen_vl_videos.py` (run with `--frame-picks 2.0 --video-config`); reference: the library's `Qwen3VLVideoProcessor.sample_frames`, the class built from the checkpoint's `video_preprocessor_config.json` at the revision of its image rows; transformers 5.17.0, torch 2.13.0 CPU |

The clip `qwen3_vl_video.json` names (`tests/fixtures/videos/testsrc_128x96_8fps_1s.mp4`) is an input of smg's tests
and stays there.

## The video rows

The two checkpoints hold no `video_preprocessor_config.json`, so the library builds `Qwen2VLVideoProcessor` from
their `preprocessor_config.json`; the recorder asks it the same way and hands each clip as its frames with
`do_sample_frames=False`, so no frame is picked or dropped. transformers 5.17.0 applies no per-frame pixel cap in
this path and warns that it will in a later release (`cap_pixels_per_frame`); a run with `cap_pixels_per_frame=True`
gives the same rows for these clips. The rows are recorded with
`python -I -B record_qwen_vl_videos.py --inputs <dir> --lists . --config-dir <dir> --checkpoint <id> --revision <commit> --out <file>`.

Qwen2.5-Omni-3B holds no `video_preprocessor_config.json` either, but its processor hands `Qwen2VLVideoProcessor` the
video arguments of its own defaults, a size of 128 x 28 x 28 to 768 x 28 x 28 pixels a frame (`size`) in place of the
file's image budget, less the keys it takes for itself before the call (`seconds_per_chunk`,
`position_id_per_seconds`, `use_audio_in_video`). Its rows are recorded with `--omni-call`, which reads those defaults
from the library's `Qwen2_5OmniProcessorKwargs` and passes them the same way; the first line of the rows file names
the call.

Qwen3-VL-4B-Instruct holds a `video_preprocessor_config.json` of its own, whose `size` (4096 to 25165824 pixels,
counted over the frames of a clip) is not the image budget of its `preprocessor_config.json`. Its rows are recorded
with `--video-config`, which builds the class that file's `video_processor_type` names (`Qwen3VLVideoProcessor`) from
that file alone and hands the clips the same way; the first line names the class and the file's sha256. The class
refuses the clip of one frame, fewer than its temporal patch of 2; smg serves that clip, a known difference.

## The frame picks

The video rows hand each clip with no frame picked. The frames the class picks itself are recorded apart with
`--frame-picks 2.0`: its own `sample_frames` is asked with the metadata of a clip alone (its length and source rate)
at 2 frames a second, the rate the library's Qwen2.5-VL and Qwen2.5-Omni processors assume for the frames they are
handed, between the class's 4 and 768 frames in whole temporal groups of 2. No clip is read or decoded. The configs
of Qwen2-VL-2B-Instruct and Qwen2.5-Omni-3B build the same keys and give the same rows; the first line names the keys
and the call. The class answers a clip of 0 or 1 frame with a division by zero, and where its last pick equals the
clip's length, one past the last frame, indexing the frames by it fails.

Two known differences from smg's picks stand. smg clamps such a last pick to the last frame and serves the clip; in
the grid that is the rows of 59 frames at a source rate of 1 and of 61 frames at 8. And from 16,567 frames on, one
inner pick of some clips is one frame later in the library: its float32 `torch.arange` rounds the start of each block
of vector lanes, and the width of a block follows what the library dispatches to where it runs, so no one rule gives
its picks everywhere; smg rounds each position alone. The smallest such clip on a run with 8 lanes, at a source rate
of 1, is 16,567 frames, where pick 761 (from 0) is frame 16416 in the library and 16415 in smg. No row of the grid
falls in this class.

Qwen3-VL picks by a rule of its own. `Qwen3VLVideoProcessor.sample_frames`, the class built from the checkpoint's
`video_preprocessor_config.json` and recorded with `--frame-picks 2.0 --video-config`, takes `trunc(duration x rate)`
frames, at least 4, at most 768 and never more than the clip has, spread from the first frame to the last by
`numpy.linspace` and rounded; it refuses no clip (a clip of 0 frames gets no pick) and picks no frame past the end.
The `preprocessor_config.json` of Qwen3-Omni-30B-A3B-Thinking, from which the library builds `Qwen2VLVideoProcessor`
with another patch size and mean, gives the rows of the Qwen2.5-VL file.
