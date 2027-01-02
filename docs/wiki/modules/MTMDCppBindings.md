---
title: MTMD ctypes Bindings
module_name: llama_cpp.mtmd_cpp
source_file: llama_cpp/mtmd_cpp.py
last_updated: 2027-01-01
version_target: "latest"
---

# MTMD ctypes Bindings

`llama_cpp.mtmd_cpp` exposes the vendored MTMD C API through ctypes. For image,
audio and video chat, start with [Llama Multimodal](LlamaMultimodal.md). Use these
bindings when integrating a custom runtime that manages native handles directly.

## Open and query a projector

Replace the paths with matching backbone/mmproj GGUF files. Keep the backbone
alive until the MTMD context is released.

```python
from contextlib import closing

from llama_cpp import Llama, mtmd_cpp as mtmd

with closing(Llama(model_path="/path/to/model/backbone.gguf", n_gpu_layers=-1)) as llm:
    params = mtmd.mtmd_context_params_default()
    ctx = mtmd.mtmd_init_from_file(b"/path/to/model/mmproj.gguf", llm._model.model, params)
    if not ctx:
        raise RuntimeError("Failed to load the multimodal projector")
    try:
        print("Media marker:", mtmd.mtmd_get_marker(ctx).decode("utf-8"))
        print("Vision:", mtmd.mtmd_support_vision(ctx))
        print("Audio:", mtmd.mtmd_support_audio(ctx))
    finally:
        mtmd.mtmd_free(ctx)
```

`llm._model.model` is an internal native handle used here for direct C API access.
Use `mtmd_get_marker(ctx)` for the loaded model rather than assuming the default
marker matches every projector.

## Processing flow

| Step | API |
| --- | --- |
| Decode encoded media | `mtmd_helper_bitmap_init_from_file` / `mtmd_helper_bitmap_init_from_buf`. |
| Prepare inputs | `mtmd_input_chunks_init`, then `mtmd_tokenize` or `mtmd_tokenize_from_parts`. |
| Encode media | `mtmd_encode_chunk` or `mtmd_batch_*`; text chunks already contain token IDs. |
| Evaluate with the backbone | `mtmd_helper_eval_chunks`, or submit copied embeddings and positions to the llama context. |
| Release resources | `mtmd_input_chunks_free`, `mtmd_bitmap_free`, `mtmd_helper_video_free`, then `mtmd_free`. |

Check return codes and release partially created resources on failure. Copy
borrowed embedding/output buffers before the owning context is reused or freed.
`mtmd_helper_get_n_tokens` counts input rows; `mtmd_helper_get_n_pos` counts decoder
positions. These counts can differ for M-RoPE models.

If `mtmd_init_from_file` returns NULL, check the native log. For example,
DeepSeek-OCR projectors require tile counts within `0 <= min <= max <= 256`.
For `mtmd_tokenize`, check the marker count before calling. A mismatch can
return code `2`, the same code as a clip too short for audio preprocessing.

For Qwen3-Omni projectors with deepstack vision, the native encoder pads each
audio embedding row to the wider vision row width. After `mtmd_encode_chunk`
succeeds, pass `mtmd_get_output_embd(ctx)` directly to the decode helper.
The returned buffer already includes the padding.

## Media decoding options

`mtmd_helper_bitmap_init_from_file` and `mtmd_helper_bitmap_init_from_buf`
limit standalone audio to **3,600 seconds (1 hour)** per clip. The helper
checks the decoded frame count before allocating the PCM buffer and returns
a null bitmap if the clip is too long. The limit is fixed for both linear
and sinc resampling. Video decoders handle soundtracks separately.

The native helper limits each source image or video frame to **67,108,864
pixels** (`width × height`). An 8192 × 8192 image fits. Resize larger sources
before submitting them. Lowering `image_max_tokens` controls the projector's
token budget and cannot bypass the decoder limit. The default chat loader
checks the Pillow header before compositing or encoding the image.

MTMD now keeps different preprocessed image shapes in separate batches,
even when their token grids match. Use `mtmd_image_tokens_get_decoder_pos()`
for positions. The deprecated `get_nx` and `get_ny` queries can return
the flattened token count and 1 for normal and SenseNova U1 positions.

In 0.4.11, MTMD switched from `stb_image` to Wuffs for JPEG, PNG, GIF, BMP,
TGA and binary PNM images (PPM P6 and PGM P5). The ctypes signatures and
media detection order stayed the same.
After checking for audio, the helpers try the image decoder.

- `mtmd_helper_get_media_meta` reads the image dimensions without decoding a full RGB bitmap.
- `mtmd_helper_bitmap_init_from_file` and `mtmd_helper_bitmap_init_from_buf` decode to RGBA, then discard alpha to preserve the previous RGB values. For a transparent image, this differs from the [default chat loader](LlamaMultimodal.md#image-inputs), which composites a background first.

If Wuffs cannot read the input, MTMD checks for WebP. It decodes WebP as
a single image using FFmpeg when built with `MTMD_VIDEO`. Put `ffmpeg` and
`ffprobe` on `PATH` or set `options.video_params.ffmpeg_bin_dir`. Builds
without built-in video support can use a custom decoder for WebP.
Other unrecognized inputs fall through to video detection, so an unsupported
still image may be classified as video or rejected.

Start with the native defaults and set only the options you need. For example,
to decode video frames at their stored dimensions and resample separate audio
with a windowed sinc filter, prepare the options before loading media.

```python
from llama_cpp import mtmd_cpp as mtmd

options = mtmd.mtmd_helper_init_opt_default()
options.video_params.no_soundtrack = True
options.video_params.no_pixel_aspect = True
options.audio_resample_sinc = True
```

Pass `options` to `mtmd_helper_bitmap_init_from_file` or
`mtmd_helper_bitmap_init_from_buf`. For handler defaults, pass
`mtmd_helper_init_opt=options` when constructing `MTMDBaseHandler`.
All three flags default to `False`. The sinc filter applies to standalone
audio. Video decoders supply their own soundtrack samples at the requested rate.

Read `mtmd_get_video_config(ctx, width, height, n_frames, fps).tmpl` as an
`mtmd_video_template` value. For `MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER`, MTMD
wraps the whole video once and timestamps each frame pair using its first frame.

Video options accept a `mtmd_helper_video_decoder` callback table. See the
[custom decoder contract and runnable example](LlamaMultimodal.md#custom-video-decoders).
The native `video` capability reports built-in decoding only; it does not count
custom decoders.

## Inspect media without loading a model

`mtmd_helper_get_media_meta` reads encoded media metadata: image dimensions,
audio source sample rate/duration, or video dimensions/duration/frame count.
It returns `0` on success and `1` for an unrecognized format. Unknown duration
and video frame count are `-1`; fields not applicable to the media type keep
their defaults. Video probing uses ffprobe or the configured custom decoder's
`open`/`close`, without reading frames. Keep custom callbacks alive for the call.

```python
import ctypes
from pathlib import Path
from llama_cpp import mtmd_cpp as mtmd

payload = Path("/path/to/reference.wav").read_bytes()
buffer = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
metadata = mtmd.mtmd_helper_media_meta()
options = mtmd.mtmd_helper_init_opt_default()
if mtmd.mtmd_helper_get_media_meta(buffer, len(buffer), options, ctypes.byref(metadata)) != 0:
    raise ValueError("Unrecognized media")
print(mtmd.mtmd_helper_media_type(metadata.type).name)
print(metadata.width, metadata.height, metadata.sample_rate, metadata.duration, metadata.n_frames)
```

For video, the probe returns display dimensions by default. Set
`options.video_params.no_pixel_aspect = True` before the query to prefer
`stored_width` and `stored_height` from the decoder. For audio, the probe
always reports the source sample rate, regardless of the resampling option.

## Audio generation

The TTS input ABI includes `speed` (default `1.0`) and `loudness` (default `0.0`,
model-defined loudness). Zero-initializing the structure leaves an invalid
`speed=0`; use `mtmd_helper_gen_audio_inp_default` or explicitly set both defaults.
`mtmd_helper_gen_audio_set_input` returns `2` for model-invalid input, including
unsupported delivery overrides, and `1` for other errors. Zonos3 supports speed
and loudness. Kokoro and tiny-voca also support speed. The high-level
`MTMDAudioGenerator.create_speech` exposes both settings; see
[Zonos3 synthesis](../examples/audio/audio-tts.md#zonos3).

The input also includes `speaker_ref_text` (optional reference transcript),
`cfg_scale` and `flow_steps` (`0` selects model defaults). These options are
model-specific; non-default CFG/flow settings are rejected by unsupported models.
`mtmd_gen_state_get_ref_codes` exposes the frame-major reference codes held by
the generation state. Copy the array before replacing the reference or freeing
the state.
`mtmd_gen_inp` includes serialized backbone-state input and flow/guidance fields
for YuE2 and MiniMax-Music3; initialize it with `mtmd_gen_inp_default(ctx)`.
VoxCPM2's `GEN_CODE` stage uses the flow/guidance fields and consumes backbone
hidden rows plus input embeddings for audio rows.
YuE2 is also supported by the high-level generator; see
[song synthesis](../examples/audio/audio-tts.md#yue2).

Read `mtmd_gen_audio_get_info(ctx).type` to identify the pipeline.
`mtmd_gen_audio_type.MTMD_GEN_AUDIO_TYPE_REVERB` (15)
identifies Reverb. The bindings recognize Reverb, MiniMax-Music3 and Fish S2.
These pipelines are outside the [models supported by `create_speech()`](../examples/audio/audio-tts.md).

For Hibiki, the reported type is `MTMD_GEN_AUDIO_TYPE_MOSHI`.
Read `mtmd_helper_get_capabilities(model, ctx).audio_duplex` to detect simultaneous
audio input and output. This realtime pipeline uses the low-level audio API.
Use matching native libraries: the duplex field changes the capability struct
returned by value, and the Kokoro, tiny-voca and VoxCPM2 enum values have shifted.

`mtmd_bitmap_set_transcript(bitmap, text)` copies a UTF-8 transcript onto a
reference bitmap. Pass `None` to clear it. For Qwen3-TTS, the helper sets this
from `speaker_ref_text`. The low-level `mtmd_gen_inp.speed` defaults to `1.0`.
`mtmd_gen_audio_g2p(ctx, word, buf, size)` writes a word's pronunciation to a
writable buffer for tiny-voca's template. It returns the byte length on success,
zero for no pronunciation and `-1` when the buffer is too small.

`mtmd_gen_audio_get_info` reports `n_channels`. Low-level `mtmd_gen_out.n_samples`
counts samples across all channels; helper `get_output` counts samples **per
channel**. Raw float32 PCM is interleaved, and WAV headers carry the channel count.
`mtmd_helper_gen_audio_max_frames` returns the model's default helper-step limit;
`0` lets the pipeline stop at EOS or its own limits. Helper initialization can return NULL
when the backbone context cannot run the model, including insufficient capacity.

## Source and compatibility

[`mtmd_cpp.py`](../../../llama_cpp/mtmd_cpp.py) documents signatures, callbacks,
return codes and ownership next to their original C declarations. The matching
[vendor headers](../../../vendor/llama.cpp/tools/mtmd/mtmd-helper.h) define the
helper ABI. Rebuild custom libraries from the vendor revision bundled with
your Python checkout. The layouts of `mtmd_helper_video_stream_info`,
`mtmd_helper_video_init_params` and `mtmd_helper_init_opt` must match even
when you use the default settings. The native helpers pass structures by
value, so a size mismatch can corrupt memory even when every symbol resolves.

### Position types

The exposed `mtmd_pos_type` enum mirrors an internal definition in
[`mtmd.cpp`](../../../vendor/llama.cpp/tools/mtmd/mtmd.cpp). It includes
`MTMD_POS_TYPE_SENSENOVA_U1 = 3`, `MTMD_POS_TYPE_CANVAS = 4`, and
`MTMD_POS_TYPE_COUNT = 5`. These constants do not add a public position-type
query or establish high-level support for a model on their own.

## APIs requiring a C++ bridge

These MTMD functions use C++ containers and have no direct ctypes binding.
A bridge must manage container lifetimes in C++ and pass data through the C
ABI with explicit lengths and capacities. See also the
[llama.cpp and GGML bridge TODOs](LlamaCppBindings.md#apis-requiring-a-c-bridge).

### Memory usage

[`mtmd.h`](../../../vendor/llama.cpp/tools/mtmd/mtmd.h) marks this C++ query
as unstable. The native model fitting code uses it to estimate memory needs.

- [ ] `mtmd_get_memory_usage(mmproj_fname, ctx_params)` — Flatten the
  `std::map<ggml_backend_dev_t, size_t>` in `mtmd_memory_usage` into device
  and byte-count pairs. Preserve `image_max_tokens` and `use_non_causal`.

### Internal debug APIs

[`mtmd-debug.h`](../../../vendor/llama.cpp/tools/mtmd/debug/mtmd-debug.h) declares these
helpers for debugging only. Their availability can vary by build.

- [ ] `mtmd_debug_encode_image(ctx, image)` — Rebuild the `std::vector<std::vector<float>>` from preprocessed image rows and their dimensions.
- [ ] `mtmd_debug_encode_audio(ctx, input)` — Build a `std::vector<float>` from preprocessed audio values.
- [ ] `mtmd_debug_preprocess_image(ctx, rgb_values, nx, ny)` — Build a `std::vector<uint8_t>` from RGB bytes and pass the image dimensions.
- [ ] `mtmd_debug_preprocess_audio(ctx, pcm_samples)` — Build a `std::vector<float>` from raw PCM samples.
