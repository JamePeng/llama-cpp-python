# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.12] Christmas Edition 🎄 — Faster Sampling and Streaming, Phonon TTS, and API Changes

- Faster sampling in `Llama.generate()`

    Ordinary generation and speculative verification now use
    `llama_sampler_sample()` when possible. The native sampler reuses its
    candidate buffer and accepts each token once. Python only updates the
    token history. Standalone `Llama.sample()`, grammar constraints, custom
    samplers, reasoning budgets, restored logits and contexts with backend
    samplers retain their existing behavior.

    **Inkling 2 Mini with DSpark** showed the largest peak throughput gain
    at **21.46%**. Both paths produced identical output tokens and draft
    acceptance counts for each configuration.

    | Model | Draft | Elapsed (s) | Output (tok/s) | Throughput gain |
    | --- | --- | ---: | ---: | ---: |
    | Qwen3.5-0.8B Q4_K_M | MTP | 6.728 → 6.350 | 304.40 → 322.53 | 5.95% |
    | Qwen4-35B-A3B Q8_0 + PLE | MTP | 28.623 → 28.225 | 71.55 → 72.56 | 1.41% |
    | Inkling 2 Mini AD-Q4_K | DFlash2 Q8_0 | 13.953 → 13.793 | 146.77 → 148.48 | 1.16% |
    | Inkling 2 Mini AD-Q4_K | DSpark Q8_0 | 15.085 → 12.420 | 135.77 → 164.90 | **21.46%** |
    | Gemma 4 E4B BF16 | MTP Assistant BF16 | 11.391 → 11.143 | 179.79 → 183.80 | 2.23% |

    Values show the fastest of two timed runs per path after warm-up
    (`33d1c69` → `e553295`) on an RTX 5090. Each run generated 2,048 tokens
    from the same text prompt with `temperature=0.7`, `top_p=0.9`,
    `repeat_penalty=1.1`, `seed=17`, `n_ctx=4096` and `draft_n_max=4`.
    Qwen4 used `n_cpu_moe=16`. Timings cover prompt evaluation and generation.
    They exclude model loading, tokenization and context reset.
    [See the run averages and how stopping at EOG affects verification](docs/wiki/modules/LlamaSpeculative.md#interpreting-sampling-benchmarks).
    On hybrid CPUs, core placement can also affect sampling latency.
    [P-core and E-core measurements and CPU MoE tuning](docs/wiki/modules/LlamaSpeculative.md#hybrid-cpus-and-speculative-decoding)

- Faster streaming detokenization and whitespace preservation

    Fixed missing spaces between words in streamed text and chat completions
    with Nanbeige4.3 and other affected tokenizers
    ([#197](https://github.com/JamePeng/llama-cpp-python/issues/197)).
    Python now decodes only new token pieces when safe. Custom tokenizers
    and vocabularies that can rewrite whitespace retain full-prefix decoding.
    Streaming and non-streaming responses now agree on UTF-8 text, stop
    sequences and `logprobs` offsets.

    At 2,048 output tokens, Python streaming time fell by **96.9–97.5%**
    across seven models in fixed-token replay. Each cell shows **before → after**
    in milliseconds, with the time saved in parentheses.

    | Model vocabulary | 256 tokens | 1,024 tokens | 2,048 tokens |
    | --- | ---: | ---: | ---: |
    | Nanbeige4.3-3B | 15.02 → 1.66 (89.0%) | 124.39 → 5.57 (95.5%) | 401.71 → 11.28 (97.2%) |
    | Qwen3.5-0.8B | 14.94 → 1.41 (90.6%) | 118.94 → 5.76 (95.2%) | 413.45 → 12.99 (96.9%) |
    | Qwen3.5-9B | 14.77 → 1.39 (90.6%) | 125.09 → 5.48 (95.6%) | 427.35 → 10.77 (97.5%) |
    | Qwen3.8-27B | 15.01 → 1.47 (90.2%) | 119.97 → 6.03 (95.0%) | 408.48 → 10.52 (97.4%) |
    | Qwen4-35B-A3B | 16.96 → 1.47 (91.3%) | 114.00 → 5.44 (95.2%) | 409.56 → 10.76 (97.4%) |
    | Inkling 2 Mini | 14.66 → 1.51 (89.7%) | 140.39 → 5.56 (96.0%) | 421.27 → 11.23 (97.3%) |
    | Gemma 4 E4B | 14.91 → 1.46 (90.2%) | 131.29 → 5.63 (95.7%) | 426.59 → 10.67 (97.5%) |

    Each model's tokenizer encoded the same English passage. Both versions
    (`b8b3535` → `44806ce`) replayed identical token IDs for that model.
    Values are medians of six runs after warm-up. Replay excludes model
    inference and speculative decoding.

    **Text-only streaming on an RTX 5090 and Intel Core i7-12700KF.**
    Median throughput rose by **1.16–4.96%** across the 11 configurations shown.
    Each configuration generated the same 1,024 token IDs
    before and after the change. Throughput includes inference and Python
    processing for the 1,023 tokens after the first text fragment.

    | Model and draft | Time to first text (ms) | Output (tok/s) | Throughput change |
    | --- | ---: | ---: | ---: |
    | Nanbeige4.3-3B Q8_0 | 15.03 → 14.63 | 153.89 → 161.53 | +4.96% |
    | Nanbeige4.3-3B Q8_0 + DFlash2 | 33.06 → 33.50 | 219.45 → 228.71 | +4.22% |
    | Qwen3.5-0.8B Q4_K_M | 21.41 → 20.01 | 713.43 → 748.32 | +4.89% |
    | Qwen3.5-9B Q8_0 + MTP | 30.18 → 30.77 | 215.99 → 221.43 | +2.52% |
    | Qwen3.8-27B Q5_K_M | 105.33 → 99.07 | 68.57 → 69.92 | +1.97% |
    | Qwen3.8-27B Q5_K_M + DFlash2 Q8_0 | 65.46 → 67.01 | 134.16 → 139.78 | +4.19% |
    | Qwen4-35B-A3B Q8_0 + PLE + MTP (`n_cpu_moe=12`) | 131.19 → 133.08 | 76.13 → 77.51 | +1.81% |
    | Qwen4-35B-A3B Q8_0 + PLE + MTP (`n_cpu_moe=16`) | 157.39 → 152.19 | 61.10 → 62.27 | +1.93% |
    | Inkling 2 Mini AD-Q4_K | 79.17 → 90.06 | 144.18 → 145.85 | +1.16% |
    | Inkling 2 Mini AD-Q4_K + DFlash2 | 111.34 → 103.46 | 162.08 → 169.12 | +4.34% |
    | Gemma 4 E4B BF16 | 24.87 → 23.79 | 113.83 → 115.90 | +1.82% |

    Values show before → after medians from four paired runs with alternating
    order after warm-up. Runs used the same prompt, a fresh KV cache, greedy
    sampling, `ignore_eos=True`, Flash Attention, `n_ctx=2048`, `n_batch=256`
    and `n_ubatch=128`. Draft limits were 7 for DFlash2, 2 for Qwen3.5 MTP
    and 4 for Qwen4 MTP. DFlash2 used Q8_0 for Qwen3.8 and BF16 for
    Nanbeige and Inkling. Both Qwen4 retests used eight CPU threads, with
    expert weights from the first 12 or 16 layers on the CPU.

    **Multimodal streaming with image input.** On the same hardware, median
    output throughput rose by **0.96–6.96%** across nine configurations.
    Median request time fell by **80–267 ms**, even though time to first
    text varied. Both versions produced identical token IDs and streamed
    text within each configuration.

    | Model and draft | Time to first text (ms) | Output (tok/s) | Throughput change | Request time saved (ms) |
    | --- | ---: | ---: | ---: | ---: |
    | Qwen3.5-0.8B Q4_K_M | 51.05 → 51.79 | 722.47 → 772.77 | +6.96% | 94 |
    | Qwen3.5-9B Q8_0 + MTP | 116.04 → 113.68 | 221.20 → 226.89 | +2.57% | 120 |
    | Qwen3.8-27B Q5_K_M | 233.58 → 233.13 | 71.19 → 71.87 | +0.96% | 136 |
    | Qwen3.8-27B Q5_K_M + DFlash2 Q8_0 | 187.78 → 187.88 | 132.11 → 134.22 | +1.60% | 121 |
    | Qwen4-35B-A3B Q8_0 + PLE + MTP (`n_cpu_moe=12`) | 1363.37 → 1418.90 | 89.98 → 91.12 | +1.27% | 80 |
    | Qwen4-35B-A3B Q8_0 + PLE + MTP (`n_cpu_moe=16`) | 1777.44 → 1779.48 | 70.27 → 71.56 | +1.84% | 267 |
    | Inkling 2 Mini AD-Q4_K | 247.20 → 249.00 | 145.24 → 147.38 | +1.47% | 104 |
    | Inkling 2 Mini AD-Q4_K + DFlash2 BF16 | 225.57 → 222.85 | 170.16 → 173.34 | +1.87% | 109 |
    | Gemma 4 E4B BF16 | 76.14 → 83.47 | 120.50 → 123.15 | +2.20% | 182 |

    Values are medians from four paired runs in alternating order after
    warm-up. Time to first text includes image processing and prompt
    evaluation. The first nonempty fragment, including any reasoning,
    starts the throughput measurement. Time saved is the difference
    between median full request times.

    Each run used `GenericMTMDChatHandler`, a BF16 projector, the same
    550 × 368 photo and prompt, a fresh KV cache and 1,024 output tokens.
    We used greedy sampling, Flash Attention, `n_ctx=4096`, `n_batch=512`
    and `n_ubatch=256`, with the same draft limits as the text-only tests.

    **Qwen4 MTP and time to first token (TTFT).** Follow-up image tests
    found no consistent TTFT regression from incremental detokenization.
    The target model spent **98.2–98.6%** of TTFT processing text and image
    embeddings. Vision encoding took about 10 ms, and MTP skipped media
    checkpoints. With `n_cpu_moe=12` or `16`, restricting inference to
    P-cores showed no consistent advantage over default scheduling on the
    i7-12700KF. [Hybrid CPU tuning](docs/wiki/modules/LlamaSpeculative.md#hybrid-cpus-and-speculative-decoding)

- XTC candidate selection

    - **Before the fix**, Python read the selected index from the start of
      the original array, even when XTC had skipped candidates. In a 32-token
      regression test, XTC skipped the first two candidates, but Python
      returned token ID `0` instead of `2`.
    - **After the fix**, Python reads the index relative to the remaining
      candidates and restores the full vocabulary before each draw or grammar
      retry. Two consecutive draws in the same test now return `2` and `3`
      as expected.

- Text and multimodal chat

    - Built-in text and MTMD chat handlers now forward `penalty_last_n`,
      `dynatemp_range`, `dynatemp_exponent`, `min_keep` and `grammar_lazy`.
      Functionary and ChatML tool calls also pass these options to the sampler.
    - MTMD chat now supports `assistant_prefill=True` to continue the final
      assistant message. Supported chat templates honor `add_generation_prompt=False`
      when the prompt already includes the assistant header.
    - Chat now applies `active_loras` and `control_vector` during both prefill
      and generation, including when evaluating images. The model re-evaluates
      the prompt for each request with adapters and when switching back to
      the base model to avoid reusing KV state from different weights.

- Phonon and Pocket TTS

    - [Phonon](docs/wiki/examples/audio/audio-tts.md#phonon) now uses the
      GGUF's `tts` template for Japanese character spacing. Pass `language="ja"`
      to `create_speech()` or `--language ja` to the CLI for multilingual
      checkpoints. Single-language checkpoints use their own default.
    - Older Phonon GGUFs without the template pass text through unchanged.
      Reconvert the backbone to enable automatic spacing, or use
      `raw_prompt=True` to bypass the template for prepared text.
    - Native Phonon and Pocket TTS now recognize CJK, Devanagari and Arabic
      sentence endings when splitting long inputs. Standard Pocket TTS
      continues to select its language from the weights.

- KV offloading, model inspection and pooling

    - On Linux and macOS, `Llama(kv_offload_dir=...)` can store sparse
      attention layers' K/V data in a temporary memory-mapped file on
      supported models. This experimental option is disabled by default.
      The directory survives pickling. Internal MTP heads inherit it,
      while external draft models and MTP sidecars use their own defaults.
    - [`Llama.n_layer_offload()`](docs/wiki/core/Llama.md#model-inspection),
      `LlamaModel.n_layer_offload()` and `llama_model_n_layer_offload()` count
      weight layers for device placement. The count includes NextN layers
      and excludes extra KV slots that reuse weights. It stays the same
      on CPU-only runs.
    - `LLAMA_MAX_POOL_SPANS` exposes the native pooling limit of 64.
      Use [`n_spans_max()`](docs/wiki/modules/LlamaBatch.md#submission-and-outputs)
      for the active limit per microbatch. Decision heads can accept up
      to 1,024 spans.

- Server requests and native timing

    - Both `/v1/completions` and `/v1/chat/completions` now accept
      [`penalty_last_n`](docs/server.md#repetition-history) in the request body.
      The default is 64 tokens. Use `0` to disable repetition, frequency and
      presence penalties or `-1` for the full per-sequence context.
    - Request validation errors now return HTTP 422 with the invalid field
      when available. Chat responses without a `refusal` field also pass
      validation. Both cases previously triggered HTTP 500.
    - `no_perf=True` now disables native sampler timing in `sample()`,
      `generate()` and backend draft sampler chains. The Python default
      remains `False`. Token counts and [speculative decoding statistics](docs/wiki/modules/LlamaSpeculative.md#runtime-statistics)
      remain available with timing disabled.

- **Breaking changes in 0.4.12** — Native ABI and removed options

    - If you build your own native libraries, rebuild them against the bundled
      llama.cpp revision. Adding `kv_offload_dir` changed the layout of
      `llama_context_params` on all platforms, including Windows.
    - `Llama()` now raises `TypeError` for `use_mmap`, `use_mlock` and
      `use_direct_io`, even when set to `False`. Omit these flags for automatic
      loading or select a [`load_mode`](docs/wiki/core/Llama.md#model-load-modes).
    - Remove `last_n_tokens_size` and `mul_mat_q` from `Llama()` calls. Both
      keywords now raise `TypeError`. Set `penalty_last_n` on `sample()`,
      `generate()`, `create_completion()` or `create_chat_completion()` to
      control repetition history.
      The backend selects matrix multiplication kernels automatically.
    - Remove `--last_n_tokens_size` and `--mul_mat_q` from server launch
      commands and the corresponding keys from
      [model configuration files](docs/server.md#model-loading-mode).
    - When restoring older pickles, `Llama` converts legacy loading flags
      to `load_mode` unless an explicit mode is already present. It discards
      obsolete `last_n_tokens_size` and `mul_mat_q` values.
    - Omit `verbose` from the [`LlamaGrammar` factories](docs/wiki/modules/LlamaGrammar.md#constructor)
      `from_string()`, `from_file()` and `from_json_schema()`. Passing it by
      keyword or in its former positional slot now raises `TypeError`.
      `Llama(verbose=...)` still controls model logging.

- Speculative decoding and server configuration

    - **Breaking change in 0.4.12** — Removed `LlamaDraftModel` and the legacy
      callback path in `Llama.generate()`. Passing `draft_model` to `Llama()`
      now raises `TypeError`, even if the value is `None`. Omit the keyword
      to disable drafting. Use `speculative=SpecConfig(...)` for built-in
      strategies or `speculative=engine` for a custom `LlamaSpecEngine`.
      [Migration guide](docs/wiki/modules/LlamaSpeculative.md#migrating-to-0412)
    - New pickles preserve `SpecConfig` and omit the old callback field.
      Older pickles with `draft_model=None` still load. If a pickle contains
      a callback, recreate the model with the new interface and save it again.
    - With `logits_all=True` or `embeddings=True`, speculative decoding now
      reserves output space for every token in a batch. This prevents short
      draft limits from leaving too little room for prompt evaluation.
      Other configurations keep the smaller draft-based limits.
    - When target and draft models run on different GPUs, DFlash can now
      gather feature rows on the target device and transfer only the
      requested rows on supported backends.
    - **Server upgrade.** Replace `--draft_model prompt-lookup-decoding` with
      `--draft_model ngram-map-k`. The server now uses `SpecConfig` with a
      three-token lookup key. `--draft_model_num_pred_tokens` still defaults
      to 10 and must be at least 1.
      [Server configuration](docs/wiki/modules/LlamaSpeculative.md#server-configuration)

- README, Wiki and server documentation

    - Updated the [README](README.md) and [sampling reference](docs/wiki/core/Llama.md#sampling-parameters-and-precedence)
      with chat options, assistant prefill and adapter cache behavior.
      The control vector example now shows how to pad skipped layers.
    - Clarified how [native timing](docs/wiki/core/Llama.md#native-performance-timing)
      differs from logging and how backend draft samplers inherit the
      target context's `no_perf` setting.
    - Updated the README and Wiki examples to use `speculative=` and removed
      obsolete callback parameters from the API reference. The Wiki now opens
      with engine selection and setup. The [interface reference](docs/wiki/modules/LlamaSpeculative.md#data-classes-and-interfaces)
      and [Deprecated APIs](docs/wiki/modules/LlamaSpeculative.md#deprecated-apis)
      sections follow the examples and tuning advice.
    - Clarified external MTP compatibility, Gemma 4 Assistant multimodal
      support, DFlash and DFlash2 proposal limits, and DSpark confidence
      filtering. Updated the Inkling 2 Mini benchmark references.
    - Aligned the n-gram examples and benchmark help. Only K4V uses
      `--ngram-min-hits` to decide when to vote. `--ngram-max-entries`
      limits stored positions in K mode and continuations in K4V mode.

- MTMD batch transfer and Muse Glimmer

    - Native MTMD can now transfer media embeddings directly to
      `llama_batch_ext` without a host round trip on supported backends.
      Standard multimodal chat uses this path automatically with the updated
      native libraries. MTP keeps its existing embedding and position callback.
    - Use `mtmd_batch_clear()` to reuse a batch and `mtmd_batch_transfer_output()`
      to append encoded rows with their positions. `mtmd_helper_decode_batch_chunk()`
      can report each decoded range through `mtmd_helper_post_decode_range_callback`.
    - `llama_batch_ext_add_embd_tensor()` copies contiguous F32 tensor rows
      on Windows, Linux and macOS. Callers set positions separately.
    - Muse Glimmer video frame sampling now matches Transformers, including
      single-frame inputs. The vision encoder now uses BF16 accumulation
      for matrix multiplication.

[Compare changes since 0.4.11](https://github.com/JamePeng/llama-cpp-python/compare/6c8a1269034b8da32448e483901d8c47f5ac9be5...b82deb1f012053290878c777acca08242a615337)

## [0.4.11] Muse Glimmer 1.5 and Wuffs in MTMD, Qwen4 Speculative Decoding Fixes, and Native API Alignment

- MTMD image, video and audio processing

    - **Muse Glimmer 1.5 vision and video.** Native MTMD now supports
      images and videos with a matching Glimmer 1.5 projector. Python exposes
      `MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER` (4). MTMD wraps the video once
      and timestamps each frame pair using its first frame.
    - MTMD now uses [Wuffs](https://github.com/ggml-org/llama.cpp/commit/442cadfdc8172caac4c84efef515c4bccd912d40)
      in place of `stb_image` for image metadata and RGB decoding. Direct input
      supports JPEG, PNG, GIF, BMP, TGA and binary PPM/PGM. Convert PSD or HDR
      to PNG or JPEG first. Default chat still uses Pillow, and direct WebP
      input uses the video decoder for one frame.
      [Image input paths](docs/wiki/modules/LlamaMultimodal.md#image-inputs)
    - On Windows, MTMD now writes video buffers to FFmpeg in 16 MiB chunks.
      This fixes a single-write failure for videos of 4 GiB or larger.
      Python chat still loads the full video into memory.
    - Pass `video_no_pixel_aspect=True` to use stored frame dimensions or
      `audio_resample_sinc=True` for windowed sinc resampling in `tokenize()`
      and `tokenize_parts()`. These overrides apply to one request. The chat
      cache distinguishes both settings.
    - Chat and `tokenize()` now report mismatched media marker and bitmap
      counts before native tokenization. In `tokenize_parts()`, markers in
      text remain literal. Preprocessing errors now suggest checking for
      short audio or invalid frames. Projector load errors point to the
      native log for settings such as image tile limits.
    - Python now matches the native video metadata and media initialization
      layouts introduced in llama.cpp `e43fe3ba5`. This prevents writes past
      Python buffers. If you build native libraries locally, rebuild them
      from the matching vendor revision.
    - When Qwen3-TTS rejects input with code 1, `create_speech()` now
      suggests checks based on the arguments you supplied. Use a lowercase
      language code such as `en` or `zh`. For `speaker_reference`, check the
      audio format and duration. The speaker encoder needs at least 5 mel frames.
    - The low-level MTMD bindings now identify Reverb audio pipelines as
      `MTMD_GEN_AUDIO_TYPE_REVERB` (15). High-level `create_speech()` support
      for Reverb is still pending.

- SystemOne decision models

    - `Llama.create_decision()` supports text and JSON questions with NVIDIA
      Nemotron 3.5 Decision 8B through the `nvidia-nemotron-decision` adapter.
      [Input and batch requirements](examples/decision_examples/README.md#nemotron-decision)
    - LFM3-D1 and LFM3-D1-Omni use stored frame dimensions and skip video
      soundtracks. Omni also uses sinc resampling for separate audio inputs,
      including spoken instructions. Other decision models keep their defaults.

- Pooling and decision span limits

    - Query `Llama.n_spans_max()`, `LlamaContext.n_spans_max()` or
      `llama_n_spans_max(ctx)` for the span limit per physical microbatch.
      The current limit is 64 with MEAN, CLS or LAST embedding pooling
      and 1,024 otherwise.
    - `LlamaBatchExt` counts distinct nonzero span IDs in the submitted range.
      Decision heads that assign spans to questions and options count each
      separately. Oversized requests raise `ValueError` before inference.
      [Batch limits](docs/wiki/modules/LlamaBatch.md#submission-and-outputs)

- MTP and DFlash speculative decoding

    - MTP now uses `n_embd_nextn()` to size hidden state rows on both host
      and device. This prevents buffer overruns on Qwen4-35B-A3B, where
      each state contains 8,192 floats and `n_embd_out()` reports 2,048.
      Python checks draft and target widths before creating the draft
      context and rejects out-of-range device transfers.
      [NextN state handling](docs/wiki/modules/LlamaSpeculative.md#lower-level-embedding-processing)
    - DFlash2 now reads `dflash.target_feature_tap` from the draft GGUF.
      Qwen4 drafts that specify `attn_input` receive the target model's
      attention inputs on both host and device transfer paths. Older drafts
      without this key keep the `layer_input` default. Initialization fails
      if the target cannot provide the requested inputs.
    - Older draft GGUFs can lack M-RoPE sections. Python now reads the draft
      RoPE type after llama.cpp creates the context and supplies missing
      sections. This fixes position dimension errors during both host and
      device feature transfer.

- CJK detokenization performance

    Python now passes single tokens by reference and uses a 128-byte buffer
    for short outputs. This reduced single-token detokenization latency by
    **28.8–30.4%** in the CJK benchmark.

    | Language | Single token (µs) | Reduction | Full sentence (µs) | Reduction |
    | --- | ---: | ---: | ---: | ---: |
    | Chinese | 1.886 → 1.312 | **30.4%** | 3.876 → 3.630 | 6.3% |
    | Japanese | 1.845 → 1.304 | **29.3%** | 4.119 → 3.899 | 5.3% |
    | Korean | 1.759 → 1.253 | **28.8%** | 5.349 → 4.991 | 6.7% |

    Values show median time per call before and after the change
    (`7c8b364` → `beb383d`) over 16 alternating rounds on one i7-12700KF
    core with Python 3.14.7, the same `aa16847` DLL and the Llama SPM vocabulary.
    All 701 samples produced identical bytes without retries. Results varied
    at 1,024 and 4,096 tokens.

- Model loading and inspection

    - `no_alloc=True` selects `LLAMA_LOAD_MODE_NONE` to avoid a native
      assertion when memory mapping is selected automatically or explicitly.
      Serialized settings retain the effective load mode.
    - `Llama.n_layer_swa()`, `LlamaModel.n_layer_swa()` and
      `llama_model_n_layer_swa()` report how many layers use sliding-window
      attention. `Llama.n_swa()` reports the window size in tokens. For example,
      Gemma4-E4B uses a 512-token window in 35 of its 42 layers.
      [Model inspection](docs/wiki/core/Llama.md#model-inspection)
    - `Llama.state_seq_compat_id()`, `LlamaContext.state_seq_compat_id()` and
      `llama_state_seq_compat_id(ctx)` return a 64-bit ID for the sequence
      state layout and RoPE settings. The ID is independent of token history.
      Before reusing a sequence, also check that model weights and adapters match.
    - `Llama.uses_kv_rows()`, `LlamaContext.uses_kv_rows()` and
      `llama_uses_kv_rows(ctx)` report whether the context is using fused
      KV rows. The binding covers Windows, Linux and macOS.
    - `llama_get_memory_available()` reports host RAM available without
      swapping. `llama_model_lazy_size(model)` reports the size of host
      weights read on demand. Both return bytes.
    - `llama_model_moe_cache_borrow_n_tokens(model, dev)` reports the
      microbatch token limit for borrowing a device's compute buffer.
      `llama_get_moe_cache_borrow_size(ctx, dev)` reports the bytes borrowed
      for cached experts, or the planned amount with `no_alloc=True`.
      `llama_get_compute_shareable(ctx)` checks whether a context can share
      compute buffers with a compatible paired context.
    - `llama_test_get_moe_cache_borrow_info(ctx, dev)` reports how many MoE
      cache layers a device keeps in its compute buffer, the largest
      microbatch that preserves them and how often they have been filled.

- Quantization

    - `GGMLType`, `GGMLFType` and `llama_ftype` now recognize `PTQ1_0`
      ternary quantization.
    - `llama_model_quantize_params` now includes `dkl_probes`, matching the
      native ABI and preventing writes past the Python buffer when retrieving
      default parameters. Pass an array of `llama_model_probe_data` entries
      to use measured delta-KL scores when targeting a file size or bits per
      weight. End the array with a null name.
    - `llama_quant_get_fallback_type(tensor, type)` returns the GGML type
      the quantizer would use for the tensor's shape.

- GGML bindings and RPC compatibility

    - Python now covers all 139 public functions in `ggml-alloc.h` and
      `ggml-backend.h`. The bindings support sizing and reserving buffers,
      sharing them across allocators and schedulers, intercepting weight
      copies, creating meta devices and comparing graphs across backends.
    - The `ggml_context` layout now includes `compute_type`. Use
      `ggml_get_compute_type()` and `ggml_set_compute_type()` to inspect or
      select F32 (default) or BF16 results for `MUL_MAT` and `MUL_MAT_ID`.
      Use `ggml_set_type()` to override one result before allocation.
      BF16 requires backend support.
    - RPC preflight now checks for protocol `12.0.0`. Upgrade v11 servers
      alongside the client to avoid a protocol mismatch.

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20261219

More information see: https://github.com/JamePeng/llama-cpp-python/compare/c5a76e9b180e520384b25ffda1740a043b91cee8...8cc15ac30dfb0d199337f7db4c0bfb9bcf55ff30


## [0.4.10-Milestone] Day-one Qwen4 multimodal chat and SystemOne decisions

Python gained Qwen4-35B-A3B support on December 4, 2026, the day the weights
were released. Run local image and video chat with the new Streamlit example,
or use `Llama.create_decision()` to score structured questions with one of
17 SystemOne heads. [Launch Qwen4 chat](examples/qwen4_mtmd_chat/README.md) · [Try a decision model](examples/decision_examples/README.md)

**Upgrade note.** Applications that build decision batches directly must migrate
to explicit pooling spans and attention scopes. [Batch migration](#migrating-decision-batches)

### Measured performance

| Workload | Result | Configuration and timing |
| --- | --- | --- |
| Qwen4 short-text generation | **86.68 tok/s** after the first token (Q8_0 target, PLE and MTP draft) | 10 CPU expert layers, expert cache off, one GPU MTP proposal per step. Mean time to first token was **0.52 s** across six 72-token completions. [Text benchmark](examples/vision_qwen4/README.md#cpu-moe-placement-for-short-text-generation) |
| Qwen4 first image request | **5.089 s** for 72 output tokens (Q8_0 target and PLE, BF16 projector) | 9 CPU expert layers, ordinary decoding. At the same placement, one MTP proposal per step took **5.616 s**. [Image benchmark](examples/vision_qwen4/README.md#rtx-5090-image-benchmark) |
| Lev prompt preparation on CPU | **14.8% less time** | Sorting shared state once cut median preparation time from **204.63 ms to 174.42 ms**. All 16 prompts produced identical token IDs. |

For a smaller target, we recommend starting around six bits (`Q6_K`) when
answer quality is a priority. NVFP4 may decode faster on GPUs with optimized
FP4 kernels. This benchmark did not measure speed or quality for either alternative.

Both Qwen4 benchmarks used a 1,024-token context and a 32 GB
RTX 5090. Image latency is the median of three fresh processes on revision
`a274a3948`, from projector initialization through prefill and generation,
after target loading. The Lev test used 180 records and eight questions,
with seven runs per implementation timed through tokenization.

### Qwen4 multimodal chat

- **Split GGUF loading.** Pass the Q8_0 target to `model_path`, its n-gram embedding table (PLE) to `model_shards`, and the BF16 vision projector to `mmproj_path`. For external MTP, set `SpecConfig.draft_model_path` to the matching Q8_0 draft. [Conversion flags and CLI example](examples/vision_qwen4/README.md#prepare-the-weights)
- **Multi-turn video.** With video-enabled MTMD and FFmpeg, the English Streamlit app accepts MP4 and WebM clips and answers follow-up questions about their frames. It also remuxes self-contained M4S videos or an initialization segment and ordered media fragments from one track. [Setup, screenshot and video prerequisites](examples/qwen4_mtmd_chat/README.md)
- **Per-reply reasoning.** The thinking switch sets `enable_thinking` in the Qwen4 template. It opens `<think>` at the default `high` effort or prefills `<think></think>` at `off`. Use `reasoning_budget` for thinking tokens and `max_tokens` for the whole reply. [Generation settings](examples/qwen4_mtmd_chat/README.md#generation-settings)
- **External MTP fix.** The draft context now uses `n_rs_seq=0`, matching llama.cpp. This fixes a `GGML_ASSERT(buffer)` abort when Qwen4’s non-recurrent draft inherited the target micro-batch. Inherited `draft_n_ubatch` values of **128 and 512** both completed generation and accepted 20 of 22 proposals.

### SystemOne decision models

`Llama.create_decision(state, questions)` selects the head from GGUF metadata
and returns answers by question ID. Use `choice` for a selected option and its
probabilities, `score` for a numeric rating over ordered criteria, and `noul`
for the probability that an instruction holds. Usage counts evaluated input
tokens and reports zero output tokens.

The 17 heads include Laya, Lev, Kev, Bespoke Nimble and OpenJev. With a
matching projector, Clef Omni scores all questions in one pass over images
and audio. LFM3 D1 accepts video frames, and its Omni variant also accepts
spoken instructions. [Supported heads and inputs](examples/decision_examples/README.md)

### Migrating decision batches

| Previous `LlamaBatchExt` argument | Replacement | How to migrate |
| --- | --- | --- |
| `decision_order` / `decision_orders` | `pool_span` / `pool_spans` | Give each question or option span a positive ID. Assign its role with `batch.set_pool_span_type(span_id, role)`. Read `ctx.get_embeddings_pool_span(span_id)` and copy the result before the next evaluation. |
| `decision_group` / `decision_groups` | `attn_scope` / `attn_scopes` | Use scope zero for shared state and positive scopes to isolate packed questions on contexts without memory. |

The `llama_decision_order` enum and the `llama_batch_ext_set_decision_order`
and `llama_batch_ext_set_decision_group` bindings were removed. Decode raises
`ValueError` if the submitted range exceeds `n_batch`. Non-causal ranges and
ranges containing pooling spans must also fit in `n_ubatch`. [Batch API guide](docs/wiki/modules/LlamaBatch.md)

### Runtime and bindings

- **Native backend.** Bundles llama.cpp 1.1.1 and GGML 1.2.0 at `e339c7d31`. The converter recognizes dense and MoE Qwen4 checkpoints and can read vocabulary files from `tokenizer-compat/`. The native chat parser supports Qwen4 tool messages and compact reasoning tags during assistant continuation. [Qwen release announcement](https://github.com/QwenLM/Qwen4#news) · [Upstream Qwen4 support](https://github.com/ggml-org/llama.cpp/pull/33626)
- **Batch allocation.** Using iterators for defaults avoids three temporary lists during bulk token or embedding insertion. For 2,048 entries on 64-bit CPython, that saves **48 KiB** of reference storage when all three defaults apply. Tokenization also avoids a second list copy.
- **Video tokenization.** MTMD `tokenize()` and `tokenize_parts()` accept video bytes with `allow_video=True`. Set `video_no_soundtrack=True` for frames only. [Multimodal API](docs/wiki/modules/LlamaMultimodal.md)
- **Compatibility fixes.** RPC preflight recognizes protocol `11.0.0`. Python preserves an explicit `seed=0` and restores `embeddings` and `n_keep` when unpickling a model. The native sampler chain honors `use_infill` and the configured sampler order.

### Since the 0.4.0 milestone

- **Qwen4-35B-A3B day-one support.** The 0.4.10 Streamlit example supports multi-turn image and video chat with per-reply thinking controls. Upload MP4 or WebM clips directly. For M4S, the app remuxes a self-contained file or a matching initialization segment and ordered media fragments into MP4. [Run the chat](examples/qwen4_mtmd_chat/README.md)
- **Inkling 2 Mini text and image inference.** Version 0.4.9 brought the target GGUF, BF16 vision projector and both optional Q8_0 drafts together in Python. On an RTX 5090, one text completion and two image requests ran **1.61× faster with DFlash2** and **1.48× faster with DSpark** than ordinary decoding. All three modes returned identical text on those inputs. [Setup and benchmark](docs/wiki/examples/vision/vision-inkling2.md)
- **SystemOne decision models.** Version 0.4.10 introduced `Llama.create_decision()` for **17 decision heads**. Use `choice` to select an option, `score` to rate ordered criteria, or `noul` to estimate whether an instruction holds. OpenJev can score images, Clef Omni combines images and audio, and LFM3 D1 accepts video frames. [Model and input support](examples/decision_examples/README.md)
- **Multimodal and speculative inference.** Python gained multimodal embeddings, reference-audio voice cloning, YuE2 stereo song generation and MTP image chat. In 0.4.10, Qwen4’s external MTP draft can inherit the target micro-batch. The Q8_0 short-text benchmark reached **86.68 tok/s after the first token** on a 32 GB RTX 5090.
- **Runtime and migration.** Text generation, embeddings and speculative decoding moved to extended batches. Prefix reuse and checkpoint restoration became more efficient, and callers gained remote device selection over RPC. With llama.cpp 1.1.1 and GGML 1.2.0 in 0.4.10, direct decision-batch callers now assign explicit pooling spans and attention scopes. [Migration guide](#migrating-decision-batches)

[Full comparison since 0.4.9](https://github.com/JamePeng/llama-cpp-python/compare/eee0c2e7c3de0a450190236ddf83b37bfca11d38...03d19990fc556f95a08c9315c61488ee66aac99a)

## [0.4.9] Inkling 2 Mini Image Chat with DFlash2 or DSpark and Python Inference Migration to `llama_batch_ext`

- Inkling 2 Mini image chat with DFlash2 and DSpark

    - Chat with images using the Inkling 2 Mini target GGUF and its vision
    projector. To enable speculative decoding, load the matching DFlash2 or
    DSpark draft GGUF. [Model downloads](https://huggingface.co/JamePeng2023/Inkling-2-Mini-GGUF)
    - On a single RTX 5090, the same text completion and two image requests
    finished in **1.726 s with DFlash2 (1.61×)** and **1.885 s with DSpark
    (1.48×)**, down from **2.782 s** with speculation off. All three modes
    returned identical text. End-to-end throughput rose from **71.9 tok/s** to
    **115.9 tok/s** with DFlash2 and **106.1 tok/s** with DSpark.
    [Runnable example and benchmark details](docs/wiki/examples/vision/vision-inkling2.md)

- Python inference now uses `llama_batch_ext`

    - Text generation, embeddings, MTP, and DFlash now submit extended batches.
    The low-level examples use the same API. Custom speculative engines can
    continue using the existing batch processing hook.
    - Prefill can retry a smaller range of tokens. Speculative verification keeps
    each draft block in one batch so the target verifies the block together.
    - Non-causal decode raises `ValueError` before inference if the submitted entry
    count exceeds `n_ubatch`. For extended batches, only the selected range counts.
    - `LlamaBatchExt` accepts decision groups and decision order per entry, including
    bulk insertions. On contexts with memory, encoding or decoding a range that
    contains a nonzero `decision_group` raises `ValueError`. Ranges containing
    only group zero remain valid.
    - Device embedding rows can carry a host hidden state or reference a NextN
    state row on the device. The Wiki documents host state widths for MTP,
    LiliCorr, and Inkling 2 DSpark drafts with an RNN Markov head.
    [Batch API and examples](docs/wiki/modules/LlamaBatch.md)
    - The runtime checks that recurrent rollback fits in the microbatch and limits
    the snapshots it reserves automatically for both target and draft models.

- Other changes
    - GGML scaled matrix multiplication and native enums
        - Bind `ggml_needs_scale`, `ggml_mul_mat_ext`, and `ggml_mul_mat_id_ext`
        for dense and expert matrix multiplication with FP8 E4M3 and NVFP4
        weights. All three bindings are optional so older GGML builds still load.
        - Expose 38 GGML and GGUF enum members covering pooling, interpolation,
        sort order, thread priority, backend split axes, and GGUF metadata types.
        Add the ZONOS3 and RAON pre-tokenizer types.

    - Native bindings and RPC diagnostics
        - Bind `ggml_sigmoid_back` and gated delta net replay. Expose the backend
        device capability `fast_async_host_input`.
        - Set or clear Flash Attention sinks and indexed bias with
        `ggml_flash_attn_ext_set_sinks` and `ggml_flash_attn_ext_set_bias`
        on GGML builds that export them. Supply an F32 bias table with I32
        indices, or pass `None` for both to clear it. The deprecated indexed
        bias helpers remain available.
        - Align `llama_model_quantize_params` and the `llama_quant_free` signature
        with the vendor headers.
        - Report the client protocol as `10.0.2` in RPC handshake errors.

    - Streamline the Python runtime tests by removing standalone checks for
    unused low-level GGML operations and token embedding row lookups. Group
    MoE cache share validation and settings restoration in one test.

- Wiki updates
    - Clarify when BOS can serve as a classification token after removal of the
    CLS accessor. Document Flash Attention bias requirements and the llama-ext
    memory queries that need a C++ bridge. [Bindings reference](docs/wiki/modules/LlamaCppBindings.md)
    - Show the MiniCPM-OCR 1.0 message order with the generic MTMD handler.
    Send the image first, followed by the literal prompt `Text Recognition:`.
    [Multimodal guide](docs/wiki/modules/LlamaMultimodal.md)
    - Explain how MTMD pads Qwen3-Omni audio embeddings to the deepstack vision
    row width before decoding. [MTMD bindings](docs/wiki/modules/MTMDCppBindings.md)
    - Correct the `reset_logging` import to `llama_cpp._logger` and clarify
    that `clear_log_filters()` also clears the default filters. [Logging guide](docs/wiki/modules/Logger.md)

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20261201

More information see: https://github.com/JamePeng/llama-cpp-python/compare/ef94af52be6d1d9ab22a5905eec1aec9d411de30...bcda7a8d01d81ba2b091ad37d4d00753075757e6


## [0.4.8] Expanded TTS and Voice Cloning, YuE2 Stereo Song Generation, and llama.cpp 1.0 API Alignment

- fix(mtmd): align duplex capability reporting and audio model IDs
    - Expose `mtmd_helper_cap.audio_duplex` for models that can listen and speak
      simultaneously. The fallback query reports it for Moshi/Hibiki when
      streaming audio input is available.
    - Add `MOSHI` (11) and shift Kokoro, tiny-voca and VoxCPM2 to IDs 12, 13
      and 14. Use native libraries built from the matching vendor revision:
      the capability struct returned by value grew from 8 to 9 bytes.

- fix(grammar): reject inverted bounds during JSON Schema to GBNF conversion
    - Raise `ValueError` when `minLength` exceeds `maxLength` or `minItems`
      exceeds `maxItems`. The error identifies both fields and their values.

- refactor(mtmd): centralize model binding and media collection
    - Bind chat and TTS handlers to their `Llama` instance through
      `MTMDBaseHandler`. Reject cross-model reuse after initialization and
      release partial TTS state so initialization can be retried with another model.
    - Call custom `_get_media_items()` overrides once per request. Generic ASR
      templates keep markers at their original positions when an override
      filters clips and rewrites URLs, including clips that share a URL.

- feat(mtmd): support Drama 3 reference cloning and Qwen3-ASR language metadata
    - Pass a reference clip and its transcript to the Drama 3 helper and bind
      the native reference-code query.
    - Separate the Qwen3-ASR language prefix from the transcript in complete
      and streaming responses, preserve it in assistant history, and support
      both generations of GGUF templates in the generic handler.

- Bind the GGML sleep operator and align native log levels.

- feat(mtmd): support VoxCPM2 speech synthesis
    - Add 48 kHz mono speech with text-based voice design and optional
      reference audio. Expose native flow noise, guidance, and flow steps.
    - Align the VoxCPM2 model enum and document the low-level generation inputs.

- feat(mtmd): support Kokoro, tiny-voca, and Qwen3-TTS reference cloning
    - Add Kokoro and tiny-voca synthesis with preset voices, speed control, and
      model phoneme templates. Pass `raw_prompt=True` or CLI `--raw-prompt`
      to supply phonemes directly.
    - Pass `speaker_ref_text` or CLI `--speaker-text` for Qwen3-TTS Base
      in-context voice cloning. The helper falls back to the speaker embedding
      when reference codes are unavailable.
    - Align `mtmd_gen_inp.speed` and the audio model enums with the vendor
      headers. Bind bitmap transcripts and grapheme-to-phoneme lookup.

- feat(mtmd): support YuE2 stereo song generation
    - Generate 48 kHz stereo WAV or float32 PCM from style tags and lyrics.
      Expose score planning, CFG, flow steps, and the native generation limit.
    - Align audio generation structures and channel counts, and expose the
      native frame-limit query and GGUF TTS dictionaries.
    - The shared loader introduced for tiny-voca rejected YuE2 projectors that
      omitted the optional Qwen3 reranking head. JamePeng's fix restored
      loading and was merged into the llama.cpp mainline as `53ecea05a`.
      [llama.cpp #32427](https://github.com/ggml-org/llama.cpp/pull/32427)
      · [llama.cpp #32606](https://github.com/ggml-org/llama.cpp/pull/32606)

- feat(tts): support Zonos3 speech synthesis
    - Add non-streaming 44.1 kHz WAV/PCM output with predefined voices or
      reference audio, plus validated speed and loudness conditioning.
    - Render the model's named `tts` template with vendor-compatible text
      normalization packaged in the existing utility module.
    - Preserve other TTS models' delivery defaults; document normalization,
      reference conditioning, and speed/loudness limitations.

- feat(examples): extend the TTS CLI and Streamlit playground
    - Add Zonos3 CLI voice, speed, and loudness options. Extend the existing
      Streamlit demo with Zonos3 and Soprano presets, native voice discovery,
      and model-specific reference and generation controls.
    - Retain serialized model access and reuse; cover busy-request rejection,
      failed initialization cleanup, and unloading in the existing media tests.
    - Use `/path/to/model/...` and `/path/to/reference.wav` placeholders and
      synchronize the README, wiki navigation, model lists, and examples.
    - Make the Streamlit TTS engine's type annotations compatible with Python 3.9.

- feat(mtmd): support custom video decoders in high-level handlers
    - Bind decoder structures and callbacks and accept `video_decoder` through
      `MTMDBaseHandler`; keep callback owners alive through native cleanup.
    - Validate required callbacks, isolate decoder cache identities, and prevent
      reentrant close deadlocks. Retain the built-in FFmpeg decoder by default.
    - Reorganize multimodal wiki guides around base handlers, generic loading,
      practical media examples, custom decoders, and legacy handler guidance.

- fix(speculative): align DFlash-family routing with the native refactor
    - Add explicit DFlash2/LiliCorr types and align shifted n-gram enum IDs.
    - Bind the native DFlash variant query and route generic DFlash to the
      loader-selected head, including DSpark.
    - Reject explicit type/head mismatches before creating draft contexts;
      preserve variant-specific lattice, confidence, and device-feature paths.

- fix(sampling): honor request options and native sampler mode precedence
    - Apply dynamic temperature and activate Adaptive-P when configured.
    - Keep zero history disabled and resolve both repetition and DRY `-1`
      windows against the initialized per-sequence context capacity.
    - Use plain temperature plus Mirostat without ordinary filters/penalties;
      retain Python callbacks and generation constraints.
    - Document the five-argument penalties API, DRY breaker limits, and native
      1.0 migration in the README and wiki.

- feat(bindings): align with the llama.cpp 1.0 native API
    - Remove bindings for pruned exports and migrate internal callers to the
      current model, vocabulary, state, and session APIs.
    - Remove the managed `LlamaModel.token_cls()` accessor; use `token_bos()`
      explicitly for models that use BOS as their classification token.
    - Bind the promoted NextN/speculative APIs through their C exports and
      rename the state-source API to `llama_set_ctx_state_src`.
    - Remove `defrag_thold`, synchronize GGML operation IDs after pruning, and
      replace `GGML_PREC_DEFAULT` with `GGML_PREC_UNDEFINED`.
    - Align RPC preflight with protocol 10 and reject incompatible protocol 9
      servers. Use matching rebuilt native libraries and RPC servers.
    - Update API migration guidance and retain focused native ABI smoke checks.

- fix(vocab): complete vocabulary enum alignment and overflow handling
    - Add PLAMO3, SOPRANO, and TEKKEN_NUM3 enum values from the vendor headers.
    - Treat the native INT32_MIN tokenization result as overflow instead of a
      retry allocation size; clarify writable output buffers and special-token flags.
    - Cover Unicode and embedded-NUL round trips with writable output buffers.

- fix(mtmd): align video/audio layouts, media queries, and position types
    - Align video parameter and nested option layouts, add TTS input `speed`
      and `loudness` fields, and bind the Zonos3 generation type.
    - Expose model-independent media metadata probing for type, dimensions,
      source sample rate, duration, and video frame count without frame decoding.
    - Map native invalid-input code `2` to `ValueError`, preserving cancellation
      handling, temporary-resource cleanup, and retry after failure.
    - Add SENSENOVA_U1 and CANVAS position types and correct the COUNT sentinel.
    - Keep focused context/audio ABI and behavioral regressions instead of
      exhaustive API catalogs; document intentional C++ bridge limits.
    - Advance vendor from `2a4daf0e0` to `29b52d398`. Rebuild native libraries
      from the matching revision for the changed APIs and structure layouts.

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20261122

More information see: https://github.com/JamePeng/llama-cpp-python/compare/c7c7055661f87c21602d81b386747c2321f6cca5...73926526d943728d33c9c932d112af956f8327b5


## [0.4.7] MTP Device States, Extra GGUF Shards, and Native API Alignment

- feat(speculative): add NextN device hidden-state transfer for non-shared MTP
    - Submit catch-up states as borrowed device rows while copying only the
      pending hidden row to host memory; preserve acceptance and rollback state.
    - Retain host capture for shared-KV assistants, chained heads, and unsupported
      native backends. Set `LLAMA_MTP_DEV=0` to force the host path.
    - Expose `draft_n_ubatch` to configure the draft's physical micro-batch size.

- feat(model): load additional GGUF shards and external PLE tables
    - Add `Llama(model_shards=...)` and `SpecConfig.draft_model_shards` for
      additional compatible model files, keeping the main model first.
    - Validate and deduplicate paths, preserve UTF-8 filenames, and retain extra
      shard settings through constructor serialization.

- fix(bindings): align llama-ext exports and native context layouts
    - Add optional NextN device-state, architecture-capability, and decision-label
      bindings, with verified MSVC, Mach-O, and ELF symbol aliases.
    - Correct the quantization enum return type and include native API comments.
    - Align context parameters with `moe_cache_cpu_share`, expose its validated
      high-level setting, and keep MoE caching disabled for draft contexts.

- fix(rpc): align remote-device preflight with native protocol 9
    - Accept compatible protocol 9 servers instead of rejecting them as a
      version mismatch; retain native major/minor compatibility checks.
    - Check preflight constants against vendor headers and cover fragmented
      handshake responses, incompatible versions, and empty device lists.

- fix(mtmd): align audio inputs and add streaming resampler bindings
    - Match the native audio input `temp` field and use one optional TTS
      temperature setting while preserving model defaults when omitted.
    - Add mono float32 PCM resampler init/process/free bindings, including
      documented output ownership and passthrough aliasing.
    - Recognize Kimi K3.1 image placeholders in multimodal prompts.

- fix(grammar): align JSON Schema conversion and built-in grammars
    - Support numeric `allOf` intersections, reject empty integer ranges, and
      enforce the shared 128-level conversion limit.
    - Correct chess and Japanese rules and synchronize JSON array rules.

- docs/tests/build: prepare the release before native API pruning
    - Document device-state ownership and fallbacks, shard loading, draft batch
      configuration, staging APIs, and Gemma4 assistant multimodal prefill.
    - Extend native ABI, device-state, shard-loading, resampler, and grammar
      regression coverage; correct the Metal backend registration check.
    - Pin vendor to `2a4daf0e0`, before `ggml : prune` (`29dbbad2b`) and
      `llama : prune` (`8ca5a8008`). Native distributions must be rebuilt from
      this revision to match the updated context and audio parameter ABIs.

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20261111

More information see: https://github.com/JamePeng/llama-cpp-python/compare/ec56af26d9c224e10983ef8b5f40ee34e941ec11...709e56c1a31bf50492dd639cb6ba344533efe04f


## [0.4.6] Chatterbox & Drama 3 TTS, Faster Speculative Decoding, and Native API Alignment & Fixes

- perf(speculative): reduce Gemma4 shared-KV MTP prefill overhead
    - Use masked target NextN output, skip hidden-state reads for output-free
      batches, and access sparse prefill output by its original batch index.
    - Preserve dense catch-up for non-shared MTP and complete verification rows;
      handle output-free media callbacks without retaining stale buffers.

    Gemma4 E4B BF16 + BF16 Assistant on RTX 5090, full GPU offload:
    `n_ctx=2048`, batch/ubatch=256, draft=2, greedy sampling. Same native DLL,
    four warmed runs per mode in alternating order, 256 generated tokens.

    | 1076-token prompt | Before | After | Change |
    |---|---|---|---|
    | Prefill latency | 142.5 ms | 98.9 ms | -30.6% |
    | Time to first token | 164.2 ms | 120.9 ms | -26.4% |
    | End-to-end throughput | 140.4 tok/s | 145.4 tok/s | +3.6% |

    Both the 1076-token and 44-token prompts retained identical 256-token outputs
    and unchanged draft acceptance. Gains primarily affect prefill; sustained
    generation remained similar, and short-prompt throughput changed by -0.2%.

- feat(speculative): enable DFlash device feature transfer
    - Bind optional device-feature extensions across Windows, Linux, and macOS,
      and add context-bound device row references to `LlamaBatchExt`.
    - Transfer target features through native device buffers on compatible
      DFlash, DFlash2, and DSpark paths while preserving source row indices.
    - Retain host transfer for unsupported configurations, LiliCorr, and replay
      paths. Close draft resources before releasing target feature buffers.

    Host vs. device feature transfer on RTX 5090, full GPU offload:
    `n_ctx=1024`, batch/ubatch=128/64, draft=7, `draft_p_min=0`.
    Each path measured 3 x 256 generated tokens after warmup; DSpark used
    alternating measurement order. Device transfer was confirmed active.

    | Model combination | Host | Device transfer | Gain |
    |---|---|---|---|
    | Qwen3.6-27B + DFlash | 137.6 tok/s | 147.3 tok/s | +7.0% |
    | Qwen3.8-27B + DSpark | 68.9 tok/s | 71.8 tok/s | +4.3% |

    Both combinations produced identical 256-token outputs between host and
    device paths. The target logits for the final row of a fixed input had zero
    difference. Rollback, repeated runs, and retry after interruption passed.

- feat(tts): add Chatterbox and Drama 3 synthesis and predefined Pocket voices
    - Support non-streaming Chatterbox Turbo / Multilingual V3 with reference
      audio or predefined voices, token sampling, and default voice selection.
    - Validate multilingual Chatterbox backbone CFG metadata, paired sequences,
      and unified KV before generation. Preserve explicit `n_seq_max` without
      doubling it, including across repeated requests.
    - Support Drama 3 with helper-managed sampling, speaker tags, and
      model-specific option validation.
    - Allow Pocket TTS voices embedded in compatible weights as an alternative
      to reference audio; reject conflicting reference and voice options.

- fix(mtmd): align audio/video ABI, queries, and capability detection
    - Update audio stream, generation input/info, video, and clip parameter
      layouts; remove obsolete audio layout detection.
    - Add missing audio queries, generation output modes, voice queries, tensor
      reads, reference-state setup, and video configuration/template bindings.
      Synchronize stream progress semantics with the native implementation.
    - Centralize capability detection and reference-audio checks, retaining
      a fallback when the optional capability query is unavailable.
    - Add `video_no_soundtrack`, include it in media cache identity, and align
      Qwen3-VL video formatting and LFM3 visual-boundary normalization.
    - Require writable buffers for chunk serialization to prevent writes into
      immutable Python bytes.
    - These low-level audio stream updates do not add high-level streaming TTS.

- fix(ggml): correct enum and graph ABI and extend tensor APIs
    - Correct shifted operation IDs, add the graph UID field, and separate
      optimizer and graph-build enum classes.
    - Add FP8 E4M3 definitions, precision enums, and batched tensor copy/set/get
      bindings, plus indexed flash attention and rank communication callbacks.
    - Use backend-aligned buffers in native tensor-transfer regressions to
      avoid alignment-related crashes.

- fix(context): enforce single-sequence budgets and safe sampler cleanup
    - Preserve `n_ctx()` as total native capacity and add `n_ctx_seq()` for
      generation, context shifting, and multimodal capacity checks.
    - Reject oversized embedding inputs with `truncate=False` and bound combined
      embedding batches by total KV capacity.
    - For example, `n_ctx=512, n_seq_max=2, kv_unified=False` provides 256 tokens
      per sequence. A 300-token input now fails early instead of reaching
      repeated native KV-slot failures.
    - Synchronize sampler changes and target/draft resets before clearing shared
      KV. Align sampler ownership after native rejection and retain samplers
      through context destruction if detachment fails.
    - Release partially initialized sampler and MTP resources on failure.

- build/docs/tests: update native builds and consolidate regression coverage
    - Update vendored llama.cpp from `74bca3950` to `18ab62a8e`; use matching
      rebuilt native libraries for the updated ABI.
    - Add Windows/Linux CUDA 13.2 wheel build workflows using CUDA 13.2.1 for
      Python 3.10-3.14. Improve macOS arm64 Metal builds and installed-wheel
      checks for Metal and RPC backends.
    - Update README, wiki, and CLI examples for TTS, video soundtrack control,
      device feature transfer, state reuse, and context/sequence capacity.
    - Aggregate ABI, media, runtime, state, and speculative regressions in the
      existing test files, including failure cleanup and interrupted retry.

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20261106

More information see: https://github.com/JamePeng/llama-cpp-python/compare/3fc39b2ebcfbee10a6f64754b333eae2fe1ccc82...486afe5216ea3a4164d6a1d1de8d3675f9a5c93c

## [0.4.5] LiliCorr Speculative Decoding, Soprano TTS & Multimodal Cache Optimization

- feat(mtmd): add audio stream queries and Soprano TTS support
    - Bind audio stream row-count and flush-progress queries as optional int64 APIs.
    - Support non-streaming Soprano WAV/PCM synthesis with model-specific validation.
    - Update documentation, CLI examples, and regression tests.

- feat(speculative): support LiliCorr and align draft token suppression
    - Add LiliCorr block decoding, projected anchor handling, and checkpoint
    recovery. Align MTP/DFlash CPU suppression and candidate probabilities
    with vendor behavior while preserving backend and lattice paths.

    Tested models:
    - Nemotron-3.5-Bolt-74B-A9B-24GB with LiLiCorr
    - Verify native parity, confidence cutoffs, rollback, and interrupted retry.
    Consolidate shared test setup and equivalent input cases.

    Nemotron benchmark on RTX 5090, full GPU offload:
    Greedy, seed=42, ctx=2048, batch/ubatch=256, threads=8;
    LiliCorr draft=7, p_min=0, backend sampling disabled.
    Three prompts, 64-token warmup, 3 x 256-token runs per prompt.

    Ordinary -> LiliCorr:
    - 132.6 -> 198.0 tok/s decoding (1.49x),
    - 129.5 -> 180.1 tok/s including first-token latency (1.39x).
    - Draft acceptance: 33.4–59.1%.
    - Outputs differed between modes.

- docs: document LiliCorr support and efficient test design
    - Document LiliCorr availability since 0.4.4-preview, automatic detection,
    full-block decoding, projected anchor ownership, and checkpoint recovery.
    - Describe target and draft token suppression, probability normalization,
    backend bypasses, and lattice-specific behavior. Add LiliCorr model-test
    configuration and the scope of real-model validation.
    - Establish test-design guidance that accounts for development, maintenance,
    and CI execution time. Prefer aggregated cases, compact shared setup, and
    decoupled tests while preserving meaningful coverage and clear failures.

- perf(mtmd): optimize media checkpoints and stabilize CI regressions
    - Use device-side media checkpoints when no speculative engine or other
    device cache owns the sequence slot.
    - Retain host snapshots for slot conflicts; fall back after a failed device
    export and avoid retrying device storage on the same context.
    - Invalidate stale snapshots when the context or storage mode changes.
    - Replace cross-mode MTP text equality with same-mode cold references,
    hidden-state checks, and target/draft position checks.
    - Add concise comments explaining checkpoint ownership and fallback.

    Performance (before -> after, median of 5 runs, MTP disabled):
                            First-token latency    Full response time
    Qwen3.5, first turn:    141.8 -> 131.3 ms       203.9 -> 192.1 ms
    Gemma4E, first turn:     72.2 ->  70.9 ms      1186.8 -> 1186.4 ms

    - Reduce Qwen3.5 first-token latency by 7.4%.
    - Preserve 100% image-cache hits on turns 2 and 3 for both models.
    - Keep paired outputs identical; Gemma4E retains its existing path.
    - Measure 60 requests with identical models, DLLs, settings, and histories,
    excluding warmups and model loading. TTFT includes reasoning output.

- refactor(mtmd): unify media cache bookkeeping and prompt normalization
    - Use collision-checked negative media IDs and native position counts.
    - Preserve reusable history and media checkpoints across chat turns.
    - Normalize BOS/EOS and Qwen vision boundaries to prevent duplication.
    - Consolidate media regression tests and TTS recovery coverage.

    Performance by turn (T1 / T2 / T3; before -> after):

    Qwen3.5:
    - First-token latency (ms): 127 / 138 / 133 -> 150 / 56 / 57
    - Full response time (ms): 188 / 178 / 239 -> 212 / 148 / 200
    - Decode speed (tok/s):    127 / 103 / 134 -> 126 / 133 / 140
    - Media cache hit rate:    0% / 0% / 0%   -> 0% / 100% / 100%

    Gemma4E:
    - First-token latency (ms): 71 / 72 / 29       -> 77 / 29 / 29
    - Full response time (ms): 1180 / 1365 / 1749 -> 1202 / 1161 / 1085
    - Decode speed (tok/s):    186 / 183 / 185    -> 184 / 185 / 186
    - Media cache hit rate:    0% / 0% / 100%     -> 0% / 100% / 100%

    Avoid repeated image evaluation from turn 2 onward, reducing first-token
    latency by about 60% on Qwen3.5 turns 2-3 and Gemma4E turn 2.

    First-turn latency increases slightly in this run. Output lengths differ,
    so total-time reductions are not solely cache gains. Decode speed excludes
    prefill; first-token latency includes reasoning output. Cache hit rates
    measure media reuse, not overall text/KV cache reuse.

- fix(sampling): honor model suppression and preserve token masks
    - Merge model-specific suppressed token IDs with user logit biases before
    candidate filtering, without modifying the caller's sampling parameters.
    - Remove duplicate application of user biases and preserve the forced
    token's existing score during reasoning-budget forcing, matching vendor
    behavior without overriding suppression or grammar masks.
    - Add native sampler parity checks for candidate IDs, logits, probabilities,
    restored snapshots, cloned samplers, grammar resampling, and backend
    shortcuts. Aggregate equivalent inputs and shared assertions to reduce
    duplicate setup and execution.

- feat(internals): expose model-specific suppressed token IDs
    - Add LlamaModel.suppress_tokens() to copy the native vocabulary's
    suppressed token IDs into a Python list.
    - Validate vocabulary initialization and native list integrity,
    and return an empty list when no tokens are suppressed.

## [0.4.4] Speculative Decoding Optimization, Hybrid State Reliability & Cache Performance

- perf(speculative): skip unused final target checkpoints
    - Skip automatic target-only checkpoints when speculative requests finish,
    since subsequent requests rebuild both target and draft contexts.
    - Preserve ordinary final-prefix checkpoints and verification fallback captures.
    - Add regression tests distinguishing required captures from unused exports.
    - **Qwen3.5-9B-MTP Q8_0 benchmarks on RTX 5090 eliminated about 50 MiB of
    exported state per request and reduced cleanup from 27-28 ms to about
    0.1 ms. End-to-end throughput increased by approximately 8-12% across
    two tested 64-token workloads.**

- fix(speculative): align MTP verification hooks and native rollback
    - Pass the current sampling row and accepted input prefix to callbacks instead
    of exposing the final verification row or future draft tokens.
    - Cap zero-checkpoint verification by the target's native rollback capacity.
    - Reject unsupported rollback configurations before consuming prefill handoffs.
    - Validate checkpoint ownership before native rollback and invalidate captures
    after rollback failures.
    - Avoid copying accepted feature blocks when native suffix truncation suffices.
    - Add regression tests for interrupted continuation, callback alignment,
    checkpoint validity, and rollback failures.

- fix(state): preserve valid prefix reuse with checkpoints disabled
    - Reuse complete hybrid prefixes only when their final sampling output is valid.
    - Refresh callback scores when prefix reuse skips evaluation.
    - Compute the live common prefix once and skip disabled checkpoint searches
    and periodic history preparation.
    - Load only snapshots that improve the live prefix and can be safely restored.
    - Key completion snapshots by decoded token history and bypass automatic
    snapshot caching for active speculative engines.
    - Avoid logits copies for stopping criteria that do not inspect scores.
    - Add regression coverage for exact reuse, append, branch, shorter histories,
    snapshot integration, and zero-checkpoint generation.

- fix(state): restore valid hybrid checkpoints without redundant copies
    - Stop rejecting saved checkpoints solely because the live export size changed.
    - Validate saved payload lengths and borrow immutable bytes during native restore.
    - Replace checkpoints at the same sequence cursor only after capture succeeds.
    - Add regression tests for changed live sizes, malformed payloads, duplicate
    captures, and preservation of checkpoints after capture failures.

- fix(cache): unify prefix matching and reduce trie maintenance overhead
    - Match the longest nonempty common prefix across RAM, disk, and trie caches,
    including divergent histories and requests shorter than cached keys.
    - Preserve first-insertion tie ordering independently of LRU access.
    - Reject unhelpful candidates before loading snapshots and preserve existing
    entries when oversized states are rejected.
    - Use compressed trie edges, bounded candidate heaps, and append shortcuts
    to reduce insertion, eviction, and metadata overhead.
    - Add regression coverage for matching parity, capacity handling, and trie churn.

- docs(wiki): align cache and speculative decoding guides with runtime
    - Fix RAM, disk and trie examples to attach caches with set_cache() and close
    owned resources. Explain that optional snapshot caches are disabled by
    default and work independently of native prefix reuse.
    - Clarify Hybrid reuse and rebuild behavior with ctx_checkpoints=0, MTP native
    rollback requirements, draft fallback checkpoints and verification limits.
    Update Qwen3.5 MTP image support and its projector and context-fit limits
    while retaining the text-only Gemma4 assistant restriction.
    - Explain how quantized weights, backend kernels and batch shapes can change
    greedy output, and describe comparisons that distinguish numerical changes
    from incorrect cache restoration. Link the shared explanation from the
    speculative decoding and troubleshooting guides.
    - Correct the server's AUTO loading default, model-specific vision chat formats
    and JSON examples. Refresh reviewed page dates and related API references.

- docs(benchmarks): document and measure cache reuse and MTP rollback
    - Add trie maintenance and default cache=None throughput benchmarks.
    - Compare baseline and current implementations using alternating requests
    and validate generated tokens against cold references.
    - Report request throughput, decode throughput, first-token latency,
    checkpoint exports, and speculative phase timings.
    - Document matching semantics, hybrid restoration requirements,
    zero-checkpoint behavior, and cross-request speculative reuse limitations.
    - Update regression coverage and local GPU testing instructions.

- test: validate MTP score hooks against matching native batches

- test: consolidate regression coverage and simplify test documentation
    - Aggregate cache queries, prefix boundaries and completion scenarios while
    preserving backend, streaming, failure-recovery and ownership coverage.
    - Share vocabulary/model fixtures, cold references and read-only Hybrid
    snapshots to reduce model loading, repeated inference and score copies.
    - Group zero-checkpoint MTP cases to avoid unnecessary model reloads, retain
    token and embedding rollback checks, and reuse continuation references.
    - Honor GPU offload settings in runtime fixtures and verify successful decode
    retries after failures.
    - Simplify the test README around running tests, model configuration, module
    coverage and benchmark entry points.

- ci(test): pin Python 3.9 jobs to Ubuntu 24.04
    - ubuntu-latest was upgraded to Ubuntu 26.04, where Python 3.9 is no
    longer available. Keep Python 3.9 test jobs on Ubuntu 24.04.

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20261024

More information see: https://github.com/JamePeng/llama-cpp-python/compare/ce261d12b5810fb4c6e695efc85d5e8cf23f0630...b7cc3e17cec3385cdfd8789697985b8c8f4eccfa

## [0.4.3] Multimodal Embeddings, MTP Image Speculation & Extended Batch / Audio Stream APIs

- fix: support causal multimodal embeddings and stable normalization
    - Preserve model attention modes and scalar text positions
    - Reject unsupported chunk-local attention combinations
    - Prevent float32 overflow during Lp normalization
    - Add Qwen3-VL embedding regression coverage
    - Consolidate runtime tests and ensure deterministic resource cleanup

- feat(examples): add `Qwen3-VL embedding` CLI profile
    - Select LAST pooling and wrap instruction, user and assistant prompts
    - Add instruction, GPU offload and image token options
    - Retain EmbeddingGemma 2 as the default profile

- docs: clarify multimodal embedding attention and position contracts
    - Describe model-specific attention modes and pooling requirements
    - Document rejection of unsupported chunk-local attention combinations
    - Distinguish scalar text positions from media position axes

- docs: add Qwen3-VL multimodal embedding usage guide
    - Add CLI examples for text and image embeddings
    - Explain causal attention, LAST pooling and prompt formatting
    - Document normalized output dimensions and joint-decoding limitations

- feat(mtmd/mtp): enable MTMD image chat with MTP speculative decoding
    - Forward media sub-batches with positions and shifted target hidden states
    - Rebuild target and draft state together and handle prefill failures
    - Consolidate coverage for native/device rollback and image request recovery
    - Add a GPU image-chat example with MTP toggle and comparable decode metrics
    - Update documentation and validate with Qwen3.5-9B-MTP and mmproj

- feat(mtmd/mtp): add MTP image chat example with decode benchmarks
    - Support toggling MTP for comparison with ordinary decoding
    - Report configuration, acceptance, rollbacks and decode timing
    - Default to GPU execution with an 8192-token context and 4096-token output limit
    - Update README and guides with usage, metrics and MTMD support boundaries

- fix(speculative): align MTP media handling and DFlash draft filtering
    - **Support MTP embedding inputs with hidden states and media positions**
    - Clean up attention KV after partial device checkpoint restores
    - Replay pinned media prefixes during rollback
    - Apply DFlash/DFlash2 minimum-length checks before per-call truncation
    - Consolidate speculative tests and add real MTP, DFlash and DFlash2 coverage
    - Document decoding behavior and model test configuration

- feat(batch): support separate hidden states in `LlamaBatchExt`
    - Add state and states parameters for token and embedding inputs
    - Render hidden states through `llama_batch_ext_set_embd_state`
    - Validate state presence and widths within submitted ranges
    - Consolidate runtime tests and share MTP model fixtures
    - Update batch documentation and native binding descriptions

- feat(mtmd/embedding): add MTMD-based multimodal embeddings
    - Add `MTMDEmbeddingHandler` and LlamaEmbedding.embed_multimodal() for
    pooled text, image, and audio embeddings without chat templates.
    - Support marker-based prompts and ordered text/media parts. Batch
    compatible media chunks and return owned features with decoder positions.
    - Manage projector and request resources explicitly, validate model and
    media support, and require full inputs to fit one decoder microbatch.
    - Add an embedding example and focused `EmbeddingGemma 2` runtime tests.

- docs(embedding): document MTMD multimodal embedding APIs and workflows

- docs(README): expand README with batch and multimodal embedding guidance

- docs(wiki): document batch APIs and align runtime guidance with current source
    - Add LlamaBatch and LlamaBatchExt usage, native conversion paths,
    range submission, output indexing, and resource ownership
    - Document MoE caching and clarify context output and embedding limits
    - Correct embedding return shapes, pooling examples, normalization,
    and batching memory expectations
    - Clarify logging precedence, verbosity thresholds, and native level mapping
    - Update OpenVINO support, execution modes, device selection, and caching
    - Refresh MTMD handler references and context-specific media markers
    - Replace legacy wiki links and update navigation

- refactor(embedding): share embedding normalization for future multimodal embeddings
    - Extract normalization into a shared utility and reuse it in Llama.embed().
    - Preserve existing normalization modes, bool compatibility, zero-vector
    handling, and raw ranking scores.

- fix(Llama): use output embedding dimensions and respect non-causal microbatch limits
    - Read embeddings using n_embd_out instead of the hidden dimension to avoid
    truncating projected outputs, such as `EmbeddingGemma 2`'s 768-dimensional vectors.
    - Limit non-causal embedding batches to n_ubatch so each input fits in a single
    microbatch, preventing native assertions and preserving full-context attention.

- feat(batch): add `LlamaBatchExt` and harden context resource management
    - Support text, embedding, and paired MTP inputs with explicit batch ranges
    - Route extended batches through llama_process for encoding and decoding
    - Add synchronized graph reservation with dimension validation
    - Retain attached LoRA adapters and guard closed-context operations
    - Complete resource cleanup before reporting errors and prevent double frees
    - Document batch insertion methods, ownership, and lifecycle
    - Consolidate batch and context regression tests in test_runtime

- build: Reuse native libraries during the Python wheel build process to reduce compilation time
    - Build native libraries once per CUDA configuration using Python 3.10.
    - Package wheels in parallel for Python 3.10 through 3.14 without recompiling.
    - Add a shared backend packaging helper with native build manifest validation.
    - Preserve runtime library hashes and synchronize wheel version metadata.
    - Install each wheel and verify package versions and native library loading.
    - Publish only after all Python packaging jobs succeed.
    - **The total build time for GitHub Actions has been reduced from over 3–4 hours to 1.5–2 hours**.

- fix(ci): propagate native CUDA version to wheel packaging
    - Read the backend version from native build job outputs instead of hardcoding it.
    - Keep compilation and packaging versions aligned across all CUDA workflows.
    - Report differing fields and values when native manifest validation fails.

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20261016

- Thanks to (**@KLL535**) for testing feedback of MTMD Embedding: https://github.com/JamePeng/llama-cpp-python/issues/184

More information see: https://github.com/JamePeng/llama-cpp-python/compare/8fe0a5f5514cdbd3fff1c60b3ff21fb0eb7b5059...6c22029fe41885e1875823b96d5b2076e152c7ba

## [0.4.2] RPC Device Selection and Extended Batch / Runtime Bindings

- feat(rpc): support remote device selection in Llama
    - Probe RPC endpoints before native registration and verify protocol and device
    counts. Reuse process-wide registrations to avoid repeatedly allocating
    vendor-owned backend resources.
    - Allow each Llama instance to select remote and local devices explicitly.
    Validate device ordering and tensor splits, reject unsupported row splitting,
    and retain the device pointer array until native model cleanup completes.
    - Cover endpoint validation, registration reuse, device isolation, handshake
    checks, and resource lifetime with RPC tests.

- feat(server): expose local device selection for RPC models
    - Add rpc_local_devices to model settings and pass it to Llama during model
    creation. An empty list allows server users to place model layers only on
    the selected RPC devices.

- feat(bindings): add extended batch API and fix state return types
    - Add llama_batch_ext bindings, llama_embd, llama_process_type, and
    llama_process for token and embedding inputs.
    - Correct session save/load return types to bool and sequence state
    size to size_t. Document batch reuse after invalid input errors.
    - Add regression coverage for token and embedding decode equivalence,
    batch limits.

- feat(ggml): bind multi-tensor buffer allocation APIs
    - Add ctypes bindings for ggml_backend_buft_alloc_buffer_n and
    ggml_backend_buft_get_alloc_size_n, matching the vendor signatures.

- build: enable RPC and clean up wheel build configuration
    - Enable RPC in all CUDA and Metal wheel builds.
    - Limit build parallelism through CMAKE_BUILD_PARALLEL_LEVEL.
    - Remove unused CMake options and the unnecessary Metal cross-compiling flag.
    - Fix the Metal artifact name.

- test(rpc): verify native backend loading across CI platforms
    - Enable RPC in Linux, Windows, and macOS test builds.
    - Verify backend registration, the RPC server entry point, and RPC support.
    - Fail CI when the RPC backend is unavailable.
    - Allow local builds without RPC to skip the native backend test.

- fix(mtmd): align post-decode callback with embedding batch API
    - Add the mtmd_helper_embd_batch structure and pass its pointer to
    mtmd_helper_post_decode_callback instead of llama_batch by value.

    - Document embedding and position layouts and the lifetime of
    borrowed callback data.

- fix(bindings): align quantization and training parameter ABI
    - Add max_buf_size to llama_model_quantize_params and optimizer_type
    to llama_opt_params.
    - Pass llama_opt_params by value to llama_opt_init and update the
    corresponding annotations and documentation.

- fix(ggml): correct optimizer callback return type
    - Return ggml_opt_optimizer_params by value instead of a pointer
    to match the native callback ABI.

- ci: update cache and artifact actions in test workflow
    - Upgrade actions/cache from v5 to v6, actions/upload-artifact from
    v4 to v6, and actions/download-artifact from v5 to v7.
    - Used to eliminate Node.js 20 deprecation warnings.

- docs: present the wiki as active project documentation
    - Update the README to describe docs/wiki as the maintained documentation
    source and link to the published project wiki. Clarify that Discussions
    provide release notes and usage articles alongside the wiki.

- docs(rpc): add setup and multimodal offloading guides
    - Document how to obtain and start a compatible ggml-rpc-server, select
    remote and local model devices, and handle connection failures.
    - Add a wiki guide with text and Qwen3.5 image examples.
    - Update the installation guide, Llama API reference, troubleshooting page, and
    wiki navigation. Clarify that the MTMD projector selects its backend
    independently of the RPC model device list.

- docs(rpc): document remote and multimodal model setup
    - Describe RPC build options, server startup, remote-only device selection,
    and endpoint failure behavior.
    - Add a Qwen3.5 image example using an RPC language model and a matching
    mmproj. Clarify that the projector initializes on the first multimodal
    request and selects its backend independently of rpc_local_devices.

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20261003

- Thanks to (**@alcoftTAO**) for testing feedback of RPC backend: https://github.com/JamePeng/llama-cpp-python/issues/181

More information see: https://github.com/JamePeng/llama-cpp-python/compare/6332d8d4fcd3d4ae0c92974161348d3e8eb1e2c0...6126add06f9c57678a6ce5951c4676d36dc52758

## [0.4.1] MTMD Template Compatibility, Vision/Video Input Improvements, and Expanded GGML Backend Bindings

- feat(mtmd): expand vision chat template media support
    - Recognize **Muse Glimmer**'s <|patch|> marker for image detection in the **generic MTMD handler**
    - Update **Qwen3VLChatHandler** rendering to inject image and video URLs for MTMD processing.
    - Enable **Qwen35ChatHandler** video inputs and handle string or {"url": ...} values.
    - Add regression tests for the supported media input formats.

- feat(ggml): expand backend API bindings
    - Bind device, buffer, tensor, graph, event, and scheduler APIs from ggml-backend.h.
    - Correct the device initializer and buffer base pointer signatures, and document each binding with its C declaration and usage notes.

- fix(mtmd): load and compile the model template for generic chat handlers
    - Preserve unresolved template selection until the first request instead of
    treating the precompiled fallback as an explicit template.
    - Recompile the resolved template before extracting media tags so rendering, placeholder
    normalization, and extra template arguments use the same template.

- fix(mtmd): provide actionable guidance for media evaluation failures
    - Include the native error code, start position, media token count, context size, and batch size.
    - For video requests, suggest reducing frame sampling and image token limits or increasing the context size.
    - Clarify that video options belong on an explicitly constructed chat handler.
    - Add regression tests for video and non-video error messages.

- fix(mtmd): register standard Jinja chat template helpers
    - Expose raise_exception so unsupported inputs return the template's intended error message instead of an undefined-function error.
    - Expose strftime_now for model chat templates that use date formatting.
    - Reuse the existing formatter implementations and add regression tests for both helpers.

- fix(mtmd): align decoder position struct with native ABI
    - Add the missing uint32 z field to restore the 16-byte layout
    - Update type annotations and struct documentation
    - Test field offsets, native struct returns, and array writes

- docs(readme): align feature and build guidance with current behavior
    - Correct CUDA PDL, Metal offload, dynamic backend, and OpenCL build
    guidance against the bundled llama.cpp implementation.
    - Clarify assistant prefill behavior, LoRA request isolation, speculative
    decoding boundaries, and the limits of cross-request state reuse.
    - Update embedding examples to use model-defined pooling and accurately
    describe batching, normalization, output ownership, and generation-state
    cleanup.
    - Use repository-specific server installation commands, document the
    current development test setup, and fix malformed Markdown fences and
    project links.

- docs(wiki): align backend options with bundled llama.cpp
    - Update CUDA documentation to describe PDL as a runtime switch and replace
    obsolete cuBLAS compute variables with GGML_CUDA_CUBLAS_COMPUTE_TYPE.
    - Remove the retired HIP rocWMMA option and correct the current SYCL
    Level Zero and oneDNN variable names.
    - Document dynamic backend dependencies and list the MUSA, KleidiAI,
    WebGPU, and Hexagon build options with their validation boundaries.
    - Clarify that n_gpu_layers=0 disables model-layer offload but does not
    guarantee that all operations avoid an available GPU backend.

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260925

- Thanks to (**@KLL535**) for the bug report and testing feedback: https://github.com/JamePeng/llama-cpp-python/issues/180

More information see: https://github.com/JamePeng/llama-cpp-python/compare/5c83af7dcfed4ffdd6bda791835d92698c90a398...3e99f13c8c3cc236bafbedf3448ec2ef0d7df797

## [0.4.0-Milestone] MTMD Text-to-Speech, Grammar Improvements, and Runtime State Reliability

- feat(tts): add MTMD audio generation for `Qwen3-TTS` and `Pocket TTS`
    - add `MTMDAudioGenerator` with owned WAV and float32 PCM results
    - support speaker reference audio and model-specific language and sampling options
    - expose mmproj Flash Attention configuration independently of the language model
    - validate generated audio and release resources after failures or cancellation
    - add a command-line TTS example, a Streamlit playground, and usage guides

- feat(grammar): support custom roots and lazy grammar triggers
    - expose custom start rules through `LlamaGrammar.from_string()` and `from_file()`
    - retain immutable regex and token-ID trigger settings on reusable grammar definitions
    - forward lazy configuration to native sampling and reject lazy mode without triggers
    - validate grammar inputs and reject sampler operations after closure
    - keep native grammar state owned by each sampling context

- fix(grammar): align JSON Schema conversion and chat object constraints
    - preserve caller-owned schemas while resolving references and escaped JSON Pointers
    - improve empty-schema handling, string and array constraints, integer bounds,
      regex escapes, and additional-property name exclusions
    - reject invalid counts and empty unions or enums before generating GBNF
    - normalize empty `json_object` response schemas to an explicit object schema
    - treat missing, null, and empty tool parameters as objects with no declared properties

- perf(grammar): reuse optional suffixes and character fragments
    - build optional property suffixes in reverse order without repeated recursion
    - cache character ranges and hexadecimal fragments within each schema conversion
    - reduce duplicate rule lookups while preserving grammar output and property ordering
    - optimize schema conversion without changing per-token sampling
    - Local benchmark medians (before -> after):
        - 20 optional properties: 0.297 ms -> 0.146 ms (2.0x)
        - 100 optional properties: 4.889 ms -> 0.646 ms (7.6x)
        - 200 optional properties: 21.689 ms -> 1.339 ms (16.2x)
        - Unicode properties: 2.429 ms -> 1.387 ms (1.8x)
        - Repeated regex patterns: 1.548 ms -> 0.731 ms (2.1x)
        * For 100 optional properties, recursive suffix calls drop from 5,050
        to zero and rule registration calls drop from 5,152 to 301.

- fix(state): preserve owned snapshots and valid sampling outputs
    - save committed token data, score arrays, and last logits alongside native state
    - validate snapshot structure and model/context compatibility before native restoration
    - restore valid sampling output without relying on borrowed native logits buffers
    - reject immediate sampling when a restored snapshot has no valid last output
    - include owned arrays in RAM and trie cache payload accounting
    - clarify that snapshots do not preserve sampler progression or draft-engine state

- fix(cache): align hybrid checkpoint lifetime with native context changes
    - register caches with their owning context through weak references
    - invalidate affected checkpoints after wrapped native memory and state mutations
    - reject stale checkpoint objects before native restore in both host and device modes
    - treat partial-state restoration and attention suffix removal as one operation
    - prune future checkpoints after successful restoration and invalidate affected
      history when native restoration or suffix removal fails
    - invalidate overwritten device slots across registered caches on the same context
    - close registered caches before releasing their native context

- fix(runtime): preserve prompt reuse and coordinate state cleanup
    - evaluate only the new suffix when an extended prompt matches the entire live context
    - require a decode suffix when reusing memory-only hybrid checkpoints
    - update Python token cursors only after successful native rollback
    - reset uncertain state after fatal decode or generation errors
    - avoid saving empty hybrid checkpoints after reset or cancellation

- feat(context): add threadpool management and safe native cancellation
    - expose attachment and detachment of externally owned generation and batch threadpools
    - retain borrowed threadpool and abort callback references for their required lifetime
    - connect `Llama.abort()` to the native abort callback
    - distinguish native decode aborts from fatal errors and reset partially processed state
    - report `finish_reason="abort"` for cancelled completion and chat responses
    - handle `KeyboardInterrupt` inside the generation loop as cancellation, with a
      diagnostic when verbose logging is enabled
    - prevent aborted requests from being stored in the prompt cache

- fix(speculative): align DFlash execution and draft checkpoint ownership
    - pass target-layer features directly through the fused DFlash injection path
    - honor sidecar causal-attention metadata and validate DSpark confidence-head requirements
    - clamp draft lengths to trained block capacity and replay features on device restore
    - add explicit draft-position handling and skip repeated-position image embedding batches
    - reject high-level draft positions inconsistent with target verification
    - reject MTP and DFlash checkpoints from another engine or an obsolete capture
    - preserve valid temporary checkpoints during verification and reset fresh speculative
      text requests with their target context

- fix(multimodal): preserve prefill outputs and recover from partial failures
    - hand completed MTMD prefill to generation without decoding media ledger IDs as text
    - support this handoff for n-gram speculation while rejecting unsupported engines
    - check native sequence removal before changing the Python token ledger
    - validate media capacity and native output positions before committing prefill progress
    - reset uncertain state after partial text or media prefill fails
    - release media resources after preprocessing, submission, tokenization, or logging failures
    - extract shared initialization and resource ownership into `MTMDBaseHandler`
    - bind `mtmd_input_part` and `mtmd_tokenize_from_parts` for pre-split media inputs

- refactor(embedding): share execution and generation-state cleanup
    - delegate `LlamaEmbedding.embed()` to `Llama.embed()` while preserving subclass defaults
    - reset generation state when embedding execution starts and during final cleanup
    - reject unsuccessful decode results and copy outputs before native memory is cleared
    - document normalization modes, pooling, output selection, and batch packing

- refactor(examples): rebuild low-level API examples
    - use the current model, context, vocabulary, batch, and sampler APIs
    - share backend discovery, decoding, sampling, and resource lifecycle helpers
    - refresh generation, chat, reason/action, and quantization command-line examples
    - expose context, batching, GPU offload, token limits, and native logging options
    - remove obsolete helper scripts and update the low-level usage guide

- test: consolidate coverage and share pinned models across CI environments
    - organize coverage into runtime, state, speculation, media, and format modules
    - retain Qwen2.5 for ordinary Transformer execution and use Qwen3.5-0.8B for
      hybrid state, MTP, recovery, and image tests with its matching Q8_0 projector
    - replace test-owned downloads with shared model-path environment variables
    - skip unconfigured model tests locally and fail when required models are missing in Actions
    - prepare pinned models once and share one artifact across all six test environments

- docs(wiki): align runtime guides with implemented behavior
    - document state ownership, restore limits, cache matching, and checkpoint invalidation
    - clarify speculative and multimodal support boundaries and cancellation cleanup
    - add caching, Qwen3.5 image chat, grammar, TTS, and runtime troubleshooting guides
    - refresh wiki navigation, contribution guidance, and development setup

- chore(vendor): update the bundled llama.cpp revision
    - advance `vendor/llama.cpp` from `9723942` to `60081bb`
    - include upstream model, backend, allocation-failure, and speculative execution updates

- compatibility: clarify state reuse and multimodal speculation limits
    - `LlamaState` is not a portable serialization format or an exact stochastic continuation
    - loading target state with a speculative engine requires a fresh full-prompt request
      with `reset=True`; target-only snapshots cannot resume draft state
    - MTMD chat prefill supports `NGRAM_MAP_K` and `NGRAM_MAP_K4V`, but still rejects
      MTP and DFlash-family engines; lower-level embedding support does not enable them
    - hybrid cache notifications cover wrapped operations on the owning context, not
      arbitrary raw C calls, automatic SWA eviction, or cross-context shared-KV changes

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260911

More information see: https://github.com/JamePeng/llama-cpp-python/compare/34c1bfbce3ad485d31e67039fa9200e6ab49882e...15f95d1d268b8d48e88676af6ef7bfceb5f8e3ab


## [0.3.49] DFlash2 / DFlash / DSpark Speculative Decoding Support, and MTMD Video Support

- feat(speculative): `0-day` Support `DFlash2` selector and M-RoPE execution
    - walk the packed DFlash2 selector lattice using candidate IDs and
    predecessor-dependent transition scores
    - apply draft_p_min to selector-path confidence and preserve checkpoint
    rollback behavior
    - request unmasked nextn outputs for DFlash2 while skipping unused logits
    and backend vocabulary sampling
    - retain the existing masked/backend flow for DFlash v1 and DSpark
    - add safe four-plane M-RoPE position storage for embedding batches
    - propagate text-token positions through the DFlash encoder and injection
    batches when the draft model declares M-RoPE
    - keep direct MTMD embedding batches explicitly unsupported until their
    four-dimensional target positions can be mapped
    - cover selector traversal, confidence truncation, execution configuration,
    M-RoPE layout, pointer ownership, and position propagation with tests
    - **support dflash2 nvfp4-scale draft model**

- feat(examples): expose `DFlash2` benchmark configuration
    - add dflash2 as an explicit algorithm option
    - continue auto-detecting DFlash2 when dflash is requested
    - reject explicit DFlash2 runs when selector metadata is absent
    - expose draft_n_min alongside draft_n_max and draft_p_min
    - report selector top-k, block size, masked output mode, M-RoPE state,
    and requested versus active backend sampling
    - label comparison and output sections with the resolved algorithm

- feat(speculative): expose `DFlash2` selector metadata
    - bind llama_model_dflash_selector_top_k from llama-ext
    - expose the selector width through the internal LlamaModel wrapper
    - detect DFlash2 draft models after loading the sidecar
    - retain `selector_top_k` and `is_dflash2` for algorithm-specific setup

    This prepares the DFlash engine for selector-lattice decoding without
    changing the existing DFlash and DSpark execution paths. prepare DFlash engine
    for DFlash2 detection

- feat(speculative): add text-only `DFlash` and `DSpark` decoding
    - factor shared model-backed draft setup into _LlamaModelDraftEngine
    - reuse model loading, vocabulary validation, context setup, backend sampling,
    candidate extraction, and shutdown-safe resource cleanup across MTP and
    DFlash-family engines
    - reset inherited embedding and pooling settings for draft contexts
    - implement external DFlash and DSpark model loading and metadata validation
    - gather and fuse requested target-layer features into the draft context
    - build non-causal mask blocks for DFlash candidate generation
    - support DSpark anchor sampling and acceptance-confidence filtering
    - clamp draft lengths to the block capacity recorded in the draft GGUF
    - support native and on-device draft checkpoints with accepted-prefix replay
    - validate every critical draft-memory suffix removal
    - accept the final target-layer input tap required by Nemotron DFlash models
    - reject unsupported multimodal embedding batches before draft processing
    - clarify target rollback capability with can_follow_target_native_rollback
    - add lifecycle, factory, feature injection, rollback, and checkpoint tests

- feat(examples): add `DFlash` and `DSpark` throughput benchmark
    - add a portable CLI without machine-specific model paths
    - compare ordinary decoding against external DFlash or DSpark drafting
    - support configurable draft length, probability threshold, warmup, and runs
    - expose CPU placement, backend sampling, and ignore-EOG options
    - report aggregate throughput, acceptance, phase timing, and rollback metrics
    - check deterministic runs and report the first output-token divergence

- feat(completion): expose `ignore_eos` in high-level APIs
    - add `ignore_eos` to create_completion() and Llama.__call__()
    - forward the option through _create_completion() to generate()
    - prevent the completion wrapper from stopping on EOG tokens when enabled
    - preserve existing positional argument compatibility
    - document the new high-level completion option
    - add tests for parameter forwarding and EOG handling

- feat(mtmd): align helper bindings and expose `video` options
    - bind `mtmd_helper_init_opt` and its default initializer
    - pass helper options to bitmap file and buffer APIs
    - correct video pointer and buffer ctypes signatures
    - expose `video FPS`, `ffmpeg directory`, and `timestamp` settings
    - validate ffmpeg and ffprobe executables
    - retain the encoded ffmpeg path for ctypes pointer safety
    - add ABI and high-level configuration tests

- feat(multimodal): add MTMD video chat example
    - support the video content schema in the fallback chat template
    - add a standalone configurable MTMD video inference example
    - document Gemma 4 schema compatibility and ffmpeg setup
    - include FPS, context, and long-video resource guidance

- feat(api): accept `presence_penalty` as a compatibility alias
    - accept `presence_penalty` in completion, callable, and chat APIs
    - expose the alias through OpenAI-compatible server request models
    - normalize the alias to the canonical `present_penalty` parameter
    - preserve an explicitly configured `present_penalty` value
    - keep sampler and chat-handler internals using **`penalty_present`**
    - add coverage for alias forwarding and parameter precedence
    - I find that there are still people who like this naming choice :)

- feat(multimodal): report prompt prefill timings separately
    - isolate MTMD prompt evaluation from text generation timings
    - synchronize pending backend work at explicit multimodal phase boundaries
    - measure text, image, and audio prompt chunks in one context interval
    - skip additional timing synchronization for fully cached prompts
    - label multimodal prompt metrics before completion resets the counters

- refactor(perf): make context timings request-scoped
    - document the non-synchronizing behavior of context performance APIs
    - reset completion and embedding counters independently of verbose logging
    - honor no_perf when collecting and printing backend timings
    - finalize timing output for completed, closed, and failed generations
    - avoid redundant synchronization in normal completion and embedding paths

- refactor(context): encapsulate sampling and performance APIs
    - document `LlamaContext` ownership, synchronization, and buffer lifetime semantics
    - wrap backend sampler attachment and sampled output accessors
    - retain attached sampler references for the lifetime of the native context
    - expose structured context performance metrics through perf_context()
    - route speculative decoding and embedding timing calls through LlamaContext
    - remove the redundant explicit synchronization before sampled-token access
    - add coverage for sampler attachment, sampled outputs, performance wrappers,
    and speculative decoder cleanup

- docs(README): recommend generic MTMD support for Qwen3.8
    - add Qwen3.8 to the supported multimodal model table
    - document GenericMTMDChatHandler as the recommended handler
    - identify qwen3.8 as the corresponding chat format

- docs(README): modernize the high-level API guide
    - replace legacy Llama 2 examples with a Qwen3-0.6B quickstart
    - make Hugging Face loading and chat completion the primary workflow
    - document automatic GPU offloading and model loading defaults
    - add concise local GGUF and streaming examples
    - link API references to the maintained Llama wiki
    - document JSON Schema constrained output and tool calling
    - document typed OpenAI v1 chat completion responses
    - describe verbose and verbosity logging controls
    - document presence_penalty as an alias for present_penalty
    - remove outdated Functionary and duplicated legacy examples

- docs(README): add speculative decoding version availability
    - note that MTP speculative decoding is available since 0.3.48
    - mark DFlash, DFlash2, and DSpark support as available from 0.3.49
    - add version notes to the speculative decoding overview and feature sections

- docs: document `DFlash2` and refresh Llama configuration
    - document DFlash2 selector traversal, backend behavior, and probability filtering
    - add a dedicated DFlash2 speculative decoding setup and benchmark guide
    - describe the validated Qwen3.8 target and DFlash2 draft model pairing
    - clarify M-RoPE handling and current multimodal limitations
    - distinguish DFlash v1, DFlash2, and DSpark execution paths
    - update README and wiki navigation for the dedicated DFlash2 guide
    - synchronize Llama constructor documentation with the current Python API
    - document load_mode AUTO behavior and the lazy_mode API rename
    - add missing model loading, context, RoPE, KV cache, performance, and MTMD options

- docs(speculative): document `MTP`, `DFlash`, and `DSpark` support
    - move speculative decoding next to sampling configuration in the README
    - document stateful MTP, DFlash, DSpark, and n-gram engine configuration
    - add DFlash and DSpark external-sidecar examples and tuning guidance
    - describe block-size limits, backend sampling, checkpoints, and statistics
    - document the current text-only and single-sequence limitations
    - record tested Qwen3.5, Qwen3.6, and Qwen3.8 MTP configurations
    - document tested external MTP support for gemma4 with gemma4-assistant
    - explain automatic target-context, shared-KV, and same-position handling
    - link the dedicated MTP and DFlash/DSpark benchmark examples
    - Update README.md Table of Contents and Index for DFlash and DSpark speculative decoding

- docs(speculative): align wiki with model-backed draft engines
    - document the `_LlamaModelDraftEngine` responsibilities and extension workflow
    - describe MTP and DFlash/DSpark lifecycle and resource ownership
    - add speculative output limits, engine capabilities, and checkpoint statistics
    - clarify MTP head chaining and Gemma4 shared-memory behavior
    - document DFlash target-layer taps and rollback strategies
    - record MTP availability since 0.3.48
    - mark DFlash and DSpark as 0.3.49 features
    - fix outdated descriptions and related documentation links

- fix(cache): correct RAM accounting and trie cache selection
    - Subtract the previous state size when replacing an existing RAM cache
    entry to prevent inflated usage and premature eviction.
    - Fix the server cache type check so "trie" correctly creates a
    LlamaTrieCache.

- fix(speculative): recover cache state on interrupted verification
    * Track speculative verification as an in-flight transaction and reconcile the
    target and draft contexts when generation exits before normal acceptance or
    rollback.
    - preserve only tokens already delivered across yield
    - use native rollback for supported hybrid contexts
    - restore checkpoints and replay committed inputs as a hybrid fallback
    - truncate both caches for standard transformer contexts
    - reset the model if interrupted-state recovery fails
    - avoid saving a hybrid checkpoint after failed reconciliation
    - add tests for native, checkpoint, and transformer recovery paths

- fix(speculative): align MTP context and verification limits
    - size draft contexts from the initialized target context n_ctx
    - warn when MTP prompt processing leaves the draft cache incomplete
    - skip prompt-cache diagnostics for shared-memory MTP contexts
    - cap draft proposals at n_batch - 1 to keep verification batches atomic
    - preserve the user-requested draft_n_max while applying the runtime limit

- fix(cache): track native positions for hybrid checkpoint rollback
    - store native memory `pos_min` and `pos_max` in HybridCheckpoint
    - remove the attention-memory suffix from `pos_max + 1` after partial restore
    - preserve compatibility with legacy checkpoints without native positions
    - return failure when suffix cleanup cannot be completed
    - add checkpoint position and rollback cleanup tests
    - update `HybridCheckpointCache` documentation

- fix(sampling): align DRY history defaults with llama.cpp
    - set dry_penalty_last_n to 64 across sampling and generation APIs
    - align completion, chat, and multimodal handler defaults
    - update the low-level API example and CLI default
    - document 64 as the default DRY repetition scan window
    - preserve 0 for disabling scans and -1 for using the full context

- fix(mtmd): jinja typo error in Gemma4ChatHandler(**@craftingmod**)

- ci(test): drop obsolete macOS Intel test jobs

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/9723942adc518b43c4b95dc4dce6906903eb5e09](https://github.com/ggml-org/llama.cpp/commit/9723942adc518b43c4b95dc4dce6906903eb5e09)
    - support `load_mode` and `Qwen3.8-Flash-Next`
    - including the dflash2 nvfp4 fix patch (https://github.com/ggml-org/llama.cpp/pull/28000)

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260831

More information see: https://github.com/JamePeng/llama-cpp-python/compare/75622979b0e3fa8590586971bc594c00eec33b76...1966df596f0033592a2ae168fd444abbf293dba8

## [0.3.48] Stateful MTP Speculative Decoding Arrives

- feat(speculative): introduce text-only stateful MTP decoding
    - add `SpecConfig` and `SpeculativeType` definitions aligned with llama.cpp
    speculative decoding arguments
    - introduce a stateful speculative engine lifecycle covering begin, process,
    draft, accept, checkpoint, rollback, clear, and close
    - add separate factories for model-free and native model-backed speculative
    engines
    - implement text-only MTP decoding with target-internal NextN heads or an
    external MTP draft model
    - validate target and draft vocabulary compatibility before generation
    - configure speculative output limits and recurrent-state capacity from the
    draft window
    - integrate batched target verification, acceptance feedback, native
    recurrent-state rollback, and checkpoint fallback into Llama.generate
    - migrate NGram map decoding to the stateful speculative lifecycle
    - remove the legacy prompt lookup implementation and retain the deprecated
    stateless draft_model path for compatibility
    - make MTP cleanup safe during interpreter shutdown and release owned draft
    contexts and models deterministically
    - bulk-copy mixed token embeddings and target NextN rows instead of performing
    per-float ctypes writes
    - lazily allocate full-vocabulary CPU sampling candidates and remove the
    duplicate unused candidate buffer
    - reduce memory and Python overhead for large vocabularies such as Qwen3.8's
    248320-token vocabulary
    - replace per-rejection rollback logging with aggregated rollback statistics
    - report draft calls, acceptance by position, phase timings, TTFT, active
    generation throughput, and sustained generation throughput
    - retain decode_* statistics as compatibility aliases
    - add coverage for configuration validation, output sizing, vocabulary
    compatibility, lifecycle cleanup, mixed embedding copies, and timing metrics
    - fix(speculative): avoid Python 3.9 forward reference error
        - Quote the SpeculativeType return annotation in from_str() so it is not
        evaluated before the enum class has finished being defined.
        - This fixes a NameError when importing llama_cpp on Python 3.9.
    - **BREAKING CHANGE**: remove `LlamaPromptLookupDecoding` and replace the legacy
    NGram mode argument with `SpecConfig` and `SpeculativeType`.

- perf(speculative): optimize MTP checkpoints and rollback
    - rename the stateful speculative backend interface to `LlamaSpecEngine`
    - document the engine lifecycle, drafting, acceptance, and rollback contracts
    - enable recurrent snapshots for MTP draft contexts
    - reuse draft-time checkpoints during target verification
    - keep fallback checkpoint state on device to avoid host transfers
    - truncate rejected suffixes directly when native snapshots are available
    - validate native draft-context rollback results
    - collect checkpoint capture, restore, reuse, and rollback timings
    - expose batch acceptance and checkpoint metrics through last_speculative_stats
    - print grouped MTP acceptance, phase timing, checkpoint, and throughput summaries
    - test native checkpoint reuse, on-device fallback, and suffix-only rollback

- feat(examples): support built-in and external MTP benchmarks
    - require the target model path through the command line
    - support built-in, external, and combined MTP benchmark modes
    - accept an external MTP draft model and minimum draft probability
    - compare each MTP mode against ordinary decoding
    - validate model paths and numeric benchmark parameters
    - add detailed -h usage instructions and portable examples
    - delay llama.cpp imports so help and validation do not load native libraries

- feat(speculative): separate MTP and n-gram benchmark tuning parameters
    - split MTP draft length into the dedicated --mtp-draft-tokens option
    - add independent --ngram-sizes and --ngram-draft-tokens parameters
    - add --ngram-grid to scan N={6,8,10,12} and M={8,16,32,48}
    - execute and report every n-gram N/M combination as a separate benchmark case
    - include method configuration, n-gram size, and draft length in CSV records
    - keep ordinary decoding as the deterministic performance baseline
    - validate MTP and n-gram batch limits independently
    - change the Python K4V continuation limit from 8 to 4 to match llama.cpp
    - add coverage for the vendor-aligned K4V default
    - improve benchmark help, configuration logging, and per-case summaries

- docs(readme): document stateful speculative decoding
    - make MTP the primary speculative decoding workflow
    - document built-in and external MTP configuration
    - note validation coverage for Qwen3.5, Qwen3.6, and Qwen3.8
    - recommend draft_n_max=2 as a starting point for Qwen3.8 27B
    - clarify that optimal draft length depends on hardware and workload
    - add current n-gram configuration and benchmark guidance
    - replace deprecated draft_model examples with SpecConfig
    - document runtime statistics and text-only limitations
    - Update README.md Table of Contents and Index

- docs(speculative): rewrite the speculative decoding reference
    - document SpeculativeType, SpecConfig, and LlamaSpecEngine
    - describe the stateful begin, process, draft, accept, and rollback lifecycle
    - prioritize built-in and external MTP usage
    - record tested MTP coverage for Qwen3.5, Qwen3.6, and Qwen3.8
    - recommend benchmarking around draft_n_max=2 for Qwen3.8 27B
    - explain MTP hidden-state processing and recurrent checkpoints
    - document n-gram K and K4V behavior and tuning parameters
    - describe runtime statistics, engine factories, and current limitations
    - remove obsolete prompt lookup and string mode documentation

- docs(llama): update speculative decoding documentation
    - document the new SpecConfig and LlamaSpecEngine interface
    - prioritize built-in and external MTP usage examples
    - mark the legacy draft_model callback as deprecated
    - document automatic target MTP tensor loading
    - clarify current text-only and single-sequence limitations
    - note tested Qwen3.5, Qwen3.6, and Qwen3.8 MTP support
    - recommend draft_n_max=2 as a Qwen3.8 27B benchmark baseline
    - add stateful n-gram lookup configuration
    - distinguish MTP and n-gram draft length parameters
    - explain MTP recurrent snapshots and hybrid checkpoint rollback
    - warn against disabling checkpoints for hybrid n-gram decoding
    - update links to the speculative decoding reference

- fix(speculative): preserve verification batches and correct phase timing
    - synchronize target decoding before speculative hidden-state processing
    - track target decode, target sync, and speculative process time separately
    - keep speculative verification batches atomic on decode retries
    - retain adaptive batch fallback for ordinary prompt evaluation
    - reject verification batches that exceed the configured batch size
    - fail fast when native sequence memory removal or rollback fails
    - validate MTP truncation and chained-head rollback operations
    - consolidate tests for timing boundaries, batch atomicity, and rollback failures
    - document the new target decode and synchronization timing metrics

- fix(mtmd): correct ctypes pointer bindings
    - use a ctypes-compatible pointer type for the MTMD device field
    - fix `unsigned char *` from c_char_p to POINTER(c_uint8)

- test(mtmd): add minimal binding import coverage

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/bb4caa7540188872173c44d161602d9271386413](https://github.com/ggml-org/llama.cpp/commit/bb4caa7540188872173c44d161602d9271386413)

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260820

More information see: https://github.com/JamePeng/llama-cpp-python/compare/4854c7d305650b6bc9cf2dc805931a5bf2e40dd0...85913abc4f4b9191b28bc6bc482ae9369e0ba624

## [0.3.47] Multi-Output Sampling, Pocket TTS and audio helper API Bindings, and Llama State Reset Improvements

- feat(mtmd): sync Pocket TTS and audio helper API bindings
    - add Pocket TTS audio generation types and fields
    - update generated-audio structures for the latest MTMD ABI
    - expose default generation parameters and audio helper APIs
    - add multimodal chat capability detection

- fix(llama): fully clear model state on reset
    - Clear native context memory and invalidate hybrid checkpoints to keep
      Python state synchronized across standard, recurrent, and hybrid models.

- fix(internals): disable new backend hooks for custom samplers
    - Explicitly set backend_reset and copy_state to NULL
    - Clarify CPU callback behavior for CustomSampler
    - Document inherited backend behavior in ReasoningBudgetSampler

- feat(llama): add multi-output backend sampler API support
    - expose per-sequence output limits in context parameters
    - sync sampler reset and state-copy interfaces with llama.cpp
    - preserve advanced context settings when reconstructing Llama instances
    - document ordered multi-output sampling behavior
    - fix(types): use size_t for sampler count

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/ad1de39e0708e3ced9c71bb3c82d93a2c046a73f](https://github.com/ggml-org/llama.cpp/commit/ad1de39e0708e3ced9c71bb3c82d93a2c046a73f)

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260813

More information see: https://github.com/JamePeng/llama-cpp-python/compare/81190b03f6d177988112dad5fc919491a77705d1...9acda8b4b35482d9b2dac9e191bbb9880ddf094e

## [0.3.46] Extended Model APIs, MTMD Binding Updates, and Improved Runtime Compatibility

- feat(mtmd): update bindings for audio generation and chunk serialization
    - add input chunk save/load APIs
    - add experimental generated-audio types and processing APIs
    - support HunyuanVL decoder positions
    - sync enum values and correct ctypes signatures

- feat(model): expose target layer ids and token embeddings
    - Add LlamaModel helpers for accessing target layer metadata and extracting
    the token embedding matrix from the native model.
    - The new APIs provide:
        - target_layer_ids() for retrieving target model layer indices
        - get_tok_embd() for copying the token embedding matrix as a NumPy array
    - Add validation for native return values, including null pointers, unexpected
    embedding sizes, and incomplete copy operations to provide clearer runtime
    errors.
    - Also update sampling parameter comments to match the current llama.cpp
    behavior for penalty window configuration.

- feat(internals): expose NextN embedding APIs on LlamaContext
    - Add accessors for NextN and layer input embeddings
    - Support selecting the NextN layer offset
    - Expose the auxiliary context handle
    - Validate layer IDs, offsets, and unavailable outputs

- fix(windows): handle conflicting OpenMP and ggml libraries
    - Allow duplicate OpenMP runtimes in complex environments such as ComfyUI
        - Some ComfyUI environments include complex software packages and may also contain additional OpenMP libraries (such as `libiomp5md.dll`);
        - the best approach is to delete the **conflicting libraries** (i.e., OpenMP dynamic libraries that are not the VC143 version).
    - Stop searching the deprecated /bin directory for ggml dynamic libraries

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/69bf6437914596fbbc4caf09a7ac16f2acdd1a94](https://github.com/ggml-org/llama.cpp/commit/69bf6437914596fbbc4caf09a7ac16f2acdd1a94)

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260808

More information see: https://github.com/JamePeng/llama-cpp-python/compare/d9d27a7bdf1c27d50c1490ad6acd825f31804902...3397ecb3d64a4f7ba21f0877baa34f6f6a852386

## [0.3.45] Reactivated Built-in Embeddings, Modern Model Loading, and Stronger Cross-Platform Reliability

- fix(ctypes): correct llama-ext binding signatures
    - use uint32_t for layer IDs
    - fix void return type for embedding extraction control
    - return target layer count as uint32_t

- feat(llama): expose additional model loading options
    - add `no_alloc` and `load_mtp` parameters
    - enable `extra buffer types` by default

- feat(llama): support llama_model_params `load_mode`
    - Update model loading configuration to use the new `load_mode` field from
    llama_model_params and align with the latest llama.cpp API changes.
    - Remove deprecated internal handling of legacy loading flags and keep
    backward compatibility by warning users when `use_mmap`, `use_direct_io`,
    or `use_mlock` are still used.
    - This prepares the Python bindings for the updated llama.cpp model loading
    interface while providing a smoother migration path for existing users.
    - docs: document `load_mode` migration
        - Replace references to the legacy model loading flags with load_mode, document all supported loading modes for the Python API and server, and update the performance tuning example.

- feat(tools): add cross-platform ABI inspection utility
    - Inspect `PE`, `ELF`, and `Mach-O` exports and normalize platform-specific symbol names.
    - Validate optional `llama_ext` ctypes aliases across Windows, Linux, and macOS builds. Keep artifacts and timestamped privacy-safe reports local to the repository.
    - More information see here: [Cross-platform ABI inspection](https://github.com/JamePeng/llama-cpp-python/tree/main/tools/abi)

- fix(ctypes): support GCC/Clang mangled symbols for optional llama_ext APIs
    - Add missing `_Z` Itanium C++ ABI symbol variants to ctypes function
    lookup lists. This improves compatibility with Linux and macOS builds
    where C++ symbols are exported using GCC/Clang name mangling.
    - Issue report from **@ckcfcc** (https://github.com/JamePeng/llama-cpp-python/issues/159)

- fix(loader): guard `HIP_PATH` and `VULKAN_SDK` dirs with os.path.exists
os.add_dll_directory() raises FileNotFoundError [WinError 3] when the
directory does not exist, so a stale `HIP_PATH` or `VULKAN_SDK` left behind by
an uninstalled SDK makes "import llama_cpp" fail outright on Windows.(by **@emptyngton**)

    The CUDA_PATH branch above already guards each candidate directory with
    os.path.exists(); this applies the same pattern to the HIP and Vulkan
    branches. Valid directories are still added individually, so a partially
    removed SDK contributes whichever of bin/lib remain instead of raising.

- fix(_internals): clean up native resources on initialization failures
    - Register native model and batch ownership immediately after allocation
    so later validation failures cannot leak llama.cpp resources.
    Free a loaded model when vocab lookup fails, and route mixed-batch setup
    failures through idempotent cleanup.
    - Initialize sampling-context resource fields before fallible setup and
    make partial teardown safe to repeat. This prevents missing attributes
    from interrupting cleanup when sampler-chain construction fails.
    - Clear model, vocabulary, and sampling parameter references after native
    context and sampler resources have been released. This prevents closed
    wrapper objects from unnecessarily keeping models and related Python
    objects alive.
    - Add failure-injection tests that verify model and batch handles are freed
    exactly once and partially initialized sampling contexts release their resources
    idempotently.Extend lifecycle tests to verify that parent references are cleared
    and that repeated close calls remain safe.

- test(chat-format): modernize coverage with Qwen3.5-style templates
    - Replace the legacy Mistral-focused chat format tests with self-contained
    Qwen3.5-style Jinja template coverage:
        - verify ChatML system, user, and assistant message rendering
        - cover enabled and disabled thinking generation prompts
        - test image and video placeholders with vision identifiers
        - validate tool definitions, tool calls, and tool response history
        - add clear error coverage for invalid message structures
        - verify model-specific stop token criteria
        - keep the tests independent of tokenizer files and model weights

- docs(readme): replace the new logo with fork project branding
    - Add the new llama-cpp-python logo asset under docs and update the README
    header to reference the repository-local image.
    - the new logo which combined llama, C++, and Project branding remains readable.

- docs(embedding): add end-to-end embeddings and reranking guide
    - Create a schema-compliant feature guide covering sentence embeddings,
    token-level vectors, reranking workflows, pooling modes, normalization,
    streaming batch configuration, return shapes, and output formats.
    - Add complete examples for the standard Llama API, LlamaEmbedding,
    pre-tokenized inputs, cosine-similarity output, and cross-encoder
    reranking.
    - Document common configuration problems, implementation limitations, and
    the embedding and reranking model families currently listed as supported
    by the project.
    - Expose the new feature guide through the Wiki index.

- docs(llama): expand embedding parameters and API guidance
    - Add a role overview and reorganize constructor options into focused,
    readable parameter groups.
    - Document embedding, pooling, attention, KV cache, sequence capacity, and
    recurrent-state settings with their defaults and runtime behavior.
    - Expand the embed() and create_embedding() sections with normalization
    modes, return shapes, batching semantics, pooling recommendations,
    OpenAI compatibility notes, and resource-safe examples.
    - Fix the YAML frontmatter and improve Markdown spacing for cleaner Wiki
    rendering.

- docs(embedding): document maintained APIs and sequence batch capacity
    - Replace the deprecated Llama embedding guidance with current embed() and
    create_embedding() usage.
    - Document the roles of n_batch, n_ubatch, and n_seq_max, including
    parallel batching examples, resource considerations, common sequence ID
    errors, and the required configuration changes.
    - Clarify that LlamaEmbedding remains a convenience interface for
    embedding-oriented defaults and reranking workflows.

- docs(example): refresh the built-in embedding usage example
    - Fix the Llama constructor option from embedding=True to embeddings=True
    and demonstrate L2-normalized output through create_embedding().

- test(embedding): cover built-in and streaming embedding workflows
    - Add coverage for actionable LlamaBatch sequence-capacity errors and the
    maintained embedding APIs on the standard Llama class.
    - Verify pre-tokenized batches, normalization, separator-based inputs,
    token accounting, OpenAI-compatible responses, and LlamaEmbedding
    streaming behavior with n_seq_max=1.
    - Explicitly close embedding models after integration tests to release
    native context and model resources.

- fix(embedding): respect n_seq_max when streaming embedding batches
    - Use the configured sequence capacity instead of n_ubatch when deciding
    when to decode the current LlamaEmbedding batch.
    - This prevents invalid sequence IDs for multi-document inputs and allows
    the default n_seq_max=1 configuration to process documents sequentially
    without failing.

- refactor(batch): improve sequence capacity validation guidance
    - Make LlamaBatch sequence validation errors explain the configured
    n_seq_max value, valid sequence ID range, and minimum capacity required
    for parallel batching.
    - Handle negative sequence IDs separately and provide actionable setup
    guidance for Llama, LlamaEmbedding, and direct LlamaBatch users.
    - Remove the unused normalize_embedding helper now that normalization is
    handled by the embedding pipeline.

- feat(embedding): modernize the built-in Llama embedding API
    - Replace the legacy embedding path with sequence-aware streaming batch
    processing based on the current LlamaBatch interface.
    - Support string, batched string, and pre-tokenized inputs, token-level and
    rank pooling outputs, separator-based splitting, token accounting, and
    llama.cpp-compatible normalization modes.
    - Restore embed() and create_embedding() as maintained Llama APIs while
    preserving the existing boolean normalization behavior.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/876a4321163249c43ca4e986818fab5ab081f282](https://github.com/ggml-org/llama.cpp/commit/876a4321163249c43ca4e986818fab5ab081f282)

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260801

More information see: https://github.com/JamePeng/llama-cpp-python/compare/ebf6099b81cf67cfb5eec569466367c9fa04e9d4...aafc6fb74ebfba6a044510f80b5e9ad277109c12

## [0.3.44] Improved Windows DLL(OpenMP) Loading Reliability for GGML Backends

- fix(ggml): preload bundled OpenMP runtime before loading ggml-base
    - Preload the packaged `libomp140.x86_64.dll` on Windows before initializing
    ggml-base to ensure CPU backend DLLs can resolve their OpenMP runtime
    dependency.
    - This only applies to Windows builds with llama-cpp-python >= 0.3.39 and
    uses the bundled runtime from the package lib directory, avoiding the need
    for users to configure system PATH or install additional OpenMP runtimes.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/846e991ec3c7ccec49112ff2c5b00b710e5f551d](https://github.com/ggml-org/llama.cpp/commit/846e991ec3c7ccec49112ff2c5b00b710e5f551d)

## [0.3.43] Better llama.cpp ABI Compatibility, MTMD Performance and Extension API Support

- patch(Gemma4ChatHandler): Synchronize huggingface gemma4 latest chat template
    - fix: chat template — null handling, reasoning preservation, turn-tag balance, input validation
    - https://huggingface.co/google/gemma-4-31B-it/commit/68abe48010cbe15293462fa11e901a60639a44e5

- feat(llama_ext): support optional llama-ext.h API bindings
    - Add Python ctypes bindings for the experimental APIs exposed by
    llama-ext.h, including NextN/MTP embeddings, and model metadata extraction.
    - Extension symbols are loaded optionally to handle ABI changes, renamed
    symbols, and builds that do not export experimental APIs without breaking
    the main Python bindings.

- feat(ctypes): handle missing optional symbols gracefully
    - Allow ctypes bindings to mark symbols as optional through the `required`
    flag.
    - Missing symbols caused by ABI naming differences, API changes, or experimental
    extensions will no longer break library loading. Optional APIs emit diagnostic
    warnings and provide runtime unavailable stubs instead.

- fix(ctypes): validate argument types before binding shared library functions
    - Add explicit validation for ctypes function argument declarations before
    assigning them to the loaded shared library function.
    - This provides clearer error messages when invalid Python types are passed
    to `argtypes`, instead of exposing the internal ctypes error about missing
    `from_param()` methods.

- fix(ctypes): validate argument types before binding shared library functions
    - Add explicit validation for ctypes function argument declarations before
    assigning them to the loaded shared library function.
    - This provides clearer error messages when invalid Python types are passed
    to `argtypes`, instead of exposing the internal ctypes error about missing
    `from_param()` methods.

- feat(ctypes): support ABI-compatible symbol aliases
    - Allow ctypes_function_for_shared_library to accept either a single
    symbol name or an ordered iterable of ABI-compatible aliases.
    - Resolve aliases in order and bind the first exported symbol found while
    preserving the selected symbol name for runtime diagnostics. Also improve
    error reporting for empty alias lists and missing symbols.

- refactor(mtmd): cache Generic MTMD chat template resolution for accelerate the processing speed of `__call__`.
    - Refactor MTMD chat template handling to resolve and analyze the chat template only
    once per handler instance instead of on every request.
    - Add template initialization state, cache parsed media placeholder tags, and support
    explicit chat template overrides through a dedicated field. Improve lifecycle cleanup
    by resetting cached template state and MTMD resources during handler close.
    - This keeps `GenericMTMDChatHandler` runtime processing focused on message rendering and media tokenization
    while avoiding repeated chat template resolution overhead.

- fix(mtmd): preserve subclass chat format during MTMD initialization
    - Ensure MTMDChatHandler initialization remains compatible with specialized chat
    handlers that define their own chat_format before calling super().__init__().
    - Initialize chat_format only when it is not already provided by the subclass,
    then apply chat_format_override or fallback to the built-in MTMD template.
    This prevents AttributeError during inherited handler initialization while
    keeping template override behavior unchanged.

- refactor(embedding): rename `llama_cpp` import alias to `llama_cpp_lib`
    - Rename the `llama_cpp.llama_cpp` import alias to `llama_cpp_lib` to avoid potential namespace conflicts with the local `.llama_cpp` imports. Update all affected call sites in `llama_embedding.py`.

- patch(Llama): Increase chunk preview limit to 128 in Llama.eval exception
    - Raises the maximum tokens captured for the error message preview from 16 to 128, improving visibility into the offending chunk during fatal backend crashes.

- ci(metal): get package version from importlib metadata
    * Avoid importing llama_cpp when detecting the package version.
    * This prevents initialization side effects and keeps CI version extraction reliable.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/86d86ed4396b4130922f7b9af26e3d9fc11a591b](https://github.com/ggml-org/llama.cpp/commit/86d86ed4396b4130922f7b9af26e3d9fc11a591b)

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260716

More information see: https://github.com/JamePeng/llama-cpp-python/compare/e522cecb93907c67ffe2e339b7009c93d3fb0f59...a64128351a1d04c6dd644e3908070f7ea2002f20

## [0.3.42] More Reliable Dynamic Backend Loading, Safer MTMD Processing, and Advanced Batch Support

- fix(loader): improve Windows DLL search path handling and diagnostics
    - Remove duplicated Windows DLL directory registration logic
    - Add optional CUDA, HIP, and Vulkan runtime DLL search paths
    - Keep bundled library paths with correct priority order for loading, need `/lib` > `/bin`
    - Add comments explaining DLL search path ordering behavior
    - Add load source diagnostics for system and bundled libraries
    - Improve visibility when debugging shared library loading issues

    **Note**:
    * For most single-DLL backends, the bin directory can still work as a fallback search path. However, some cases may fail due to missing dependencies such as `libomp140.x86_64.dll`.
    * For `multi-DLL backends`, such as the `SYCL backend`, which depends on multiple DLLs (`dnnl.dll`, `tbb12.dll`, `mk_*.dll`, etc.), loading ggml-sycl.dll may fail when its dependent DLLs cannot be found, potentially resulting in an `access violation` crash.
    * This update ensures that the DLL search path prioritizes /lib instead of /bin during the initial lookup stage, improving backend loading reliability.
    * Special thanks to **@allanmeng** for reporting and testing the SYCL backend issue.

- fix(ggml): load ggml-base before ggml library
    - Load ggml-base shared library before ggml to ensure the base
    runtime dependency is initialized prior to loading the main ggml
    library.

    - This improves dynamic library loading reliability on platforms
    where ggml depends on ggml-base during initialization.

- fix(mtmd): validate MTMD inputs before tokenization
    - Add Python-side MTMD input validation before calling the native mtmd_tokenize
    path. Normalize missing bitmap lists to empty lists for pure text prompts, check
    that rendered media markers match decoded bitmap inputs, reject missing bitmap
    entries, and validate that the media marker is available.

    - Improve media placeholder mismatch errors with marker counts and marker details,
    and surface mtmd_tokenize failures with richer diagnostic context including media
    counts and backend support flags.

- feat(LlamaBatch): add mixed token embedding batch support
    - Add optional mixed=True initialization for LlamaBatch so token+embedding rows can
    be represented in a single llama_batch. Mixed batches keep the native embd buffer
    from llama_batch_init and attach a Python-owned token buffer, which is cleared
    before llama_batch_free() to avoid invalid ownership.

    - Route token-only and embedding-only write APIs away from mixed batches, add
    mixed-batch validation, and introduce add_token_embedding for EAGLE3/MTP-style
    decoder inputs containing both token ids and embedding vectors.

    - This prepares LlamaBatch for speculative decoding paths that require mixed
    token+hidden-state inputs, especially EAGLE3 and MTP. It keeps ordinary
    token-only and embedding-only APIs separated while providing a dedicated
    add_token_embedding path for mixed decoder rows.

- feat(LlamaBatch): add embedding rows to LlamaBatch
    - Add shared seq_id validation for token and embedding batch writes.

    - Introduce embedding-buffer checks plus add_embedding and add_embeddings helpers
    for embd-only llama_batch inputs, enabling decoder paths that consume external
    embedding rows while keeping token writes restricted to token buffers.

    - This prepares LlamaBatch for embedding-only decode paths, such as speculative
    decoding feature injection or external encoder/projector outputs.

    - It does not implement mixed token+embedding batches yet; those still need a
    separate ownership-safe design for the token buffer.

- fix(LlamaBatch): harden LlamaBatch token writes
    - Clarify llama_batch token vs embedding allocation semantics and keep future
    embedding/mixed-batch support open.

    - Add token-buffer checks before add_token/add_sequence, validate add_sequence
    input lengths and seq_ids, and improve error messages for invalid batch
    configuration.

- fix(eval): validate eval tokens before native decode
    - Add token-id validation at the Llama.eval() boundary before context shifting,
    batch construction, or llama_decode execution. This prevents invalid token
    types, negative token ids, and out-of-vocabulary ids from reaching the native
    decode path, where they may otherwise cause hard crashes instead of Python
    exceptions.

    - Wrap llama_decode with defensive exception handling in LlamaContext.decode() so
    native exceptions are surfaced with clearer diagnostic context.

    - Also include a small token preview in Llama.eval() fatal decode errors to make
    backend failures easier to debug without changing the existing recoverable KV
    slot handling behavior.

- fix(types): make assistant message name optional
    - Mark the assistant message `name` field as `NotRequired[Optional[str]]`
    to match the optional nature of assistant message metadata and avoid
    requiring callers to provide `name` in typed chat completion requests.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/e3546c7948e3af463d0b401e6421d5a4c2faf565](https://github.com/ggml-org/llama.cpp/commit/e3546c7948e3af463d0b401e6421d5a4c2faf565)

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260711

More information see: https://github.com/JamePeng/llama-cpp-python/compare/169d5e1a43fb6ff4e5b6f5d0f26f1ec8acbd97b8...3da4c603612c3344031b32ffbeb1da1c84bb205a

## [0.3.41] Template-Driven MTMD, Broader Multimodal Inputs, and Smarter N-Gram Drafting

- refactor(mtmd): extract prompt rendering and media marker normalization
    - Add extra_template_arguments to MTMD chat handlers and pass them through to the Jinja chat template render call. This allows generic model templates to receive render-time options such as enable_thinking, add_vision_id, or model-specific template jinja variables.
    - Extract MTMD prompt rendering into dedicated helpers:
        * _render_mtmd_prompt() for pure chat template rendering
        * _replace_media_placeholders() for normalizing rendered media tags and URLs into the MTMD runtime marker
        * _render_and_replace_media() for the combined render-and-normalize stage
    - This removes inline render/replace logic from _process_mtmd_prompt(), keeps media marker validation after normalization, and improves separation between prompt construction and MTMD tokenization.

- docs(README): add GenericMTMDChatHandler usage guide
    - Replace the legacy Llava multimodal loading example with a GenericMTMDChatHandler
    usage guide for template-driven multimodal GGUF models.
    - Document loading mmproj through Llama, chat template resolution order,
    extra_template_arguments for model-specific Jinja variables, and when to prefer
    a dedicated multimodal chat handler.
    - Also clarify the mmproj_path naming, llama_multimodal migration, and note that
    the generic handler is intended as a flexible fallback for models without
    dedicated handlers and may require additional testing for model-specific
    prompting behavior.
    - Update Generic MTMD Chat Handler directory index.

- refactor(mtmd): extract mtmd_tokenize into _mtmd_tokenize standalone helper
    - Introduce `_mtmd_tokenize()` to encapsulate llama.cpp mtmd_tokenize binding
    - Decouple hybrid tokenization logic from `_process_mtmd_prompt`
    - Improve separation of concerns between prompt construction and C++ binding
    - Preserve strict media marker validation to ensure token/bitmap alignment

- feat(speculative): Improve ngram-map draft selection and accept feedback
    - Store accepted draft lengths per key/value and truncate future drafts accordingly
    - Make key-only mode draft on any key match without applying min_hits
    - Select k4v continuations by frequency instead of latest occurrence
    - Skip ambiguous k4v drafts when the top continuation is not dominant
    - Track fixed-size k4v continuations to keep frequency statistics comparable

- feat(mtmd): broaden multimodal media extraction
    - Broaden MTMD media extraction to support common multimodal content shapes used
    by model chat templates.
    - In addition to OpenAI-style image_url/audio_url/video_url chunks, accept
    image/audio/video typed chunks and direct media keys such as {"image": "..."},
    {"audio": "..."}, or {"video": "..."}. This keeps the extracted media list
    aligned with templates that emit placeholders for image, audio, or video content
    without requiring URL-specific chunk names.
    - Add a shared helper for extracting URLs, local paths, existing data URIs, or
    inline base64 payloads from media content items. Preserve capability checks,
    strict input_audio format validation, and explicit errors for missing or
    ambiguous media payloads.

- feat(mtmd): enhance generic chat template support
    - Enhance GenericMTMDChatHandler to better support model-provided chat templates.
    - Allow the generic handler to accept an optional named chat template, load it
    from the model at call time via llama_model_chat_template(), fall back to the
    model's default chat template, and finally use the built-in MTMD CHAT_FORMAT
    when no model template is available.
    - Also expand the generic media placeholder list for common multimodal templates
    and document the handler as a template-driven MTMD implementation. This prepares
    the generic path for a later render-driven placeholder replacement pass.

- fix(model): handle missing chat templates
    - Update `LlamaModel.model_chat_template()` to return Optional[str] and accept
    name=None for the default model chat template.
    - `llama_model_chat_template()` may return nullptr when no chat template is
    available. Handle that case explicitly instead of decoding a null pointer, and
    return None so callers can apply their own fallback logic.

- fix(vocab): update `LlamaModel.vocab_type` to use self.vocab and add None checks

- refactor(mtmd): move multimodal handlers to separate module `llama_multimodal`
    - Move `MTMDChatHandler`, `GenericMTMDChatHandler``, and model-specific multimodal
    chat handlers out of `llama_chat_format.py` into `llama_multimodal.py`.
    - `llama_chat_format.py` has grown too large and difficult to maintain, especially
    as MTMD support expands beyond image-only use cases. Splitting multimodal
    handling into its own module makes the chat formatting layer smaller and keeps
    media loading, MTMD tokenization, multimodal KV-cache bookkeeping, and handler
    implementations in a dedicated place.
    - This also prepares the codebase for broader multimodal support and future video
    frame / image batch evaluation, where the media-processing path will need to
    evolve independently from text-only chat formatting.
    - Keep backward-compatible re-exports from `llama_chat_format.py` so existing
    imports continue to work.
    - Also keep `clip_model_path` as a deprecated initialization alias for
    `mmproj_path` in the base MTMD handler.
    - docs: update mtmd chat handler import paths in README
        - Update import statements for multi-modal chat handlers from llama_cpp.llama_chat_format to llama_cpp.llama_multimodal in the documentation examples.

- feat: Implemented generic multimodal chat handler prototype (by **@alcoftTAO**)

- docs(README): Added command prompt scenario for README.md (by **@patrikpatrik**)
    - Updated command prompt scenario under Configuration -> Environment Variables
    - Sanity checking after successful installation of wheel

- feat(MTMDChatHandler): add chunk type helpers
    - Add small helper methods `_is_text_chunk`/`_is_image_chunk`/`_is_audio_chunk` for checking 
    MTMD text, image, and audio chunk type enum values.
    - This keeps MTMD prompt processing easier to read and avoids repeating direct
    enum comparisons when building token spans for text and media chunks.

- feat(mtmd): add video input support to `MTMDChatHandler`
    - Add video_url handling to the MTMD chat template and media extraction
    pipeline. Detect whether the loaded libmtmd build supports video helpers
    and reject video inputs early when MTMD_VIDEO is unavailable.
    - Update media loading and bitmap creation for the new helper wrapper API.
    mtmd_helper_bitmap_init_from_buf now returns a bitmap wrapper containing
    both the decoded bitmap and an optional video helper context, so keep the
    video context alive until mtmd_tokenize completes and release it afterward.
    - Also consolidate duplicated audio/video byte loading into a shared
    _load_bytes helper, reuse it for image loading, and add richer default HTTP
    headers for remote media requests.

- build(CMakelists): Improve Windows LLVM OpenMP runtime `libomp140.x86_64.dll` discovery
    - Also improve diagnostics by reporting the selected runtime source and path,
    warning when an explicit override points to a missing file, and keeping a clear
    runtime warning when no OpenMP DLL can be found.
    - prefer VS 2022 VC143 OpenMP redist and keep System32 as final fallback。

- feat(_ctypes_extensions): improve error diagnostics for shared library loading
    When `load_shared_library` fails, the resulting `RuntimeError` now
    includes a listing of the contents of the searched directories. This
    provides immediate context to help developers diagnose missing, misplaced,
    or incorrectly named library files.

    - Added `_format_library_dir_contents` to safely format directory listings.
    - Appended the directory listing to the failure message.
    - Confined this diagnostic work strictly to the failure path to avoid any
    performance overhead during successful imports.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/3899b39ce2acc2e019f149b7107f24b6ca297390](https://github.com/ggml-org/llama.cpp/commit/3899b39ce2acc2e019f149b7107f24b6ca297390)

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260707

More information see: https://github.com/JamePeng/llama-cpp-python/compare/12861b918f67b62f78f28c5cabb7223f766e1097...b9b58594023ab673c2dda6723f8909d85d65a2e5


## [0.3.40-Milestone] Reasoning Budget Control, Gemma 4 12B Support, Enhanced Jinja2ChatFormatter, NGram k/k4v Speculative Decoding, Faster Native Sampling and Multimodal Improvements

- feat(internals): Add `ReasoningBudgetSampler` support
    - Add Python-backed `ReasoningBudgetSampler` for first reasoning-block control
    - Install the sampler before probability filters to preserve forced end tokens
    - Support `reasoning_budget` **-1/0/N** semantics in sampling params
    - Force `reasoning_budget_message` + `reasoning_end` when the budget is exhausted
    - Add manual `force_reasoning_budget()` at the sampling-context level
    - Match llama.cpp force behavior by allowing only `COUNTING -> FORCING`
    - Keep DONE as permanent passthrough and ignore later reasoning tags
    - Support prefilled reasoning starts with `reasoning_start_in_prompt`
    - Preserve UTF-8 boundary safety before forcing the end sequence
    - Keep Python-backed custom sampler callbacks alive across C sampler usage
    - Avoid shallow-copying custom_samplers when cloning sampler chains
    - Add `verbose` parameter to `ReasoningBudgetSampler` to print high-level
    state transitions to stderr.
    - Log key events: initialization, `reasoning_start matched`, `budget exhausted`,
    `forced end sequence`, `UTF-8 boundary waiting`, `manual force`, `natural end`, `reset`.
    - Pass `verbose=getattr(model, "verbose", False)` from `LlamaSamplingContext`
    when building the sampler chain.
    - Preserve verbose flag when cloning the sampler.

- feat(Llama): pass `reasoning budget` params through Llama APIs
    - Add `reasoning budget` params to public completion and chat entry points
    - Forward the params from chat handlers into `create_completion`
    - Propagate reasoning budget controls down to `generate` and `sampling params`
    - Document -1/0/N reasoning_budget behavior in completion docstrings
    - Support custom `reasoning_start` and `reasoning_end` tags without model-specific inference
    - Support `reasoning_budget_message` and `reasoning_start_in_prompt`
    - Wire `MTMD chat handler` to the same reasoning budget controls

- feat(sampling): add reasoning budget configurations
    * Introduce reasoning budget and block control parameters to `LlamaSamplingParams`
    to mirror llama.cpp CLI semantics. This includes:
    - `reasoning_budget`
    - `reasoning_start` / `reasoning_end`
    - `reasoning_budget_message`
    - `reasoning_start_in_prompt`
    - `reasoning_start_max_tokens`
    - Fix typo from typ_p to typical_p in logs
    - Also updated `print_params()` to include these new metrics.

- feat: add `ReasoningBudgetState` enum and `TokenMatcher` helper class to _internals.py
    * Introduce `ReasoningBudgetState` enum and `TokenMatcher` helper class
    to `_internals.py`. This lays the groundwork for the upcoming
    `ReasoningBudgetSampler`, mirroring the state machine defined in
    `common/reasoning-budget.h`.

    - `ReasoningBudgetState`: Tracks the lifecycle of the first reasoning block.
    - `TokenMatcher`: Handles incremental matching for multi-token sequences.

- docs(README): document reasoning budget sampler usage
    - Add README section for first reasoning-block budget control
    - Document reasoning_budget -1/0/N semantics and related sampler parameters
    - Explain reasoning_budget_message injection before reasoning_end
    - Add examples for default <think> tags, Mistral [THINK] tags, and Gemma4 channel tags
    - Clarify when to use reasoning_start_in_prompt for prefilled thinking tags
    - Note that reasoning_start_in_prompt is not a generic thinking-enabled switch
    - Mention verbose transition logs for reasoning-budget state changes
    - docs(README): Update ReasoningBudgetSampler quick link

- feat(chat-format): Update `google/gemma-4` chat template jinja

- feat(llama): enhance chat template initialization with full special tokens
    * Update Llama.__init__ to register additional tokenizer special tokens
    and improve stop token handling for chat templates.

    - Expose extra special tokens (EOT, SEP, NL, PAD, MASK) via
    `special_tokens_map` to Jinja2ChatFormatter.
    - Keep BOS and EOS tokens as explicit parameters, no longer redundantly
    put them in `special_tokens_map`.
    - Build `stop_token_ids` once, including EOS and EOT tokens, skipping
    invalid (-1) ids.
    - Update try-block comment: now `{% generation %}` blocks are supported,
    guard only against malformed or model-specific templates.
    - This ensures better compatibility with HuggingFace-style chat templates
    while maintaining llama-cpp-python prompt-rendering behavior.

- **feat(chat-format): improve Jinja2ChatFormatter HF compatibility**
    * Enhance Jinja2ChatFormatter to better support HuggingFace-style chat
    templates while keeping the formatter lightweight and aligned with
    llama-cpp-python's prompt-rendering needs.

    - Key changes:
        - Add IgnoreGenerationTags Jinja extension for HF `{% generation %}` blocks.
        - Enable Jinja loop controls for chat templates using break/continue.
        - Register Transformers-compatible `tojson` behavior.
        - Register `raise_exception` and `strftime_now` as Jinja globals.
        - Add `special_tokens_map` support for additional template variables.
        - Add optional `documents` argument for document-aware templates.
        - Precompute text stop sequences and token-id stopping criteria.
        - Improve type normalization for `stop_token_ids`.
        - Expand docstrings for formatter initialization and render-time variables.

- docs(wiki): update SCHEMA.md to v0.4 with full wiki path layout
    - Added comprehensive docs/wiki/ directory structure overview.
    - Reorganized modules description; removed hardcoded module page list.
    - Clarified top-level file purposes and update guidance.
    - Updated page type examples and templates (Class/Module, Feature, Example, Development).
    - Strengthened cross-linking rules and update/placeholder guidance.
    - Bumped schema version from 0.3 → 0.4 and last_modified date.

- docs(install): add source-aligned build and backend guide
    * Document installation workflows for llama-cpp-python with a focus on
    the underlying llama.cpp CMake build configuration.
    - Add virtual environment, source install, editable install, rebuild, and
    verification guidance.
    - Document common CMake options such as GGML_NATIVE,
    GGML_BACKEND_DL, GGML_CPU_ALL_VARIANTS, and compiler selection.
    - Summarize backend-specific build flags for CUDA, BLAS, Metal, Vulkan,
    OpenVINO, HIP, SYCL, OpenCL, CANN, ZenDNN, and zDNN.
    - Include backend runtime notes and common installation pitfalls while
    keeping server-related installation content out of the page.
    - docs(wiki): link installation guide from index
        * Promote the completed installation guide into the wiki entry point so
        new users can find build and backend setup instructions before reading
        API-specific documentation.
        - Add a Getting Started section that links to install.md.
        - Move installation to the top of the recommended reading order.
        - Mark install.md as an available page.
        - Remove installation from the planned documentation areas.
    - docs(readme): link detailed installation wiki guide

- feat(mtmd): improve fallback chat template for multimodal models
    - Add BOS/EOS token handling to the default MTMD chat format.
    - Use a clearer role-based template with explicit USER and ASSISTANT prefixes.
    - Append a newline after each message to keep generated prompts readable.
    - Treat EOS as the end marker for the serialized conversation history before
    the optional generation prompt.
    - Improve fallback behavior for multimodal GGUF models that do not provide a
    chat template, such as OCR-oriented models like `DeepSeek-OCR 1/2`.
    - Make the default system prompt a single normalized string while preserving
    its original meaning.
    - Clean up minor formatting around MTMD context parameter initialization.
    - docs(Readme): Update `Deepseek-OCR-2-GGUF` Link
    - docs(README): update `MinerU2.5-Pro-2605-1.2B` OCR model support and link

    This improves prompt compatibility for multimodal models that either lack a
    GGUF chat template or are not yet covered by a complete custom chat handler.

- refactor(internals): align model metadata wrappers with llama.cpp API
    - Use `llama_vocab_n_tokens()` instead of the old vocab size helper.
    - Add Python wrappers for model description, size, chat template, and
    trained RoPE frequency scaling.
    - Clarify model capability helpers with docstrings matching llama.cpp
    semantics.
    - Rename `desc()` and `size()` to `model_desc()` and `model_size()` to
    make their scope explicit.
    - Drop the unused `get_tensor()` stub since llama.cpp does not expose it.
    - Route rerank template lookup through `LlamaModel.model_chat_template()` for
    consistency with the internal model abstraction.

- feat(chat_handler): update multimodal handlers for Qwen2.5-VL, Qwen3-VL, and PaddleOCR
    - Update PaddleOCRChatHandler to support version 1.6
    - Add token configuration and stop sequences for Qwen2.5-VL and Qwen3-VL
    - Standardize input_ids initialization in __call__ methods for Qwen2.5-VL, Qwen3-ASR, and Qwen3-VL handlers

- **perf(eval): skip unnecessary logit array copies during native sampling**
    * Introduce the `copy_logits` parameter to `Llama.eval()` to control
    whether C-level logits are copied into the Python `self.scores` array.
    - Automatically disable `copy_logits` during the generation loop unless
    Python-side hooks (`logits_processor`, `stopping_criteria`) or
    `logits_all` explicitly require them.
    - Skip logit copies entirely for intermediate prompt evaluations (e.g.,
    before hybrid checkpoints).
    - Update logit retrieval to use `get_logits_ith(-1)` to accurately fetch
    the final token's logits when copying is required.

    In a PDF-reading summarization workload, this reduced the end-to-end completion
    time from 41.32s to 25.93s, a ~37.2% improvement. The main generation hot path
    also improved noticeably:

    - `_create_completion`: 41.32s -> 25.93s
    - `generate`: 37.82s -> below the top sampled entries
    - `eval`: 35.14s -> 21.96s
    - logits retrieval/copy path: 29.89s `get_logits()` -> 18.68s `get_logits_ith()`
    - `decode`: 3.89s -> 2.25s
    - `detokenize`: 2.60s -> 1.33s
    - `sample`: 2.35s -> 2.03s

    This significantly reduces CPU overhead and memory bandwidth during generation,
    as the native `llama.cpp` sampler reads directly from the C context without
    needing to expose the `n_vocab` array to Python on every token.

- docs(CUDA): Add note about PDL optimization for newer NVIDIA GPUs (CC ≥ 90)

- docs(readme/wiki): update supported embeddings models table
    - Add `jina-embeddings-v2-base-zh`
    - Add `jina-embeddings-v3`
    - Minor table formatting clean up

- docs(development): add AI agent prompt for git commit generation
    * Introduce `git-commit-generation-agent.md` to the development wiki to
    standardize the creation of high-quality git commit messages using LLM
    assistants.

    - Define the system persona, core principles (Conventional Commits, DCO),
    and strict formatting rules for generating commits.
    - Provide concrete template examples for build, performance, and
    documentation updates.
    - Ensure future maintainers and contributors can easily generate
    consistent, maintainer-level commits that explicitly explain the "Why"
    and "How" of code changes.

- docs(wiki): add development helper to index
    * Introduce the development section in the wiki index so maintainer-facing
    workflows and LLM-assisted helper tools are discoverable from the main
    navigation.

    - Add a Development section with a link to the Git commit generation agent.
    Include the helper in the recommended reading order for new wiki users.
    - Add development/git-commit-generation-agent.md to the available pages list.

- feat(LlamaContext): add safety checks and docstrings to logits retrieval
    - Add explicit null pointer validation to `get_logits` and `get_logits_ith`.
    These methods now raise a `RuntimeError` instead of silently returning
    invalid pointers when logits are unavailable or the index is out of bounds.
    - Add comprehensive docstrings to both methods, detailing the underlying
    buffer shape and memory layout.
    - Include a performance warning in `get_logits_ith` about the internal
    synchronization/reordering overhead to discourage its use on the hot path.

- **feat(speculative): upgrade ngram map decoder with k/k4v modes
Enhance `LlamaNGramMapDecoding` to align with the upstream llama.cpp
ngram-map algorithm, offering better memory management and draft quality.**
    - Introduce `mode` selection ("k" and "k4v"): "k" stores only historical
    positions for memory efficiency, while "k4v" caches continuation values
    directly for faster lookups.
    - Add `min_hits` threshold to filter out low-confidence drafts.
    - Implement `max_entries_per_key` to cap dictionary growth and prevent
    memory bloat during long-context generations.
    - Improve state synchronization (`_sync_and_index`) using `sync_check_tokens`
    to safely verify incremental history appends.
    - Add explicit lifecycle management methods (`clear`, `close`, `accept`)
    for better API symmetry and resource cleanup.
    - examples: add benchmark script for speculative decoding
        - Add `benchmark_speculative.py` to the `examples/benchmark` directory.
        - Test `LlamaPromptLookupDecoding` and `LlamaNGramMapDecoding` (k/k4v).
        - Include diverse test scenarios (code, JSON logs, tables, essays) to
        measure tokens-per-second (TPS) speedup compared to baseline generation.

- docs(speculative): update wiki for NGramMap k/k4v modes and lifecycle APIs
Reflect the recent architectural upgrades to `LlamaNGramMapDecoding` in
the official documentation.

    - Document the new `__init__` parameters (`mode`, `min_hits`,
    `max_entries_per_key`, `sync_check_tokens`) and their validation rules.
    - Add a detailed comparison table explaining the memory and behavior
    differences between the `"k"` and `"k4v"` lookup modes.
    - Document the newly exposed lifecycle methods (`clear`, `close`, `accept`).
    - Add comprehensive usage examples demonstrating `k4v` mode with memory caps.
    - Update internal state descriptions (replacing `_ngram_map` with `_map_k`
    and `_map_k4v`).
    - Add a strong production warning against the legacy `LlamaPromptLookupDecoding`
    and cross-link the new `benchmark_speculative.py` script.

- docs(readme): revamp speculative decoding documentation
Expand the Speculative Decoding section to fully document the
new `LlamaNGramMapDecoding` capabilities and configuration options.

    - Clarify that `LlamaNGramMapDecoding` is a model-free prompt lookup
    decoder that does not require a secondary GGUF draft model.
    - Add a detailed parameter table explaining `mode` (k vs. k4v),
    `min_hits`, memory caps, and sync thresholds.
    - Provide usage examples and tuning recommendations for different
    hardware (e.g., lowering `num_pred_tokens` for CPU setups).
    - Demote the older `LlamaPromptLookupDecoding` to a legacy section,
    warning about its sliding-window overhead on long contexts.
    - Add practical notes on performance and state management (`clear()`).

- docs(readme): Removed outdated macOS installation guides and added the latest installation notes.

- docs(readme): Add Windows ROCm build instructions(by **@0xDELUXA**)
    - Optimize the formatting of the ROCm section in README.md.

- fix: wire LFM VL chat handlers into server loader(by **@JayAnderson360**)

- build(cmake): disable building of upstream unified binary
    - Set `LLAMA_BUILD_APP` to `OFF` to prevent the compilation of the new
    unified `llama` binary introduced in upstream llama.cpp.

    - Since the Python package only requires the underlying shared libraries
    and specific targets, explicitly disabling the standalone application
    reduces build times and prevents unnecessary executable artifacts from
    being compiled.

- build(deps): align Jinja2 minimum with Transformers
    - Require Jinja2 >= 3.1.0 for HuggingFace-style chat template support.

    - The updated Jinja2ChatFormatter relies on behavior aligned with Transformers'
    chat-template runtime, which also requires Jinja2 3.1 or newer. Updating the
    minimum dependency avoids parser/runtime differences with older Jinja versions.

- ci : update metal build/test job to macos-26/macos-15-intel
    - Build on the Tahoe runners in order to enable the tensor API for M5 and A19.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/f71af352a52b8efe824c7a698d0632afa4794c01](https://github.com/ggml-org/llama.cpp/commit/f71af352a52b8efe824c7a698d0632afa4794c01)

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260606

More information see: https://github.com/JamePeng/llama-cpp-python/compare/a778c57d73ec7d4f43e2518a513e7d4cf68a0df8...db8292d336ae1e708623792426481c414754353e

## [0.3.39] Dynamic GGML Backends, Qwen3-ASR/MiniCPM-V-4.6, On-Device Hybrid Checkpoint, and Granular Logging

-  **ci(cu131/128/126/124): build wheels with GGML dynamic backends for windows/Linux**
    - Replace the old CPU/AVX release tag matrix with a single backend
    wheel layout.
    - Enable `GGML_BACKEND_DL` and `GGML_CPU_ALL_VARIANTS` so Windows wheels ship
    runtime-loadable GGML backend DLLs and CPU variant backends.
    - Use the Windows LLVM toolchain and disable non-wheel targets such as examples,
    tests, tools, server, embedded UI, and curl.
    - Remove the `.basic` style local version suffix and publish wheels
    as `+cu131`.
    - Update CUDA architectures to CUDA 13.1 and simplify CMake argument handling.
    - Note: for full x64 CPU variant coverage on Windows, LLVM/Clang builds are preferred. MSVC may skip some variants such as zen4, cooperlake, or sapphirerapids due to compiler intrinsic support limitations.

- **feat(core): support loading GGML_BACKEND_DL dynamic backend libraries from wheel lib**
    - Import `ggml_backend_load_all_from_path` and `ggml_backend_reg_count`
    from `_ggml`.
    - Load dynamic ggml backend libraries from the packaged `llama_cpp/lib`
    directory after `llama_backend_init()`.
    - Support wheels built with `GGML_BACKEND_DL`, where CPU variants and
    accelerator backends such as `ggml-cpu-*` and `ggml-cuda` are shipped as
    separate runtime libraries.
    - Print the registered backend count in verbose mode to help diagnose backend
    discovery issues.

- **build(cmake): refactor install target lists for new GGML backend layout**
    - Categorize build targets into logical groups (`LLAMA_CPP_TARGETS`,
    `GGML_CORE_TARGETS`, `GGML_CPU_VARIANT_TARGETS`, and `GGML_BACKEND_TARGETS`)
    to improve maintainability and keep the Python package installation in sync
    with the updated upstream GGML backend layout.
    - Add missing targets such as `llama-common` and the separated
    `ggml-cpu-*` CPU variant backends.
    - Ensure all grouped targets are passed through `llama_cpp_python_install_target`.
    - Update llama build option descriptions to match the current upstream naming style.
    - Explicitly disable `LLAMA_BUILD_SERVER` to avoid building the server target for Python package wheels.
    - Explicitly disable `LLAMA_BUILD_UI` and `LLAMA_USE_PREBUILT_UI` because the
    embedded server Web UI is not needed for wheel builds.
    - Keep examples, tests, and curl support disabled for minimal wheel artifacts.
    - Add a cleanup function to strip `cmake`, `pkgconfig`, and import libraries from the python wheel runtime directories.
    - Ensures Windows builds only package the required runtime DLLs.

- **Implement Qwen3ASRChatHandler for Qwen3-ASR models.**
    - Integrate MTMD multimodal logic to extract and inject `audio_url` and base64 `input_audio` data directly into the `<|audio_start|><|audio_pad|>[DATA]<|audio_end|>` sequence.
    - Define a default multilingual transcription system prompt and configure model-specific stop tokens.
    - docs(README.md): add Qwen3-ASR documentation and usage example
        - Update the supported multi-modal models table to include `qwen3-asr` and the `Qwen3ASRChatHandler`.
        - Add a new dedicated section for Speech-to-Text inference with a complete, collapsible Python script.
        - Provide a `build_media_payload` helper function to demonstrate proper Base64 encoding of local `.wav` and `.mp3` files into OpenAI-compatible `input_audio` schemas.
        - Include a critical warning advising users to use BF16 quantization for the multimodal projector (`mmproj`) to prevent audio degradation.
        - Clarify usage mechanics, specifically that all instructions must be placed in the `system` role due to the ASR template's text-dropping behavior.

- **Implement MiniCPMV46ChatHandler for MiniCPM-V-4.6**

- **feat(core): integrate fine-grained logging API into Llama class**
    - This commit exposes the newly refactored `_logger` configuration system directly through the `Llama` class, providing users with robust, programmatic control over native `llama.cpp` backend logs.
    - docs(wiki): document runtime verbosity and log filters for Llama
        - docs(Llama.md):  update verbose=False vs. verbosity=0 note
    - Key changes:
        - Expand `Llama.__init__` with `verbosity`, `log_filters`, and `log_filters_case_sensitive` parameters.
        - Add instance methods for runtime log management (`set_verbosity`, `get_verbosity`, `set_log_filters`, `add_log_filters`, `clear_log_filters`, etc.).
        - Add comprehensive docstrings explaining the 0-5 verbosity scale and explicitly noting the process-global nature of the native backend logger.
    - Advantages over the legacy implementation:
        - Granular Control: Replaces the restrictive binary `verbose=True/False` flag (which only toggled between ERROR and DEBUG) with a granular 6-tier scale (output, error, warn, info, trace, debug).
        - Dynamic Filtering: Empowers users to actively suppress specific noisy C++ logs using custom substring filters, removing the need for hardcoded internal patches.
        - Better Discoverability: Attaches logging controls directly to the `Llama` object, making log management much more accessible and intuitive without requiring users to import internal logger modules.

- **feat(logger): refactor and enhance ggml logging configuration system**
    - Introduce a `LoggerConfig` dataclass to provide fine-grained control over native ggml/llama.cpp runtime logging.
    - Align `verbosity` levels (0 to 5) with upstream `llama.cpp` conventions (`common/log.h`).
    - Implement a dynamic, configurable substring filtering system, replacing the hardcoded "CUDA Graph" patch with `DEFAULT_LOG_FILTERS`.
    - Add comprehensive public APIs for log management: `configure_logging`, `set_verbosity`, `set_quiet`, `set_silent`, `set_log_filters`, and `add_log_filters`.
    - Maintain backwards compatibility for the existing `set_verbose(bool)` function.
    - Improve the `ggml_log_callback` to correctly handle `GGML_LOG_LEVEL_CONT` by inheriting the verbosity of the preceding log message.
    - Route `GGML_LOG_LEVEL_NONE` to `stdout` and all other diagnostic logs to `stderr` by default.
    - docs(Logger.md): Upload Logger documentation

- fix(MTMDChatHandler): correct audio_url content type check and improve variable handling
    - Changed condition from `content == "audio_url"` to `content_type == "audio_url"` for proper type-based dispatching.
    - Extracted `audio_url` variable for better readability.
    - Converted `else` to `elif content_type == "input_audio"` to make the control flow explicit and safer.

- fix(_internals): Remove unnecessary free operations; models should not be released within the context.

- **feat(cache): add on-device hybrid checkpoint support**
    - Introduce `HybridCheckpointCache` with dual-mode behavior (Host/On-Device).
    - Device mode utilizes `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE` to keep tensor
    payloads in `llama_context` VRAM, reducing host-device copy overhead.
    - Host mode remains the default, preserving full Python-owned rollback history.
    - Implement safety guards against stale on-device checkpoint restores and
    enforce one active device checkpoint per `seq_id`.
    - Unify checkpoint management with shared FIFO eviction.
    - Expose `checkpoint_on_device` in `Llama.__init__` and reduce default
    `ctx_checkpoints` from 32 to 16.
    - Enhance verbose logging and docs to clarify host vs. VRAM ownership
    semantics and track memory usage accurately.
    - Rename internal `_flag_partial` to `_flags` to support multiple state flags.
    - Update /docs/wiki/core/Llama.md for on_device option
    - Update /docs/wiki/modules/LlamaCache.md for on_device option

- docs: Update /docs/wiki and README.md file and remove outdated mkdocs workflow
    - docs(readme): update wheel requirements and dynamic CPU backend info
        - Update supported CUDA versions to include 12.8 and 13.1, while outlining
        the supported compute architectures (SM70 up to SM120a).
        - Document the transition to `GGML_BACKEND_DL` and `GGML_CPU_ALL_VARIANTS`
        starting in `0.3.39-preview`.
        - Clarify that dynamic CPU backend loading eliminates the need for separate
        `Basic` and `AVX2` wheel distributions.
        - Add a technical note in the FAQ recommending LLVM/Clang over MSVC for
        achieving full x64 CPU variant coverage on Windows.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/d14ce3dab4de197adec5166faa54ac5db8262f26](https://github.com/ggml-org/llama.cpp/commit/d14ce3dab4de197adec5166faa54ac5db8262f26)

- feat: Sync llama.cpp llama/mtmd/ggml API Binding 20260517

More information see: https://github.com/JamePeng/llama-cpp-python/compare/ef27f333f367fdc53dc1a729ad8bb6c3c9362514...e87041e4ee6a89798abe9f36315f60f3fb06c5cb

## [0.3.38] Optimized CJK Detokenization, Sync Grammar Parser, and Patched CUDA Graph Logs

- perf: Optimize detokenize buffer sizing for CJK-heavy outputs
    - Increase the initial detokenization buffer estimate from 1x tokens to `5x + 32` bytes. Performance analysis revealed that CJK-heavy outputs often require around 4.0x–5.04x bytes per token, with small-token edge cases reaching about 6.0x, so the previous estimate frequently forced a failed `llama_detokenize` call followed by a resize and retry. Previously, this resulted in almost twice as many calls to llama_detokenize.
    - This reduces avoidable detokenization retries and cuts call overhead in CJK-heavy cases, resulting in an observed ~3–5% inference performance improvement.

- patch(logger): filter out verbose noisy CUDA Graph debug logs
    - Add a temporary patch in `ggml_log_callback` to suppress the noisy `CUDA Graph id %zu reused` messages generated by the underlying C++ backend. A complete logger refactoring is planned for better log control in the future.

- docs: add LlamaGrammar wiki page and Update /docs/wiki/index.md
    - Now Github Wiki Online: https://github.com/JamePeng/llama-cpp-python/wiki

- feat(grammar): sync JSON schema to GBNF converter with upstream
    - Allow `LlamaGrammar.from_json_schema` and `json_schema_to_gbnf` to accept both string and dict schema inputs.
    - Expose `allow_fetch`, `dotall`, and `raw_pattern` arguments to the public API to match the upstream script.
    - Fix missing handling for empty/unconstrained schema objects (e.g. `{"description": "..."}`) which now correctly default to accepting any value.
    - Fix bug where `has_min and has_max` evaluated incorrectly when variables were zero. Replaced `!= None` with `is not None` in `_generate_min_max_int`.
    - Update internal constants and regex patterns (`INVALID_RULE_CHARS_RE`, `GRAMMAR_LITERAL_ESCAPE_RE`, `GRAMMAR_RANGE_LITERAL_ESCAPE_RE`) to resolve character escaping issues.
    - Update reference link to point to the new `ggml-org` organization.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/e48034dfc9e5705248fd39dc437ca887dc55a528](https://github.com/ggml-org/llama.cpp/commit/e48034dfc9e5705248fd39dc437ca887dc55a528)

More information see: https://github.com/JamePeng/llama-cpp-python/compare/fe38cbfac424973ccd9cfaa199a64a02502af4d1...fe8657adf71856967320bfb932461d65ecf77b19

## [0.3.37] MoE CPU Offloading, O(1) Speculative Decoding, Thread-Safe Abort & New LLM Wiki

- docs: A basic new documentation system for the LLM-Wiki has been initially established.
    - Based on the continuously optimized `SCHEMA.md`, I am attempting to enable AI to automatically learn code files and write and update corresponding Markdown documents. 
    - Currently, the documentation under the path `/docs/wiki/` is complete:
        - `core/Llama.md`
        - `modules/LlamaCache.md`
        - `modules/LlamaEmbedding.md`
        - `modules/LlamaSpeculative.md`
        - `SCHEMA.md`
        - `contributing-to-wiki.md`
        - `index.md`
    - The Github Wiki is now also synchronized with `/docs/wiki/index.md`
    - Note: The LLM-wiki is still being expanded.

- docs: update LLM wiki schema to v0.3
    - Add schema metadata, documentation language rules, expanded page templates, attribute/state documentation guidance, and clearer update rules for LLM-maintained llama-cpp-python wiki pages.

- feat(llama): add fine-grained MoE CPU offloading controls
    - Introduce `cpu_moe` (bool) and `n_cpu_moe` (int) parameters to `Llama.__init__` for precise Mixture of Experts (MoE) weight offloading.
    - `cpu_moe=True` forces all MoE expert weights to the CPU memory, regardless of `n_gpu_layers`.
    - `n_cpu_moe=N` offloads the expert weights of the first N layers to the CPU, while keeping attention and router weights on the GPU.
    - Enhance `n_gpu_layers` to accept string literals "auto" (equivalent to -1) and "all" (equivalent to -2) alongside exact integers, improving configuration readability.
    - Update internal module aliases (e.g., `llama_cpp` to `llama_cpp_lib`) to avoid naming conflicts with the underlying C library.
    - Integrate `ggml_backend_cpu_buffer_type` to map specific tensor overrides (via regex) directly to CPU buffers during model load.

- feat(_ggml): implement ggml-backend API bindings and fix type hints
    - Introduces extensive ctypes bindings for `ggml-backend.h` (devices, buffers, registries, and CPU buffer types) to support advanced memory routing like MoE CPU offloading. Also fixes various static typing warnings by adding `# type: ignore` to pointer annotations.
    - *Note: Synchronize ggml's ctypes calls as needed, but won't fully implement it, because most of it is called at the lower level in the upstream llama.cpp.*

- feat(handler): Support `add_generation_prompt` parameter pass to `MTMDChatHandler`
    - supports disabling assistant part injection, used to support the multimodal `assistant_prefill` functionality.

- feat(core): implement thread-safe generation abort mechanism
    - Add `AbortCriteria` class and a thread-safe `Llama.abort()` method to allow graceful interruption of ongoing text generation from external threads (e.g., UI or async environments).
    - Automatically inject `AbortCriteria` into the stopping criteria sequence at the start of `_create_completion`.
    - Ensure that when an abort is triggered, the partially generated `completion_tokens` are correctly detokenized and preserved.
    - Set `finish_reason` to `"abort"` when generation is interrupted, allowing downstream streaming clients to correctly identify manual cancellations.
    - Simplify and optimize the stopping criteria evaluation logic within the core `generate` loop.
    - Reorganize and sort module imports for better readability.
    - Update /docs/wiki/core/Llama.md for `abort()` and example code

- feat(speculative): introduce O(1) hash-based N-Gram speculative decoding
    - Add `LlamaNGramMapDecoding` to `llama_speculative.py`, implementing an ultra-fast speculative decoder based on a hash inverted index and incremental updates.
    - Achieve O(1) time complexity for draft token generation, completely eliminating the CPU bottleneck present in the legacy Numpy sliding window approach.
    - Update `README.md` and `docs/wiki/core/Llama.md` to recommend `LlamaNGramMapDecoding` as the default and fastest speculative decoding method, along with updated initialization examples.
    - Add docs comment to the speculative decoding classes for better developer experience.
    - Add warnings to the legacy `LlamaPromptLookupDecoding` class regarding its high computational overhead for long contexts.

- docs: Update README.md

- feat(types): introduce MCP definitions and align with latest OpenAI spec
    - Add comprehensive Model Context Protocol (MCP) type definitions, including `MCPTool`, `MCPToolCall`, `MCPListTools`, connector IDs, and approval filters to support remote server tool calling.
    - Add `ServiceTier` literal ("auto", "default", etc.) and include the `service_tier` field in `CreateChatCompletionResponse`.
    - Restrict `finish_reason` in completion responses to strict standard literals (`stop`, `length`, `tool_calls`, `content_filter`, `function_call`).
    - Introduce `ChatCompletionMessageCustomToolCall` to support custom tool calls generated by the model.
    - Update `ChatCompletionRequestAssistantMessage` to include the `name` field and add descriptive docstrings to message types.

- docs: initialize LLM Wiki structure for better documentation maintenance
    - Create docs/wiki/ directory with full folder structure
    - Add SCHEMA.md, index.md and contributing guidelines
    - Set up core/, features/, modules/, examples/, types/ and subdirectories
    - Prepare for LLM-powered living documentation (Llama class, multi-modal chat handlers, vision/audio examples, etc.)
    - Include .gitkeep files to preserve empty directories

    This lays the foundation for a modern, maintainable wiki that will replace outdated static docs.
    Future commits will populate pages with up-to-date content generated from latest source code.

- chore(ci): upgrade astral-sh/setup-uv@v7 and Jimver/cuda-toolkit@v0.2.35 (Node 24 runtime)

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/63d93d17336e41e4cc73a64451e5b1d2477abdb1](https://github.com/ggml-org/llama.cpp/commit/63d93d17336e41e4cc73a64451e5b1d2477abdb1)

- feat: Sync llama.cpp llama/mtmd API Binding 20260421

More information see: https://github.com/JamePeng/llama-cpp-python/compare/b97cb637cd6124fc47f569721b1716014bd856a8...374c0d00aab924f03c18a2a53ab65c2fa20ce66c

## [0.3.36] Gemma-4 Omni-Multimodal and ToolCall Improved, Qwen3.6 / Step3-VL Support, Compilation workflow optimization

- feat: enhance `Qwen35ChatHandler` with preserve_thinking and `Qwen3.6` Support
    - Add `preserve_thinking` parameter to optionally retain `<think>` reasoning
    blocks across all historical conversational turns (defaults to False to save tokens).
    - Improve template robustness by adding an `is defined` safety check for `enable_thinking`.
    - Simplify JSON serialization logic for tool call arguments in the Jinja template.
    - Update class docstring to explicitly indicate support for `Qwen 3.5` and `Qwen 3.6` models.
    - Include `preserve_thinking` state in verbose processing logs.

- docs: add comprehensive omni multimodal example for Gemma-4 (See here: [Gemma 4 Omni Example](https://github.com/JamePeng/llama-cpp-python?tab=readme-ov-file#comprehensive-omni-multimodal-example-gemma-4-vision--audio--text))
    - Wrapped the existing Qwen3-VL image loading example in a `<details>` block to improve README readability and save vertical space.
    - Introduced a complete, production-ready "Omni MultiModal" example demonstrating simultaneous Vision and Audio processing using the `Gemma4ChatHandler`.
    - Added a universal `build_media_payload` helper function to dynamically route and encode local files into OpenAI-compatible `image_url` and `input_audio` payload structures.
    - Added crucial documentation clarifying multimodal capability differences across Gemma-4 variants (E2B/E4B supporting full audio/vision vs. 31B/26BA4B supporting vision only).


- docs: add audio processing recommendation to Gemma4ChatHandler
    - Recommend BF16 mmproj for Gemma4 E2B and E4B models.
    - Note known degraded audio performance with other quantizations.
    - Add reference link to the relevant llama.cpp PR/issue comment.

- refactor: update Gemma4ChatHandler with latest google/gemma-4-31B-it chat template from huggingface
    - Sync `Gemma4ChatHandler` logic with the upstream chat template, incorporating the new `format_tool_response_block` and OpenAI-compatible forward-scan tool resolution.

- Update README.md for OpenVINO/Metal/Vulkan/SYCL

- Implement `Step3VLChatHandler` for `Step3-VL-10B`

- feat(types): align with latest OpenAI API spec and fix type issues
    - Expand `CompletionUsage` with `PromptTokensDetails` and `CompletionTokensDetails` for granular token tracking.
    - Add `usage` to `CreateChatCompletionStreamResponse` to support usage reporting in streaming mode.
    - Fix duplicate `object` field in `CreateCompletionResponse`.
    - Update `ChatCompletionRequestAssistantMessage` to accept `None` for `content` and introduce the new `refusal` field.
    - Clean up `ChatCompletionRequestMessage` Union by removing the duplicate user message type.
    - Broaden `ChatCompletionToolChoiceOption` to fully support `allowed_tools` and `custom` tool choice behaviors.

- feat(ci): Optimizing the GitHub build workflow for CUDA and METAL
    - Update CI Action runner version
        - microsoft/setup-msbuild@v2 -> v3
        - actions/checkout@v5 -> v6
        - actions/upload-artifact@v4 -> v6
        - actions/download-artifact@v4 -> v6
        - softprops/action-gh-release@v2 -> v3
    - ci: restrict cudaarch to Volta-Hopper to fix GitHub Actions timeout
        - Using the `all` option for `cudaarch` on CUDA 12.4-12.6 causes the compilation process to exceed the 6-hour maximum execution limit on GitHub Actions, leading to cancelled jobs.

        - To resolve this and reduce build times, the target architectures are now restricted to explicitly support compute capabilities 7.0 through 9.0 (`70-real` to `90-real`). This maintains support for all modern NVIDIA GPUs equipped with Tensor Cores (from Volta up to Hopper architectures) while keeping the build time safely within CI constraints.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/9db77a020c97ac3b13b7c1bf4e0c5787001533e7](https://github.com/ggml-org/llama.cpp/commit/9db77a020c97ac3b13b7c1bf4e0c5787001533e7)

- feat: Sync llama.cpp llama/mtmd API Binding 20260415

More information see: https://github.com/JamePeng/llama-cpp-python/compare/e1ade17c6330e3cc46a2b08f9b48b1540521b231...7820677e65827b6f3356f651da9be8d510ba10e5

## [0.3.35] Gemma 4 series & LFM 2.5-VL Support, OpenAI OpenAPI Alignment and Logging Architecture Migration

- fix: expand stop sequences for `Gemma4ChatHandler`
    - Add `GEMMA4_EOS_TOKEN` and `GEMMA4_STR_TOKEN` to the generation stop criteria.
    - Align the stopping logic with the model's `generation_config.json` definitions.
    - Prevent potential over-generation by ensuring the model halts correctly at standard EOS or when initiating a tool response.

- feat(types): align with latest OpenAI OpenAPI spec (audio, structured outputs)
    - Update llama_types.py OpenAI [OpenAPI Link](https://app.stainless.com/api/spec/documented/openai/openapi.documented.yml)
    - Add `developer` role.
    - Replace Anyscale-specific JSON schema with official OpenAI `json_schema` response format for Structured Outputs.
    - Add `input_audio` and `file` types to request message content parts.
    - Add `audio`, `refusal`, and `annotations` (e.g., URL citations) fields to response messages.
    - Add `content_filter` to finish reasons and strictly define global `ChatCompletionRole`.

- docs: clarify `enable_thinking` compatibility for **Gemma 4** models
    - Update `Gemma4ChatHandler` class docstring and `__init__` args documentation.
    - Specify that the `enable_thinking` toggle is exclusively supported by Gemma4 31B and 26BA4B variants.
    - Explicitly note that E2B and E4B models do not currently support this feature to prevent configuration errors.

- feat(chat_format): Implemented `Gemma4ChatHandler`, add Gemma 4 chat handler with multimodal and tool support
    - Implement `Gemma4ChatHandler` with Gemma 4 specific tokens (`<|turn>`, `<|channel>`, etc.).
    - Add complex Jinja2 template for advanced nested tool/function schema formatting.
    - Support multimodal content injection for `image_url`, `audio_url`, and `input_audio` (including base64 reconstruction).
    - Integrate reasoning/thinking controls via `enable_thinking` toggle and `<|channel>thought` formatting.
    - Configure `<turn|>` as the primary stop sequence for generation boundaries.

- feat(chat_format) Implemented `LFM25VLChatHandler` for **LFM2.5-VL** (by **@alcoftTAO**)

- fix Qwen3.5 chat template typos(reported by **@abdullah-cod9**)

- refactor(logger): migrate from llama_log_callback to ggml_log_callback
    - Remove the deprecated `llama_log_callback` typedef from `llama_cpp.py`.
    - Update `_logger.py` to use `ggml_log_callback` from `_ggml`, aligning with the upstream GGML logging architecture.
    - Rename the callback references across the codebase, including the MTMD context initialization in `llama_chat_format.py`.

- feat(ggml): add support for ggml-base library and new function bindings
    - Load the new `ggml-base` shared library alongside `ggml`.
    - Add `ctypes` bindings for `ggml_log_get`, `ggml_log_set`, and `ggml_set_zero` using the `ggml_base_function` decorator.

- Update README.md

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/58190cc84d846d8575ba26e8486bc29d9fd8ad55](https://github.com/ggml-org/llama.cpp/commit/58190cc84d846d8575ba26e8486bc29d9fd8ad55)

- feat: Sync llama.cpp llama/mtmd API Binding 20260402

More information see: https://github.com/JamePeng/llama-cpp-python/compare/a184583e908cc138fd15794986b3581521fb9b0c...232092e32b3563159a86aacb168da06c4937192b

## [0.3.34] Dynamic LoRA Routing, Control Vectors, and Assistant Prefill

- **feat(chat_format): added assistant_prefill to seamlessly continue responses**
    - This commit introduces the `assistant_prefill` parameter to the chat completion API, satisfying the highly requested need to continue interrupted or partially generated assistant messages.
    - Resolves #97 (Chat completion from unfinished response)
    - Usage:
        - Simply set `assistant_prefill=True` in `create_chat_completion` when the final item in your `messages` list is a partial `assistant` response. The engine will use it as a prompt base and continue generating seamlessly.
    - docs(readme): add documentation for Assistant Prefill features
        - Also slightly updated the `huggingface_hub` installation instructions for accuracy.

- **feat(internals): implement dynamic LoRA routing and Control Vector support**
    * This commit overhauls the adapter management architecture in `_internals.py` to support **dynamic, per-request LoRA routing and Control Vector (CVec) injection** with strict C++ memory safety.

    * Key changes:
        - Secure Memory Management: Introduced the `LlamaLoraAdapter` wrapper class to securely handle the lifecycle of `llama_adapter_lora_p` pointers, preventing VRAM leaks. Also added support for extracting ALoRA invocation tokens.
        - Model-Level Registry: Added `_lora_registry` to `LlamaModel` with robust methods (`load_lora`, `unload_lora`, `unload_all_loras`) to preload adapters into VRAM. Integrated cleanup into the model's `ExitStack` and `close()` methods for deterministic memory release.
        - Context-Level Dynamic Routing: Implemented `apply_loras` and `clear_loras` in `LlamaContext` to dynamically swap compute graph weights using contiguous C arrays, enabling zero-delay multi-tenant LoRA switching.
        - Control Vector Integration: Added `apply_cvec` and `clear_cvec` to `LlamaContext` for representation engineering. Includes strict C++ memory layout validation (enforcing buffer zero-padding up to `n_embd * il_end`) to prevent silent write failures in the GGML backend.
        - Observability & Docs: Added verbose logging for adapter/CVec application and expanded docstrings for context utility methods (e.g., threading, causal attention, warmup).
        - Update README.md for Dynamic LoRA Routing & Control Vectors

- fix(types): correct llama_adapter_get_alora_invocation_tokens ctypes signature and use pointer for llama_token

- fix(types): correct llama_set_adapters_lora LoRA adapter ctypes signature and use pointer for scales
    - change scale: float to float* (POINTER(c_float))
    - make adapters and scales optional arrays to match C API

- refactor: remove legacy static LoRA initialization
    - Removed `lora_base`, `lora_path`, and `lora_scale` from `Llama` init parameters and state.
    - Dropped outdated `llama_adapter_lora_init` and `llama_set_adapters_lora` bindings in the constructor.
    - Restored default `use_mmap` behavior (no longer forced to False when LoRA is present).

    * This removes the global context pollution and paves the way for the new dynamic, per-request LoRA routing architecture.

- chore: enhance hybrid cache logging and document M-RoPE token usage
    - Added explanatory comments detailing why n_tokens is used instead of chunk_n_pos for M-RoPE models (to prevent the system from skipping evaluation).
    - Added verbose logging for hybrid cache clearance scenarios (when checkpoints are missing, restore fails, or max_checkpoints is 0).

- feat(core): add verbose debug logging to longest_token_prefix fast paths
    - Added an optional `verbose` parameter to `Llama.longest_token_prefix` to explicitly log early-exit conditions. This provides crucial visibility into cache-miss behaviors during debugging by outputting the specific reason for a fast exit (e.g., empty sequence vs. mismatched first token) along with the offending sequence lengths or token values.

- Update MIT license copyright to collective authorship (2023-2026)
    - Change `single-author` copyright to `The llama-cpp-python authors`
      and apply standard multi-line formatting for better readability.
    - Every contributor who participates and makes an effort makes the project more reliable, efficient,
      and user-friendly, and they all deserve to be remembered.
    - Welcome to join us in promoting the project and enriching the open-source community.

- Update CMakeLists.txt

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/0fcb3760b2b9a3a496ef14621a7e4dad7a8df90f](https://github.com/ggml-org/llama.cpp/commit/0fcb3760b2b9a3a496ef14621a7e4dad7a8df90f)

- feat: Sync llama.cpp llama/mtmd API Binding 20260325

More information see: https://github.com/JamePeng/llama-cpp-python/compare/6bbc8d2306319c67c9f7d0d2d0576496f3587a3c...a8cec004466493db57d3cbc043cdc897b2b37f9b

## [0.3.33] Fixing Multimodal Image Freezes, Stabilizing Logits, and Optimized Legacy Cache Logic

- perf(mtmd): optimize media_id masking with bitwise AND
    - Replaced the modulo operation (`% (2**24)`) with a bitwise AND mask (`& 0xFFFFFF`) when calculating the deterministic `media_id` from the CRC32 hash. This is a micro-optimization that leverages faster native CPU bitwise instructions instead of division, resulting in more idiomatic and performant low-level bit masking.
    - When processing 1-2 images, the difference between % and & is only a few nanoseconds, imperceptible to the user. In future video processing, you might need to frantically calculate IDs within a for loop for 100 or even 300 frames of data. In this case, the extremely low CPU overhead of the bitwise operation & 0xFFFFFF ensures that the main thread will not experience any computational blockage at the Python layer when building a virtual ledger of tens of thousands of characters.

- fix(mtmd): prevent multimodal image freeze by injecting deterministic media IDs
    - Fixed a critical "image freeze" bug (report by **@KLL535**) where the model would continuously reuse the first cached image regardless of new inputs.
    - The issue occurred because the C++ `self._mtmd_cpp.mtmd_input_chunk_get_id(chunk)` parser returns an empty ID (`b''`) for placeholder tokens like `<__media__>`, causing all media to fallback to the same magic number (`-314159`). This resulted in false-positive KV cache prefix matches.
    - Replaced the C++ chunk ID extraction with a Python-side `media_item_cursor` that generates a deterministic 32-bit negative ID using `zlib.crc32(real_media_url)`.
    - This ensures `longest_token_prefix` correctly identifies and reuses identical images while instantly breaking the cache match when the image content changes.
    * Chat Structure: **[System Prompt] + [Image] + [Question]**
    - The computational cost should be significantly reduced for the same image but different questions.

- fix(Llama.generate): add explicit fallback context reset and expand Llama.generate docstrings
    - Added a fallback `if reset:` block in `Llama.generate` to ensure the KV cache and hybrid cache manager are explicitly cleared when `reset=True` is passed and no prefix match is found. This prevents potential context poisoning from previous runs.
    - Added comprehensive docstrings to the `generate` method for all newly integrated sampler parameters (e.g., XTC, Mirostat, DRY penalties etc.).
    - Added explicit verbose logging for cache resetting, rollback events, and speculative decoding behaviors to improve debuggability.

- docs(README.md): add sampling parameter guide and strategic project tips to README
    - Sampling Documentation: Added a comprehensive guide for `LlamaSamplingParams`. It covers core, advanced (XTC, Dynatemp, Adaptive-P), entropy (Mirostat), and DRY repetition penalty configurations with a clean Python usage example.
    - Project Tips: Added a new "Quick tips" section to explicitly communicate the semi-deprecated status of `llama_cpp.server` in favor of the upstream `llama-server`.
    - Backend Recommendations: Added practical advice for AMD and Intel GPU users, officially recommending the Vulkan backend for cross-platform stability and faster updates.

- fix(sampling): prevent memory drift and hallucinations in logits view
    - Previously, the numpy view for `logits_ptr` in `LlamaSamplingContext.sample` was only initialized once. If the underlying C++ buffer was reallocated or shifted (e.g., due to dynamic batch sizes or KV cache shifts), the numpy array would point to stale memory, leading to severe model hallucinations or segfaults.
    - Added explicit `_logits_ptr_addr` tracking to monitor the physical C memory address.
    - The zero-copy numpy view (`_logits_view`) is now safely recreated on-the-fly whenever the backend memory address changes.
    - Added proper initialization and garbage collection for the new tracker in `__init__` and `close`.

- feat(_ggml): extend ctypes bindings with more ggml constants, enums, and structs

- fix(chat_handler): fix tools and function calling in MTMDChatHandler.(Issue reported by **@alcoftTAO**)

- perf(cache): optimize LlamaDiskCache I/O and fix LRU behavior
    - Delegated LRU and size limits to native `diskcache` SQLite engine, removing the slow manual eviction loop.
    - Added an O(1) early exit in `_find_longest_prefix_key` to prevent unnecessary full-table disk scans.
    - Fixed a destructive read bug by replacing `.pop()` with standard access to properly update LRU timestamps.
    - Added fast-path empty checks to bypass disk queries entirely when the cache is empty.

- perf(cache): upgrade LlamaRAMCache to O(1) eviction and set LlamaTrieCache as default
Addressed severe performance bottlenecks in legacy RAM caching components:
    - Refactored `LlamaRAMCache` to use an O(1) `_current_size` tracker instead of an O(N) dynamic sum. This eliminates massive CPU spikes and O(N^2) complexity during LRU eviction cycles.
    - Added strict OOM safeguards to `LlamaRAMCache`: The current size is explicitly clamped to 0 during evictions, and hard-reset to 0 if the cache empties, preventing catastrophic capacity drift.
    - Introduced early-exit O(1) short-circuits in `__getitem__` and `__contains__` to bypass expensive prefix searches when the cache is empty.
    - Updated the `LlamaCache` backward-compatibility alias to point to the highly optimized `LlamaTrieCache` instead of the legacy `LlamaRAMCache`.

- fix(core): disable swa_full for non-SWA models (sync llama.cpp upstream #20291)
    - Fallback `context_params.swa_full` to False if `_n_swa == 0` and emit a warning.
    - Updated `is_hybrid` validation to use the resolved `self.context_params.swa_full` state.

- fix(chat_format): fix namespace and variable shadowing of llama modules
    - Changed imports to use `llama_cpp_lib` and `llama_core` to avoid namespace collisions.
    - Fixed severe variable shadowing where the `llama` module was being overshadowed by the `llama` parameter in function signatures.
    - Updated associated type hints and C-API bindings to use the new isolated aliases.
    - Corrected `LlamaGrammar` type definitions to point to the `llama_grammar` module.

- fix(cache): fix namespace shadowing to prevent AttributeError (Issue reported by **@kantan-kanto**)
    - Renamed `llama_cpp.llama` import to `llama_core` and `llama_cpp.llama_cpp` to `llama_cpp_lib` to prevent namespace collision.
    - Fixed `AttributeError` thrown when accessing `llama_cpp.llama.Llama.longest_token_prefix`.
    - Updated all associated type hints and C-API bindings in cache classes to use the new isolated aliases.

- feat(MTMDChatHandler): support audio inputs and fix interleaved media ordering
    - Refactored `CHAT_FORMAT` to use a single loop for `message.content`, preserving the exact chronological order of interleaved text, images, and audio.
    - Added template routing for `audio_url`.
    - Added template routing for OpenAI's `input_audio` format, properly formatting it as a Data URI.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/d23355afc319f598d0e588a2d16a4da82e14ff41](https://github.com/ggml-org/llama.cpp/commit/d23355afc319f598d0e588a2d16a4da82e14ff41)

- feat: Sync llama.cpp llama/mtmd API Binding 20260313

More information see: https://github.com/JamePeng/llama-cpp-python/compare/e7e1d48065ba53846f290cfe563c8c839a062ebe...b0f00a96d3803863dd7d479f0cb1305f76f741b3

## [0.3.32] Hybrid/Multimodal Model Single-Turn Optimizations & Fix Sampling Seed

- perf(hybrid): optimize multimodal single-turn and fix KV clear bug
    - Added a 100% match "FAST PATH" in Llama.generate to bypass N-1 truncation for hybrid models when caching is disabled.
    - Fixed a bug where failed rollbacks on disabled caches would wipe the KV cache, causing multimodal pseudo-token crashes.
    - Updated MTMDChatHandler to suppress cache-related logs and anchoring logic when max_checkpoints <= 0.

- perf(hybrid): prevent expensive array slicing when cache is disabled
    - Added a `max_checkpoints > 0` check to the `finally` block of the generation loop.
    - Previously, even though the underlying C++ state extraction was bypassed, the Python layer was still executing `self._input_ids[:self.n_tokens].tolist()`. For long contexts, slicing and converting this massive array to a Python list caused unnecessary CPU overhead and garbage collection (GC) pressure. This intercept acts as a double-layer isolation, ensuring absolute zero memory allocation and zero overhead for hybrid models running in single-turn mode.

- perf(hybrid): bypass N-1 evaluation split if max_checkpoints is 0
    - Prevent fragmenting the prompt evaluation into `len(tokens)-1` and `1` when hybrid caching is disabled.
    - Allows the underlying C++ engine to process the entire prompt in a single, efficient batch for single-turn workflows.

- perf(hybrid): eliminate PCIe I/O latency for single-turn workflows
    - This commit introduces critical performance optimizations and log tracing improvements for HybridCheckpointCache in single-turn workflows (e.g., ComfyUI or single-turn conversation mode):
        - Now support 0 HybridCheckpointCache for single-turn conversation.(set the `ctx_checkpoints=0` when llama init )
        - Added early-exit intercepts for `max_checkpoints <= 0` in `save_checkpoint` and `find_best_checkpoint`. This prevents massive (e.g., 150MB+) synchronous VRAM-to-RAM state extractions over the PCIe bus when rollback capabilities are disabled, eliminating a ~3-second blocking delay at the end of generation.
        - Added a non-empty check in `clear()` to prevent log spam when the cache is already empty or disabled.
        - Standardized logging prefixes (e.g., `HybridCheckpointCache(save_checkpoint)`) for better observability.
        - Fixed a potential `UnicodeEncodeError` hazard in warning logs by replacing a non-standard arrow character with standard ASCII (`->`).

- fix(sampling): pass seed to sampling context and remove global mutation
    - Add `seed` parameter to `generate` and `sample` method signatures.
    - Pass the resolved seed directly to `LlamaSamplingParams` to ensure the underlying C++ sampler uses it.
    - Remove thread-unsafe `self.set_seed()` calls in `_create_completion` to prevent global state pollution during concurrent requests.

- docs(issue-template): modernize bug report for efficiency
    - Completely revamped the legacy bug report template to streamline troubleshooting. Added an anti-AI-spam policy, a detailed OS/Hardware matrix, forced `verbose=True` logging requirements with code examples, and new sections for model parameters and AI-assisted brainstorming.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/b283f6d5b3d2d079019ae5ed3cbbdb4b3be03b25](https://github.com/ggml-org/llama.cpp/commit/b283f6d5b3d2d079019ae5ed3cbbdb4b3be03b25)

## [0.3.31] Omni-Modal Media Pipeline, Hybrid 1-Token Rollback and Enhanced Logging

- refactor(mtmd): introduce omni-modal media pipeline with experimental audio support
This commit significantly overhauls the media parsing and loading pipeline in `MTMDChatHandler` to gracefully handle both vision and audio inputs, establishing a true omni-modal architecture.

    Key structural changes:
    - Hardware Capability Sniffing: `_init_mtmd_context` now actively probes the C++ backend for `ctx_v` (vision) and `ctx_a` (audio) encoders, enabling proactive fail-fast validation before media processing.
    - Unified Media Extraction: Replaced `get_image_urls` and `split_text_on_image_urls` with a robust `_get_media_items` method. This safely parses `image_url`, `input_audio`, and `audio_url` while strictly maintaining the chronological order of user prompts and enforcing OpenAI format specs.
    - Media Dispatcher & Magic Bytes: Introduced a unified `load_media` dispatcher. Added a new `_load_audio` method and a rigorous `detect_audio_format` static method that accurately mimics `llama.cpp`'s C++ magic bytes sniffing (RIFF/WAVE, ID3/MPEG, fLaC) to prevent fatal backend crashes.
    - Concurrent Omni-Decoding: The ThreadPoolExecutor in `_process_mtmd_prompt` has been upgraded to concurrently fetch and decode both image and audio payloads into unified `mtmd_bitmap` structures.

    - **Note**: Audio processing capabilities in the underlying llama.cpp engine are currently in an experimental stage.

- fix(hybrid): implement N-1 checkpointing to support 1-token rollbacks
    - Forces an N-1 state snapshot during prompt prefilling for hybrid models. This ensures the engine can safely perform a 1-token rollback to refresh logits upon 100% cache matches (e.g., changing seeds on identical prompts), preventing RNN state desyncs and empty outputs.

    - **Note**: For the Comfyui plugin developer, I recommend performing a reset operation before inputting the prompt word. This way, the seed will be included as one of the factors in the initial complete recalculation.

- fix(mtmd): remove OS-level log suppression to expose critical C++ errors
    - Removed the `suppress_stdout_stderr` context manager around critical C++ backend calls (`_init_mtmd_context`, `_create_bitmap_from_bytes`, and `close`).

    - Previously, when `verbose=False`, this OS-level file descriptor redirection was swallowing fatal C++ backend errors (e.g., `stb_image` decoding failures, corrupted `.mmproj` model weights, or CUDA Out-Of-Memory aborts), resulting in silent crashes that were impossible to debug. The framework now correctly relies on the native C-API `llama_log_callback` to route logs to Python gracefully, ensuring that critical decoding and hardware exceptions remain visible to the developer.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/f5ddcd1696eca5069dc7915f4d4c03c9a709afea](https://github.com/ggml-org/llama.cpp/commit/f5ddcd1696eca5069dc7915f4d4c03c9a709afea)

## [0.3.30-Milestone] Milestone Release

I will update the release notes for version 0.3.30 in the [discussion](https://github.com/JamePeng/llama-cpp-python/discussions).

- refactor(mtmd): redesign multimodal pipeline for concurrent I/O and hybrid state management
This commit fundamentally restructures the `MTMDChatHandler` pipeline, decoupling the prefill and evaluation stages to resolve previous I/O bottlenecks and state-sync issues. The new architecture fully supports hybrid/recurrent multimodal models (e.g., Qwen3.5s, LFM2-VL) with robust context management.

    Key structural advantages and changes:
    - Concurrent Media Decoding: Implemented `ThreadPoolExecutor` in `_process_mtmd_prompt` with pre-allocated arrays, allowing thread-safe parallel image/audio decoding while strictly preserving the chronological order of user inputs, and can be used in the future to process large numbers of video frames.
    - O(1) Prefix Matching ("Negative Reverse Vocabulary"): Replaced slow dictionary lookups with a deterministic hash-to-negative-integer mapping for media IDs. This isolates media tokens from the LLM's positive vocabulary space, enabling native, ultra-fast `longest_token_prefix` array comparisons in Python.
    - Hybrid Model State Management: Replaced aggressive mid-turn saving with highly efficient "End-of-Turn" checkpointing. This ensures multi-image prompts consume only a single LRU slot while allowing precise rollback to the nearest valid state upon cache misses.
    - Robust Context Shift (OOM Defense): The `__call__` loop now preemptively calculates token boundaries for upcoming multimodal chunks, safely discarding the oldest unpinned tokens from both the physical KV cache and the Python virtual ledger to prevent backend crashes.
    - Qwen3.5 Support CONFRIMED, waiting Qwen35ChatHandler PR merge

- merge: Implemented Qwen35ChatHandler for Qwen3.5(by **@alcoftTAO**)

- fix: Correct the mtmd vision check condition bug

- refactor(chat_handler): extract MTMDChatHandler base class and Simplify the complexity of subsequent multimodal adaptation
    - Extracted the core multimodal processing pipeline from `Llava15ChatHandler` into a generic `MTMDChatHandler` base class, separating pipeline logic from model-specific prompt formats.
    - Updated all multimodal subclass handlers (e.g., Gemma3,  Granite-Docling, PaddleOCR, Qwen2.5vl, Qwen3-vl, MiniCPM, GLM4.xV, LFM2-VL) to inherit from the new base class `MTMDChatHandler`.
    - Implemented strict `**kwargs` validation in the baseconstructor to gracefully intercept and report unsupported parameters, significantly improving Developer Experience (DX).
    - Introduced dynamic `self.log_prefix` (`self.__class__.__name__`) for accurate and consistent logging across all subclasses.
    - Cleaned up redundant state-clearing, image-count logic and hardcoded print statements across subclass `__call__` implementations.
    - To avoid exceptions occurring when the close method is called due to initialization failure and the call to exit_stack.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/2afcdb9777b1bac79fa4bfe284b9bf23085b0469](https://github.com/ggml-org/llama.cpp/commit/2afcdb9777b1bac79fa4bfe284b9bf23085b0469)

- feat: Sync llama.cpp llama/mtmd API Binding 20260301

Many thanks to **@yamikumo-DSD** and **@roj234** for providing detailed testing and valuable suggestions.

More information see: https://github.com/JamePeng/llama-cpp-python/compare/e4861df5fd44bb83ec2b9063ca3375759416aead...3f8f0f89a2b72ec2f9494fa5f14206591a5cde49

## [0.3.29]

- perf(eval): implement adaptive checkpoint intervals for hybrid models
    - Dynamically scale checkpoint frequency during large prompt pre-filling (max 3 triggers per eval) to minimize I/O bottlenecks and stuttering.
    - Add success validation to `save_checkpoint`, ensuring the `last_ckpt_pos` tracker is only updated when the state is successfully saved to disk/memory.
    - Enhance verbose logging to track dynamic interval calculations and save failures.

- fix(eval): make context shift mathematically robust and architecture-safe
    - Added a `memory_can_shift()` pre-flight check to proactively intercept and abort gracefully on architectures that physically forbid shifting (e.g., multimodal mmproj where `n_pos_per_embd > 1` or incompatible M-RoPE), preventing fatal `GGML_ASSERT` C++ crashes.
    - Implemented dynamic mathematical bounds for `n_keep` and `n_discard` to guarantee that enough space is always freed, completely eliminating the edge-case where `n_discard` evaluates to 0 (causing a dead-loop when `n_ctx` is extremely small).
    - Wrapped underlying C++ memory shift operations in a try-except block for defense-in-depth against unexpected backend failures.
    - Expanded in-code documentation to clarify the arithmetic constraints and architectural limitations of the KV shift mechanism.

- Add the memory_can_shift API to class LlamaContext

- feat(eval): enable native context shift for hybrid/recurrent models
    - Removed the `RuntimeError` that previously blocked context shifting for hybrid and SWA architectures.
    - Delegated the shift logic to the underlying C++ backend, which automatically handles Attention KV removal and RNN `pos` shifting.
    - Added dynamic verbose logging to clearly identify the model type (Transformer vs. Hybrid/Recurrent/SWA) during a context shift event.

- fix(eval): prevent batch size from halving below 1 during KV slot exhaustion
    - Added an explicit guard to break the dynamic batch downgrade loop when `current_batch_size` is exactly 1 and a Code 1 (No KV slot) is returned.
    - Prevents the engine from executing an invalid `1 // 2` operation and generating the confusing "Halving batch size from 1 to 0" verbose log.
    - Ensures the evaluation process fails fast and aborts gracefully when physical VRAM is completely depleted and no further fallback is mathematically possible.

- feat(hybrid): add periodic checkpointing and adaptive batch handling
    - Increase default `ctx_checkpoints` from 16 to 32
    - Add new parameter `checkpoint_interval` (default: 4096) for hybrid model state snapshots
    - Implement robust dynamic batch downgrade on KV cache exhaustion (status=1)
    - Introduce periodic checkpoint saves during eval in hybrid mode
    - Improve error handling and logging around context shifts and decoding failures

- Optimization (decode): treat KV slot exhaustion (code 1) as a recoverable return value
    - Updated the `decode` wrapper to explicitly return `1` instead of raising a `RuntimeError` when `llama_decode` indicates no KV slots are available.
    - Aligned Python API behavior with the underlying C++ contract, treating code 1 as a recoverable signal rather than a fatal crash.
    - Enabled upper-level caller loops (like `eval`) to gracefully handle VRAM fragmentation via dynamic batch halving without relying on clumsy try-except block string parsing.
    - Retained strict `RuntimeError` exceptions for truly fatal backend failures (e.g., codes -1, -2, -3).
    - Added comprehensive docstrings detailing return codes and exception scenarios.

- feat(core): overhaul generate and eval for hybrid model support(Qwen3-next、Qwen3.5 etc.)
    - Integrated `HybridCheckpointCache` into the generation loop to support state rollback for recurrent/hybrid architectures.
    - Implemented Context Shift (sliding window) in `eval` to gracefully prevent OOM when exceeding `n_ctx`.
    - Adapted `eval` to use the newly vectorized `LlamaBatch.add_sequence` API with dynamic `logits_array` configuration.
    - Fixed the full prefix match bug by forcing a 1-token re-evaluation to refresh logits.
    - Disabled speculative decoding for hybrid models to prevent irreversible state pollution.
    - Wrapped the generation loop in a `try...finally` block to guarantee safe checkpoint saving.

- refactor(LlamaBatch): replace set_batch with granular add_token + vectorized add_sequence
    - Introduce high-performance add_token() for single-token append in generation loop
    - Add flexible add_sequence() with per-token pos/seq_ids/logits arrays
    - Remove old set_batch() that assumed single-seq + forced last logit
    - Better support for multi-sequence and precise logit control

## [0.3.28]

- fix(HybridCheckpointCache): ValueError: bytes must be in range(0, 256)

- feat: add HybridCheckpointCache detect support for recurrent/hybrid/SWA models
    - Introduce ctx_checkpoints parameter (default 16)
    - Detect recurrent / hybrid / n_swa > 0 models in __init__
    - Automatically use HybridCheckpointCache when hybrid architecture is detected
    - Properly close and clear HybridCheckpointCache in __del__

- fix(cache): add safety guards to checkpoint restore and optimize API calls
    - Replaced direct `llama_cpp` API calls with cached function pointers (`self._get_size_ext`, etc.) for better performance and consistency.
    - Added sequence ID validation with verbose error logging to prevent cross-sequence contamination.
    - Added strict state size validation before restoration to prevent buffer overflows and backend segmentation faults.

- Remove redundant seq_id and add resource cleanup
    - Removed `seq_id` from `HybridCheckpointCache` initialization to make it a stateless, global multi-sequence manager.
    - Added `close()` and `__del__()` methods to safely release C++ context references and prevent memory leaks.

- feat(cache): implement HybridCheckpointCache for hybrid/recurrent models
Introduces a dedicated caching mechanism to support state rollback for
models that cannot physically truncate their KV cache (e.g., Qwen3-Next, Qwen3.5,
etc.).

    Key additions and changes:
    - Add `HybridCheckpoint` dataclass to store RNN state snapshots along with their binary data and metadata.
    - Implement `HybridCheckpointCache` to manage sequence-specific states using the `llama_state_seq_*_ext` C++ APIs.
    - Introduce `_hash_prefix` using SHA-256 to guarantee cryptographic certainty when matching prompt histories, preventing state corruption.
    - Add `save_checkpoint` with a FIFO eviction policy to strictly bound memory usage based on `max_checkpoints`.
    - Add `restore_checkpoint` to securely inject valid RNN states back into the C++ backend.
    - Explicitly disable incompatible dictionary interfaces (`__getitem__`, `__setitem__`, `__contains__`) inherited from `BaseLlamaCache`.
    - Refactor module imports (alphabetical sorting) and relocate `LlamaDiskCache` for better structural consistency.

- Remove the hack code in llama_chat_format.py

- LLama: Optimize KV cache management for multi-round conversations
    - Implements prefix-matching logic to truncate stale "ghost" tokens in C++ KV cache
    - Prevents attention misalignment and context poisoning during multi-turn interactions
    - Reduces memory overhead by reusing matched prefixes efficiently

## [0.3.27]

- feat: add `PaddleOCR-VL-1.5` multimodal chat handler `PaddleOCRChatHandler`

- fix: resolve VRAM leak in multimodal models by explicitly closing mtmd context
    - Remove the `ExitStack` closure in `Llava15ChatHandler` to break circular references preventing garbage collection of the vision context.
    - Implement explicit `close()` and `__del__()` methods in the chat handler to safely free `mtmd_ctx`.
    - Integrate `chat_handler.close()` into the main `Llama.close()` lifecycle and nullify related attributes for immediate memory reclamation.

- fix: resolve reload memory leaks by breaking circular references in cleanup
    - Remove closure-based `ExitStack` callbacks in `LlamaModel`, `LlamaContext`, and `LlamaBatch` to eliminate circular references.
    - Move explicit C-level memory freeing (`llama_*_free`) directly into `close()` methods.
    - Nullify additional attributes (`tokenizer_`, `model_params`, etc.) in `Llama.close()` to guarantee immediate garbage collection during unload.
    - Add todo comment to LoRA process logic, the current LoRa loading logic is outdated and needs to be refactored.

- feat: add memory breakdown and sampler performance timings APIs

- feat: Search system paths for shared libraries(`by @benniekiss`)

- Optimize `longest_token_prefix` to use zero-copy NumPy arrays and drop .tolist() overhead

- Free _candidates and large numpy arrays during explicit close()

- fix: resolve memory leaks in sampling context lifecycle
    - Safely close temporary `LlamaSamplingContext` in `sample()` using a try-finally block.
    - Explicitly release the previous `_sampling_ctx` in `generate()` before re-assignment to prevent orphaned pointers.
    - Ensure `_sampling_ctx` is properly freed in `Llama.close()`.

- Fix custom sampler memory cleanup and improve lifecycle management
    - Add explicit `close()` and `__del__()` to CustomSampler to safely free C resources and break Python reference cycles
    - Ensure custom samplers are properly detached and freed in `LlamaSampler.close()`
    - Add minor documentation comments for clarity

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/cacc371f99fb3b5b431d3fa89ac0c752bbd62a3b](https://github.com/ggml-org/llama.cpp/commit/cacc371f99fb3b5b431d3fa89ac0c752bbd62a3b)

- feat: Sync llama.cpp llama/mtmd API Binding 20260223

More information see: https://github.com/JamePeng/llama-cpp-python/compare/3d0fd1b75ee564361a4babf21f88855225ba1fe0...1f8341ee74a2fea15a1008487cbecaccf918c755

## [0.3.26]
- perf(llama-cpp): optimize LlamaTokenDataArray memory operations
    - Cache NumPy field views for 'id', 'logit', and 'p' to bypass expensive property lookups.
    - Refactor copy_logits to use pre-generated ID sequences and cached views.
    - Ensure logical consistency by resetting token IDs every sampling step to counter C++ reordering.
    - Minimize redundant memory allocations during the inference loop.

- feat: Add explicit memory cleanup for sampling contexts
    - Implements `close()` and `__del__` for LlamaTokenDataArray and expands LlamaSamplingContext cleanup.
    - Ensures NumPy views and internal C-references are properly released to allow Python GC to reclaim memory.

- optimize(memory): reduce scores buffer size and optimize state saving
    - Update save_state and load_state API use.
    - Refactored self.scores to allocate only a single row (1, n_vocab) when logits_all=False, significantly reducing memory usage for large vocabulary models.
    - Optimized save_state to eliminate redundant memory allocations and copies by using ctypes.string_at.
    - Updated load_state, eval, and sampler adapters to correctly handle the dynamic shape of self.scores.

- Fix CMake install layout to avoid top-level bin directory in site-packages

- ggml: Load ggml library from candidate path list
    - Auto-select lib/ or bin/ directories
    - Add backend loading functions

- feat(loader): extend default library search paths on Linux and macOS
    - `load_shared_library` to include a path list feature (allowing you to add custom paths in addition to the default ones). You can later add your own paths to the `libggml_base_paths` candidate list in `_ggml.py`, such as those not commonly used Python paths.
    - fix: Enhance the handling logic for non-existent file paths.
    - Improves reliability of shared library discovery for system-wide installations.

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/abb9f3c42b5e6acee9e8e37836ef691d1a41bdb8](https://github.com/ggml-org/llama.cpp/commit/abb9f3c42b5e6acee9e8e37836ef691d1a41bdb8)

- feat: Sync llama.cpp llama/mtmd API Binding 20260219

More information see: https://github.com/JamePeng/llama-cpp-python/compare/b03224b2dde3c8cbdd8bf529794e3a41ac7f5751...6b38182a17effd0cedbf8736bee2464dd6c7b4da

## [0.3.25]
- feat: [Refactor Llama class to use new LlamaSampler chain API from _internals](https://github.com/JamePeng/llama-cpp-python/commit/1e6094a327f0fb9dc35d52f84d8ebabc1faa1e95)
This commit refactors the high-level Llama class to fully utilize the new C++ `llama_sampler` chain architecture via `LlamaSamplingContext`.
    - Replaced manual sampling logic and obsolete `_init_sampler` with `LlamaSamplingContext`.
    - Updated `sample()` and `generate()` to support the full suite of modern sampling strategies (DRY, XTC, Adaptive-P, Infill, etc.).
    - Added new sampling parameters to all generation methods (`create_completion`, `create_chat_completion`, `__call__`):
    - `dynatemp_range`, `dynatemp_exponent` (Dynamic Temperature)
    - `min_keep`
    - Refactored `logits_processor` handling to use `CustomSampler` adapter for better performance and C++ interop.
    - Improved sampling state management (e.g., repetition penalties) by persisting `_sampling_ctx` during generation.
    - Removed manual `logit_bias` processing in Python; now delegated to the underlying sampler chain.

- feat: Separate the grammar sampler, improve the code stability of Sampler Chain processing, and fix some bugs.

- [Improve sampling and grammar lifecycle management, fix memory growth issues](https://github.com/JamePeng/llama-cpp-python/commit/5ef874cf7e5b08533c7782286eda777e44be9744)
    - Validate grammar sampler initialization and inputs
    - Replace unbounded prev token list with bounded deque by LlamaSamplingParams n_prev param
    - Reuse logits NumPy view to avoid repeated allocations
    - Reuse single-token buffers for grammar rejection sampling
    - Minor cleanups and consistency improvements in sampling flow

- feat: [Fix sampling history alignment with llama.cpp](https://github.com/JamePeng/llama-cpp-python/commit/9f79b78cb89cef44397f8727adc55e288c74946c)

- test: update integration tests for new sampler architecture

- test: replace unstable grammar test with deterministic mechanism check

- fix: Optimize .gitignore and add macOS system files

- feat: Refactor the build-wheels-metal.yaml

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/079feab9e3efee1d6d4ca370eac50f156e2dc6e8](https://github.com/ggml-org/llama.cpp/commit/079feab9e3efee1d6d4ca370eac50f156e2dc6e8)

- feat: Sync llama.cpp llama/mtmd API Binding 20260214

More information see: https://github.com/JamePeng/llama-cpp-python/compare/4ab182382b87bbbba4fb05ff184b557414740103...dc5f7e5564dd68af9d62f7d450cda45313f80b5d

## [0.3.24]
- feat: [Refactor sampling infrastructure to use llama.cpp sampler chain API](https://github.com/JamePeng/llama-cpp-python/commit/1df39b422890db55cb9f6de43cb792a26921752e)
    - LlamaContext: Remove obsolete manual sampling methods.

    - LlamaSampler: Wrap C++ sampler chain; add support for DRY, XTC, Adaptive-P, and lazy grammar.`add_grammar` merged the processing branches for regular grammar and lazy grammar.

    - LlamaSamplingContext: Update to build and manage sampler chains instead of manual logic.

    - CustomSampler: Rewrite for proper C-struct lifecycle management and ABI compatibility.

    - Optimizations: Simplified redundant handling and variable usage.

- feat: Optimize the method definition of class llama_sampler_i and CtypesPointer definition

- feat: [refactor LlamaSamplingParams class](https://github.com/JamePeng/llama-cpp-python/commit/2ebd4808c132c6c4ab561c60b25145bee7453999)
    - base on llama.cpp/common/common.h
    - support more sampler params

- feat: [implement generative reranking with chat template support](https://github.com/JamePeng/llama-cpp-python/commit/79500ec2f5ec6ba4c83de21d61cb5a420271b8e2)
    - Chat Template Support: Support for rerank templates has been introduced (via `llama_model_chat_template(model, b"rerank")`), which can automatically populate the query and document into a specific format.
    - Now support Qwen3-Reranker series model(Non-Vision)
    - Update README.md for Qwen3-Reranker

- feat: Update README.md for python 3.14 and HIP (ROCm) guide

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/b83111815e9a79949257e9d4b087206b320a3063](https://github.com/ggml-org/llama.cpp/commit/b83111815e9a79949257e9d4b087206b320a3063)

- feat: Sync llama.cpp llama/mtmd API Binding 20260208

More information see: https://github.com/JamePeng/llama-cpp-python/compare/9b985b75105ea9f5e7f2f5e7988a1149f233af2f...acb7efa09293cffa5912242c372b715555e2a884

## [0.3.23]
- feat: [Implement MiniCPMv45ChatHandler for MiniCPM-V 4.5 with multi-image tracking](https://github.com/JamePeng/llama-cpp-python/commit/83d5839b136a62a2ccac3feabe4eec1dbced961b)

- feat: Add python 3.14 support and pin numpy version(1.21.4-2.3.2) for compatibility

- feat: Increased the n_batch parameter in Llama model initialization from 512 to 2048. Slightly improves the speed of some multimodal image processing.

- fix: catch TemplateSyntaxError when parsing metadata chat templates

    - Some models (e.g., LLaVA 1.5) contain non-standard Jinja2 tags (like {% generation %}) in their metadata.

    - This commit adds a try-except block to prevent initialization crashes, allowing the model to load even if the metadata template is invalid.

- feat: enhance default system prompt with strong multimodal + same-language capabilities

- feat: Better Llava1.5 Chat Format

- ci: Customize wheel filename to improve version identification
    - Parse generated wheel filenames in the build step.
    - Append CUDA version (cuXXX) and AVX level (basic/avx2) to the version string.
    - New format: package-ver+cuXXX.avxver-pyver-abiver-platform.whl (e.g., llama_cpp_python-0.3.23+cu130.basic-cp310-cp310-win_amd64.whl).

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/b33df266d0a53f800c47513386920cff1019d70e](https://github.com/ggml-org/llama.cpp/commit/b33df266d0a53f800c47513386920cff1019d70e)

- feat: Sync llama.cpp llama/mtmd API Binding 20260129

## [0.3.22]
- perf (TFFT): Optimize longest_token_prefix with Numpy SIMD and fast-fail probe
    - Vectorization: Replaced standard Python zip loop with Numpy SIMD comparison for high-performance context matching.

    - Fast Exit: Added an O(1) probe check (a[0] != b[0]) to eliminate Numpy conversion overhead on mismatches. Making the "Time To First Token" virtually instantaneous for cached sessions.

    - Memory Optimization: Only the intersection of the two sequences (`[:min_len]`) is converted to Numpy arrays, minimizing memory allocation.

    - Result: Achieved ~5x speedup (129ms -> 25ms) in KV cache reuse scenarios and ~2.5x speedup (554.23ms -> 201.62ms) in load time while maintaining stability on long contexts.

    - The comparative test results are here: https://github.com/JamePeng/llama-cpp-python/issues/47#issuecomment-3761094840

    - This change significantly reduces latency in RAG and chat applications on long contexts.

- feat: [Add support for adaptive_p and infill samplers and optimize the sampler logic.](https://github.com/JamePeng/llama-cpp-python/commit/99e7ece91a9765ae31922c2bc79f5be1e22bf61e)

- feat: [Add initialization checks to the Encoder-Decoder architecture.](https://github.com/JamePeng/llama-cpp-python/commit/a43d904dbac45b87d4086b096779b139fb52a34e)

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/10c98cbdf623d982f7491e8de5711e916a913192](https://github.com/ggml-org/llama.cpp/commit/10c98cbdf623d982f7491e8de5711e916a913192)
- feat: Sync llama.cpp llama/mtmd API Binding 20260116

## [0.3.21]
- perf: optimize tokenization and detokenization logic
    - Refactor `tokenize`, `token_to_piece`, and `detokenize` methods in `_internals.py` to significantly reduce Python loop overhead and improve the batch-processing performance and stability of `load`/`prompt-eval`.

    - Key changes:
        - Replace `token_to_piece` O(N) Python loops in `detokenize` with `llama.cpp` native batch C-API (`llama_detokenize`).
        - Implement dynamic buffer allocation to safely handle arbitrary token lengths (removing the hardcoded 32-byte limit).
        - Add automatic buffer resizing for `tokenize` to prevent overflow errors.

    - Performance observations (based on simple benchmarks):
        - Small Batch Processing (127 tokens):
          Latency reduced from ~117ms to ~37ms (approx. 3.1x speedup in processing loop).
        - Large Batch Processing (2420 tokens):
          Throughput improved from ~6905 t/s to ~8258 t/s.
        - General Latency:
          Total execution time for standard chat scenarios reduced by ~1.1s (from 8.4s to 7.3s).
        - The comparative test results are here: https://github.com/JamePeng/llama-cpp-python/issues/47#issuecomment-3731055087

- feat: Add `Granite-Docling` multimodel support with `GraniteDoclingChatHandler`
- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/b1377188784f9aea26b8abde56d4aee8c733eec7](https://github.com/ggml-org/llama.cpp/commit/b1377188784f9aea26b8abde56d4aee8c733eec7)
- feat: Sync llama.cpp llama/mtmd API Binding 20260110

## [0.3.20]
- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/cef1d23c5a33156c44a206c1f4bc146f4db729f9](https://github.com/ggml-org/llama.cpp/commit/cef1d23c5a33156c44a206c1f4bc146f4db729f9)
- feat: Update llama_context_params and fixed some embeddings typo
- [docker(cuda_simple): upgrade to CUDA 12.8.1 and switch to source install](https://github.com/JamePeng/llama-cpp-python/commit/3f347005f2040610a5b4e9f2ccb8a7d23af22282)
- update docker/README.md for cuda simple
- [Small fix for Llava15ChatHandler class](https://github.com/JamePeng/llama-cpp-python/commit/c7721b4b99b5edc098c0b2e9773d64a8dd21e297)

## [0.3.19]
- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/9b8329de7a7200385aaac16ab4a2ab79ae14d829](https://github.com/ggml-org/llama.cpp/commit/9b8329de7a7200385aaac16ab4a2ab79ae14d829)
- feat: Sync llama.cpp llama/mtmd API Binding 20251230
- **refactor: Extract embedding logic to `LlamaEmbedding` class, `Rerank` support and fix parallel batching**
    - Decoupled embedding and rerank logic into `llama_embedding.py`.
    - Implemented streaming batching for constant memory usage.
    - Fixed parallel batching errors by enabling `kv_unified`. such as `"multiple embeddings in a single call"`
    - Added native `rank()` support for `Reranker models`.
    - Added advanced normalization support (`Euclidean`, `Taxicab`, `MaxInt16`).
    - Added `array`,`json+` output format for raw vector access.
    - The legacy embedding implementation in `llama.py` is now superseded by this optimized approach.
- update README.md here: https://github.com/JamePeng/llama-cpp-python?tab=readme-ov-file#embeddings--reranking-gguf
- refactor(LlamaBatch): enhance safety checks and fix indexing logic
- refactor(Llama): enhance error handling and cleanup in eval method
- Fixed a small bug in the Qwen3-VL chat template (by @alcoftTAO)
- fix(Llama): implement fallback to full cache clear in eval
    - If `memory_seq_rm` fails to clear from `current_pos`, fallback to clearing the entire sequence to prevent invalid input batch errors.

More information see: https://github.com/JamePeng/llama-cpp-python/compare/2efaa346bc0aa0d6648938a0dcdf8d12240a8bed...aa653ea5c6a90505a7491e855cc16988293cedd5

## [0.3.18]
- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/ce734a8a2f9fb6eb4f0383ab1370a1b0014ab787](https://github.com/ggml-org/llama.cpp/commit/ce734a8a2f9fb6eb4f0383ab1370a1b0014ab787)
- feat: Sync llama.cpp llama/mtmd API Binding 20251215
- feat: **implement `GLM46VChatHandler` for GLM-4.6V Series Multimodel**
- feat: **implement `LFM2VLChatHandler` for LFM2-VL series Multimodel**
- feat: **implement `GLM41VChatHandler` for GLM-4.1V-9B-Thinking Multimodel**
- workflow: Added workflows for compiling with CUDA 13.0.2 on Windows and Linux.
- feat: Added the scan path for CUDA 13.0+ dynamic link libraries under Windows system ($env:CUDA_PATH\bin\x64)
- Optimization: Improved batch token processing logic in Llava15ChatHandler.
- [perf: optimize LlamaModel.metadata reading performance](https://github.com/JamePeng/llama-cpp-python/commit/8213c19b0e164780ffffa3e64b5fc033cdbe4974)
    - Increase initial buffer size to 16KB to eliminate re-allocations for large chat templates.
    - Cache ctypes function references to reduce loop overhead.
    - Repeated model loading can result in a cumulative speed improvement of 1-3%.
- build: Improve CMakeLists target logic
- refactor: optimize LlamaGrammar class code

More information see: https://github.com/JamePeng/llama-cpp-python/compare/67421d546ddcaa07678ac7921a9f124e7e3de10e...d5131e2ff41e05f83fd847052b06938c7a551a6a

## [0.3.17]
- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/054a45c3d313387a4becd5eae982285932852b35](https://github.com/ggml-org/llama.cpp/commit/054a45c3d313387a4becd5eae982285932852b35)
- feat: Sync llama.cpp llama/mtmd API Binding 20251121
- feat: **Support clip flash-attn**
- feat: **0day support Qwen3VLChatHandler into llama_chat_format.py**
- Update README.md for Qwen3VL example(Thinking/No Thinking)
- feat: **Better Qwen3VL chat template. (by @alcoftTAO)**
- feat: [Implement LlamaTrieCache into llama_cache.py](https://github.com/JamePeng/llama-cpp-python/commit/2419dc2d9bb0a6be0cd381038ce00fcaea124c76): Optimize LlamaCache lookup from **O(N)** to **O(K)** using a Trie, **improves retrieval speed at least 40x compared to the original linear scan method of finding the longest prefix , thereby enhancing service responsiveness.**
- feat: Update Llava15ChatHandler to accept use_gpu, image_min_tokens, and image_max_tokens.Now can pass the`image_min_tokens`parameter in Qwen3VLChatHandler to support bbox grounding tasks.
- feat: [Add Pillow process code in _load_image for VLM](https://github.com/JamePeng/llama-cpp-python/commit/3b0133365e25840c023aef6b6c8578073cd081e8): that can reliably handle common formats, Supports 20+ image formats (PNG, JPEG, WebP, AVIF, BMP, ICO, TIFF, etc.). Images with alpha channel (PNG, WebP, etc.) → automatically composites on white/black background(white for dark content, black for bright content). Support image format see here: [image-file-formats](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html)
- feat: Optimize CUDA Wheel Build Workflow, now workflow action support python3.10-3.13  cu124-cu126-cu128  Basic(Non AVX)-AVX2  win-linux


More information see: https://github.com/JamePeng/llama-cpp-python/compare/e5392b52036bd2770ece5269352f5600a8db5639...fbb0ed2f089c663a5eb75aadcad08f768041ed72

## [0.3.16]

- feat: Update llama.cpp to [ggml-org/llama.cpp/commit/5e6229a8409ac786e62cb133d09f1679a9aec13e](https://github.com/ggml-org/llama.cpp/commit/5e6229a8409ac786e62cb133d09f1679a9aec13e)
- fix: [Improve the Qwen25VLChatHandler's ability to handle multiple image inputs to avoid the illusion of multiple image inputs](https://github.com/JamePeng/llama-cpp-python/commit/a9a2d1edc53321dc4ecb158579b169580634115b)

## [0.3.15]

- feat: Update llama.cpp to [ggml-org/llama.cpp@cd6983d56d2cce94ecb86bb114ae8379a609073c](https://github.com/ggml-org/llama.cpp/commit/cd6983d56d2cce94ecb86bb114ae8379a609073c)
- feat: [Add strftime_now function into Jinja2ChatFormatter Class for gpt-oss and gemma3 chat_template need](https://github.com/JamePeng/llama-cpp-python/commit/c7e20d33a660eef95bf7656b04e8cd52ba62339d)

## [0.3.14]

- feat: Update llama.cpp to [ggml-org/llama.cpp@79e0b68c178656bb0632cb8602d2940b755077f8](https://github.com/ggml-org/llama.cpp/commit/f0d4d176df72734a543c29eef9f942850c13311e)

## [0.3.13]

- feat: Update llama.cpp to [ggml-org/llama.cpp@21c021745d781edf9c44b4972ef6cbbf53b0ecff](https://github.com/ggml-org/llama.cpp/commit/21c021745d781edf9c44b4972ef6cbbf53b0ecff)
- fix: Better chat format for Qwen2.5-VL by @alcoftTAO in #2040

## [0.3.12]

- feat: Update llama.cpp to [ggml-org/llama.cpp@b8eeb8741d4483daf576498cf90537b4de71633c](https://github.com/ggml-org/llama.cpp/commit/b8eeb8741d4483daf576498cf90537b4de71633c)

## [0.3.11]

- fix: Update reference to `llama_kv_cache_clear` in Llama.embed. Closes #2037 by @abetlen in 9e5a4eaa84156084ed7bbb91e6efcc91dc6217bc

## [0.3.10]

- feat: Update llama.cpp to ggerganov/llama.cpp@28657a8229b5adc6028cf1c4ed62191792d2fdb0
- feat: Add support for llama.cpp multimodal, add Qwen2.5-VL chat handler by @abetlen in cd548bd0f14210627798237d5c2ea78acfb88ccb

## [0.3.9]

- feat: Update llama.cpp to ggerganov/llama.cpp@8733e0cf6eefc7c7752297cc22d0836706f4222c
- Make building mtmd optional by setting `CMAKE_ARGS="-DMTMD_BUILD=OFF"` and using `MTMD_CPP_LIB` to specify alternative path to shared library

## [0.3.8]

- feat: Update llama.cpp to ggerganov/llama.cpp@7841fc723e059d1fd9640e5c0ef19050fcc7c698

## [0.3.7]

- feat: Update llama.cpp to ggerganov/llama.cpp@794fe23f29fb40104975c91fe19f23798f7c726e
- fix(ci): Fix the CUDA workflow by @oobabooga in #1894
- fix: error showing time spent in llama perf context print, adds `no_perf` flag to `Llama` class by @shakalaca in #1898

## [0.3.6]

- feat: Update llama.cpp to ggerganov/llama.cpp@f7cd13301c2a88f97073fd119072b4cc92c08df1
- fix(server): streaming resource lock by @gjpower in #1879

## [0.3.5]

- feat: Update llama.cpp to ggerganov/llama.cpp@26a8406ba9198eb6fdd8329fa717555b4f77f05f
- fix(ci): Fix release by updating macos runner image to non-deprecated version by @abetlen in afedfc888462f9a6e809dc9455eb3b663764cc3f
- fix(server): add missing await statements for async exit_stack handling by @gjpower in #1858

## [0.3.4]

- fix(ci): Build wheels for macos 13-15, cuda 12.1-12.4 by @abetlen in ca808028bd16b8327bd84128d48015a4b1304690

## [0.3.3]

- feat: Update llama.cpp to ggerganov/llama.cpp@ce8784bdb153ff7794dde5a50b0ebfa51baa6171
- fix: chat API logprobs format by @domdomegg in #1788
- feat: Add support for CUDA 12.6, fix CUDA 12.5 by @Smartappli in #1775
- fix: Make content not required in ChatCompletionRequestAssistantMessage by @feloy in #1807
- fix: Fix pickling of Llama class by setting seed from _seed member by @abetlen in 2523472c3eccb9ab9277117cc4ff705212b6888a
- fix: Fix logit-bias type hint by @ddh0 in #1802
- fix(server): Avoid thread starvation on many concurrent requests by making use of asyncio to lock llama_proxy context by @gjpower in #1798
- fix(server): Added missing exit_stack.close() to /v1/chat/completions by @Ian321 in #1796
- fix(examples): Refactor Batching notebook to use new sampler chain API by @lukestanley in #1793
- fix(docs): Update development instructions by @Florents-Tselai in #1833
- fix(docs): Remove ref to llama_eval in llama_cpp.py docs by @richdougherty in #1819

## [0.3.2]

- feat: Update llama.cpp to ggerganov/llama.cpp@74d73dc85cc2057446bf63cc37ff649ae7cebd80

## [0.3.1]

- feat: Update llama.cpp to ggerganov/llama.cpp@c919d5db39c8a7fcb64737f008e4b105ee0acd20
- feat: Expose libggml in internal APIs by @abetlen in #1761
- fix: Fix speculative decoding by @abetlen in 9992c5084a3df2f533e265d10f81d4269b97a1e6 and e975dabf74b3ad85689c9a07719cbb181313139b
- misc: Rename all_text to remaining_text by @xu-song in #1658

## [0.3.0]

- feat: Update llama.cpp to ggerganov/llama.cpp@ea9c32be71b91b42ecc538bd902e93cbb5fb36cb
- feat: Enable detokenizing special tokens with special=True by @benniekiss in #1596
- feat(ci): Speed up CI workflows using uv, add support for CUDA 12.5 wheels by @Smartappli in e529940f45d42ed8aa31334123b8d66bc67b0e78
- feat: Add loading sharded GGUF files from HuggingFace with Llama.from_pretrained(additional_files=[...]) by @Gnurro in 84c092063e8f222758dd3d60bdb2d1d342ac292e
- feat: Add option to configure n_ubatch by @abetlen in 6c44a3f36b089239cb6396bb408116aad262c702
- feat: Update sampling API for llama.cpp. Sampling now uses sampler chain by @abetlen in f8fcb3ea3424bcfba3a5437626a994771a02324b
- fix: Don't store scores internally unless logits_all=True. Reduces memory requirements for large context by @abetlen in 29afcfdff5e75d7df4c13bad0122c98661d251ab
- fix: Fix memory allocation of ndarray in by @xu-song in #1704
- fix: Use system message in og qwen format by @abetlen in 98eb092d3c6e7c142c4ba2faaca6c091718abbb3


## [0.2.90]

- feat: Update llama.cpp to ggerganov/llama.cpp@1d1ccce67613674c75c9c7e3fa4c1e24e428ba48
- feat: Add support for `MiniCPMv26ChatHandler` and `minicpm-v-26` in server by @abetlen in f70df824985d875226793b94dacc0c302a4256b2

## [0.2.89]

- feat: Update llama.cpp to ggerganov/llama.cpp@cfac111e2b3953cdb6b0126e67a2487687646971
- fix: Llama.close didn't free lora adapter by @jkawamoto in #1679
- fix: missing dependencies for test by @jkawamoto in #1680

## [0.2.88]

- feat: Update llama.cpp to ggerganov/llama.cpp@fc4ca27b25464a11b3b86c9dbb5b6ed6065965c2
- fix: only print 'cache saved' in verbose mode by @lsorber in #1668 
- fix: Added back from_file method to LlamaGrammar by @ExtReMLapin in #1673
- fix: grammar prints on each call by @abetlen in 0998ea0deea076a547d54bd598d6b413b588ee2b
- feat: Enable recursive search of HFFS.ls when using from_pretrained by @benHeidabetlen in #1656
- feat: Add more detailed log for prefix-match by @xu-song in #1659

## [0.2.87]

- feat: Update llama.cpp to ggerganov/llama.cpp@be55695eff44784a141a863f273661a6bce63dfc
- fix: Include all llama.cpp source files and subdirectories by @abetlen in 9cad5714ae6e7c250af8d0bbb179f631368c928b
- feat(ci): Re-build wheel index automatically when releases are created by @abetlen in 198f47dc1bd202fd2b71b29e041a9f33fe40bfad

## [0.2.86]

- feat: Update llama.cpp to ggerganov/llama.cpp@398ede5efeb07b9adf9fbda7ea63f630d476a792
- feat: Ported back new grammar changes from C++ to Python implementation by @ExtReMLapin in (#1637)
- fix: llama_grammar_accept_token arg order by @tc-wolf in (#1649)

## [0.2.85]

- feat: Update llama.cpp to ggerganov/llama.cpp@398ede5efeb07b9adf9fbda7ea63f630d476a792
- fix: Missing LoRA adapter after API change by @shamitv in #1630
- fix(docker): Update Dockerfile BLAS options by @olivierdebauche in #1632
- fix(docker): Fix GGML_CUDA param by @olivierdebauche in #1633
- fix(docker): Update Dockerfile build options from `LLAMA_` to `GGML_` by @olivierdebauche in #1634
- feat: FreeBSD compatibility by @yurivict in #1635

## [0.2.84]

- feat: Update llama.cpp to ggerganov/llama.cpp@4730faca618ff9cee0780580145e3cbe86f24876
- fix: fix: Correcting run.sh filepath in Simple Docker implementation by @mashuk999 in #1626

## [0.2.83]

- feat: Update llama.cpp to ggerganov/llama.cpp@081fe431aa8fb6307145c4feb3eed4f48cab19f8
- feat: Add 'required' literal to ChatCompletionToolChoiceOption by @mjschock in #1597
- fix: Change repeat_penalty to 1.0 to match llama.cpp defaults by @ddh0 in #1590
- fix(docs): Update README.md typo by @ericcurtin in #1589
- fix(server): Use split_mode from model settings by @grider-withourai in #1594
- feat(ci): Dockerfile update base images and post-install cleanup by @Smartappli in #1530

## [0.2.82]

- feat: Update llama.cpp to ggerganov/llama.cpp@7fdb6f73e35605c8dbc39e9f19cd9ed84dbc87f2

## [0.2.81]

- feat: Update llama.cpp to ggerganov/llama.cpp@968967376dc2c018d29f897c4883d335bbf384fb
- fix(ci): Fix CUDA wheels, use LLAMA_CUDA instead of removed LLAMA_CUBLAS by @abetlen in 4fb6fc12a02a68884c25dd9f6a421cacec7604c6
- fix(ci): Fix MacOS release, use macos-12 image instead of removed macos-11 by @abetlen in 3a551eb5263fdbd24b36d7770856374c04e92788

## [0.2.80]

- feat: Update llama.cpp to ggerganov/llama.cpp@023b8807e10bc3ade24a255f01c1ad2a01bb4228
- fix(server): Fix bug in FastAPI streaming response where dependency was released before request completes causing SEGFAULT by @abetlen in 296304b60bb83689659883c9cc24f4c074dd88ff
- fix(server): Update default config value for embeddings to False to fix error in text generation where logits were not allocated by llama.cpp by @abetlen in bf5e0bb4b151f4ca2f5a21af68eb832a96a79d75
- fix(ci): Fix the CUDA workflow by @oobabooga in #1551
- docs: Update readme examples to use newer Qwen2 model by @jncraton in #1544

## [0.2.79]

- feat: Update llama.cpp to ggerganov/llama.cpp@9c77ec1d74874ee22bdef8f110e8e8d41389abf2
- feat(ci): Update workflows and pre-built wheels by @Smartappli in #1416
- feat: Add .close() method to Llama class to explicitly free model from memory by @jkawamoto in #1513
- feat: Support SPM infill by @CISC in #1492

## [0.2.78]

- feat: Update llama.cpp to ggerganov/llama.cpp@fd5ea0f897ecb3659d6c269ef6f3d833e865ead7
- fix: Avoid duplicate special tokens in chat formats by @CISC in #1439
- fix: fix logprobs when BOS is not present by @ghorbani in #1471
- feat: adding rpc_servers parameter to Llama class by @chraac in #1477

## [0.2.77]

- feat: Update llama.cpp to ggerganov/llama.cpp@bde7cd3cd949c1a85d3a199498ac98e78039d46f
- fix: string value kv_overrides by @abetlen in df45a4b3fe46e72664bda87301b318210c6d4782
- fix: Fix typo in Llama3VisionAlphaChatHandler by @abetlen in 165b4dc6c188f8fda2fc616154e111f710484eba
- fix: Use numpy recarray for candidates data, fixes bug with temp < 0 by @abetlen in af3ed503e9ce60fe6b5365031abad4176a3536b3
fix: Disable Windows+CUDA workaround when compiling for HIPBLAS by Engininja2 in #1493

## [0.2.76]

- feat: Update llama.cpp to ggerganov/llama.cpp@0df0aa8e43c3378975269a51f9b876c8692e70da
- feat: Improve Llama.eval performance by avoiding list conversion by @thoughtp0lice in #1476
- example: LLM inference with Ray Serve by @rgerganov in #1465

## [0.2.75]

- feat: Update llama.cpp to ggerganov/llama.cpp@13ad16af1231ab2d245d35df3295bcfa23de1305
- fix: segfault for models without eos / bos tokens by @abetlen in d99a6ba607a4885fb00e63e967964aa41bdbbbcb
- feat: add MinTokensLogitProcessor and min_tokens argument to server by @twaka in #1333
- misc: Remove unnecessary metadata lookups by @CISC in #1448

## [0.2.74]

- feat: Update llama.cpp to ggerganov/llama.cpp@b228aba91ac2cd9eb90e9d423ba1d0d20e0117e2
- fix: Enable CUDA backend for llava by @abetlen in 7f59856fa6f3e23f07e12fc15aeb9359dc6c3bb4
- docs: Fix typo in README.md by @yupbank in #1444

## [0.2.73]

- feat: Update llama.cpp to ggerganov/llama.cpp@25c6e82e7a1ad25a42b0894e87d9b5c557409516
- fix: Clear kv cache at beginning of image chat formats to avoid bug when image is evaluated first by @abetlen in ac55d0a175115d1e719672ce1cb1bec776c738b1

## [0.2.72]

- fix(security): Remote Code Execution by Server-Side Template Injection in Model Metadata by @retr0reg in b454f40a9a1787b2b5659cd2cb00819d983185df
- fix(security): Update remaining jinja chat templates to use immutable sandbox by @CISC in #1441

## [0.2.71]

- feat: Update llama.cpp to ggerganov/llama.cpp@911b3900dded9a1cfe0f0e41b82c7a29baf3a217
- fix: Make leading bos_token optional for image chat formats, fix nanollava system message by @abetlen in 77122638b4153e31d9f277b3d905c2900b536632
- fix: free last image embed in llava chat handler by @abetlen in 3757328b703b2cd32dcbd5853271e3a8c8599fe7

## [0.2.70]

- feat: Update llama.cpp to ggerganov/llama.cpp@c0e6fbf8c380718102bd25fcb8d2e55f8f9480d1
- feat: fill-in-middle support by @CISC in #1386
- fix: adding missing args in create_completion for functionary chat handler by @skalade in #1430
- docs: update README.md @eltociear in #1432
- fix: chat_format log where auto-detected format prints None by @balvisio in #1434
- feat(server): Add support for setting root_path by @abetlen in 0318702cdc860999ee70f277425edbbfe0e60419
- feat(ci): Add docker checks and check deps more frequently by @Smartappli in #1426
- fix: detokenization case where first token does not start with a leading space by @noamgat in #1375
- feat: Implement streaming for Functionary v2 + Bug fixes by @jeffrey-fong in #1419
- fix: Use memmove to copy str_value kv_override by @abetlen in 9f7a85571ae80d3b6ddbd3e1bae407b9f1e3448a
- feat(server): Remove temperature bounds checks for server by @abetlen in 0a454bebe67d12a446981eb16028c168ca5faa81
- fix(server): Propagate flash_attn to model load by @dthuerck in #1424

## [0.2.69]

- feat: Update llama.cpp to ggerganov/llama.cpp@6ecf3189e00a1e8e737a78b6d10e1d7006e050a2
- feat: Add llama-3-vision-alpha chat format by @abetlen in 31b1d95a6c19f5b615a3286069f181a415f872e8
- fix: Change default verbose value of verbose in image chat format handlers to True to match Llama by @abetlen in 4f01c452b6c738dc56eacac3758119b12c57ea94
- fix: Suppress all logs when verbose=False, use hardcoded fileno's to work in colab notebooks by @abetlen in f116175a5a7c84569c88cad231855c1e6e59ff6e
- fix: UTF-8 handling with grammars by @jsoma in #1415

## [0.2.68]

- feat: Update llama.cpp to ggerganov/llama.cpp@77e15bec6217a39be59b9cc83d6b9afb6b0d8167
- feat: Add option to enable flash_attn to Lllama params and ModelSettings by @abetlen in 22d77eefd2edaf0148f53374d0cac74d0e25d06e
- fix(ci): Fix build-and-release.yaml by @Smartappli in #1413

## [0.2.67]

- fix: Ensure image renders before text in chat formats regardless of message content order by @abetlen in 3489ef09d3775f4a87fb7114f619e8ba9cb6b656
- fix(ci): Fix bug in use of upload-artifact failing to merge multiple artifacts into a single release by @abetlen in d03f15bb73a1d520970357b702a9e7d4cc2a7a62

## [0.2.66]

- feat: Update llama.cpp to ggerganov/llama.cpp@8843a98c2ba97a25e93319a104f9ddfaf83ce4c4
- feat: Generic Chat Formats, Tool Calling, and Huggingface Pull Support for Multimodal Models (Obsidian, LLaVA1.6, Moondream) by @abetlen in #1147
- ci(fix): Workflow actions updates and fix arm64 wheels not included in release by @Smartappli in #1392
- ci: Add support for pre-built cuda 12.4.1 wheels by @Smartappli in #1388
- feat: Add support for str type kv_overrides by @abetlen in a411612b385cef100d76145da1fbd02a7b7cc894
- fix: Functionary bug fixes by @jeffrey-fong in #1385
- examples: fix quantize example by @iyubondyrev in #1387
- ci: Update dependabot.yml by @Smartappli in #1391

## [0.2.65]

- feat: Update llama.cpp to ggerganov/llama.cpp@46e12c4692a37bdd31a0432fc5153d7d22bc7f72
- feat: Allow for possibly non-pooled embeddings by @iamlemec in #1380

## [0.2.64]

- feat: Update llama.cpp to ggerganov/llama.cpp@4e96a812b3ce7322a29a3008db2ed73d9087b176
- feat: Add `llama-3` chat format by @andreabak in #1371
- feat: Use new llama_token_is_eog in create_completions by @abetlen in d40a250ef3cfaa8224d12c83776a2f1de96ae3d1
- feat(server): Provide ability to dynamically allocate all threads if desired using -1 by @sean-bailey in #1364
- ci: Build arm64 wheels by @gaby in 611781f5319719a3d05fefccbbf0cc321742a026
- fix: Update scikit-build-core build dependency avoid bug in 0.9.1 by @evelkey in #1370

## [0.2.63]

- feat: Update llama.cpp to ggerganov/llama.cpp@0e4802b2ecbaab04b4f829fde4a3096ca19c84b5
- feat: Add stopping_criteria to ChatFormatter, allow stopping on arbitrary token ids, fixes llama3 instruct by @abetlen in cc81afebf04d26ca1ac3cf72f23f18da6ab58588

## [0.2.62]

- feat: Update llama.cpp to ggerganov/llama.cpp@3b8f1ec4b18770531d0b1d792f3edf08254e4f0c
- feat: update grammar schema converter to match llama.cpp by @themrzmaster in #1353
- feat: add disable_ping_events flag by @khimaros in #1257
- feat: Make saved state more compact on-disk by @tc-wolf in #1296
- feat: Use all available CPUs for batch processing by @ddh0 in #1345

## [0.2.61]

- feat: Update llama.cpp to ggerganov/llama.cpp@ba5e134e073ec6837078c874aba44a702944a676
- fix: pass correct type to chat handlers for chat completion logprobs by @abetlen in bb65b4d76411112c6fb0bf759efd746f99ef3c6b
- feat: Add support for yaml based server configs by @abetlen in 060bfa64d529ade2af9b1f4e207a3937bbc4138f
- feat: Add typechecking for ctypes structure attributes by @abetlen in 1347e1d050fc5a9a32ffe0bb3e22858da28003bd

## [0.2.60]

- feat: Update llama.cpp to ggerganov/llama.cpp@75cd4c77292034ecec587ecb401366f57338f7c0
- fix: Always embed metal library by @abetlen in b3bfea6dbfb6ed9ce18f9a2723e0a9e4bd1da7ad
- fix: missing logprobs in response, incorrect response type for functionary by @abetlen in 1ae3abbcc3af7f4a25a3ffc40b246f18039565e8
- fix(docs): incorrect tool_choice example by @CISC in #1330

## [0.2.59]

- feat: Update llama.cpp to ggerganov/llama.cpp@ba0c7c70ab5b15f1f2be7fb0dfbe0366dda30d6c
- feat: Binary wheels for CPU, CUDA (12.1 - 12.3), Metal by @abetlen, @jllllll, and @oobabooga in #1247
- fix: segfault when logits_all=False by @abetlen in 8649d7671bd1a7c0d9cc6a5ad91c6ca286512ab3
- fix: last tokens passing to sample_repetition_penalties function by @ymikhailov in #1295

## [0.2.58]

- feat: Update llama.cpp to ggerganov/llama.cpp@ba0c7c70ab5b15f1f2be7fb0dfbe0366dda30d6c
- feat: add support for KV cache quantization options by @Limour-dev in #1307
- feat: Add logprobs support to chat completions by @windspirit95 in #1311
- fix: set LLAMA_METAL_EMBED_LIBRARY=on on MacOS arm64 by @bretello in #1289
- feat: Add tools/functions variables to Jinja2ChatFormatter, add function response formatting for all simple chat formats by @CISC in #1273
- fix: Changed local API doc references to hosted by by @lawfordp2017 in #1317

## [0.2.57]

- feat: Update llama.cpp to ggerganov/llama.cpp@ac9ee6a4ad740bc1ee484ede43e9f92b5af244c1
- fix: set default embedding pooling type to unspecified by @abetlen in 4084aabe867b8ec2aba1b22659e59c9318b0d1f3
- fix: Fix and optimize functionary chat handler by @jeffrey-fong in #1282
- fix: json mode for basic chat formats by @abetlen in 20e6815252d0efd9f015f7adbf108faaf36e3f3c

## [0.2.56]

- feat: Update llama.cpp to ggerganov/llama.cpp@c2101a2e909ac7c08976d414e64e96c90ee5fa9e
- feat(server): Add endpoints for tokenize, detokenize and count tokens by @felipelo in #1136
- feat: Switch embed to llama_get_embeddings_seq by @iamlemec in #1263
- fix: Fixed json strings grammar by blacklisting character control set by @ExtReMLapin in d02a9cf16ff88ad011e2eb1ce29f4d9400f13cd1
- fix: Check for existence of clip model path by @kejcao in #1264

## [0.2.55]

- feat: Update llama.cpp to ggerganov/llama.cpp@9731134296af3a6839cd682e51d9c2109a871de5
- docs: fix small typo in README: 'model know how' -> 'model knows how' by @boegel in #1244

## [0.2.54]

- feat: Update llama.cpp to ggerganov/llama.cpp@cb49e0f8c906e5da49e9f6d64a57742a9a241c6a
- docs: fix typo in README.md embeddings example by @iamlemec in #1232

## [0.2.53]

- feat: Update llama.cpp to ggerganov/llama.cpp@cb49e0f8c906e5da49e9f6d64a57742a9a241c6a
- fix: eos/bos_token set correctly for Jinja2ChatFormatter and automatic chat formatter by @CISC in #1230

## [0.2.52]

- feat: Update llama.cpp to ggerganov/llama.cpp@a33e6a0d2a66104ea9a906bdbf8a94d050189d91
- fix: Llava15ChatHandler (this function takes at least 4 arguments) by @abetlen in 8383a9e5620f5df5a88f62da16813eac200dd706

## [0.2.51]

- feat: Update llama.cpp to ggerganov/llama.cpp@c39373398803c669056304090050fe3f44b41bf9
- fix: Restore type hints for low-level api by @abetlen in 19234aa0dbd0c3c87656e65dd2b064665371925b

## [0.2.50]

- docs: Update Functionary OpenAI Server Readme by @jeffrey-fong in #1193
- fix: LlamaHFTokenizer now receives pre_tokens by @abetlen in 47bad30dd716443652275099fa3851811168ff4a

## [0.2.49]

- fix: module 'llama_cpp.llama_cpp' has no attribute 'c_uint8' in Llama.save_state by @abetlen in db776a885cd4c20811f22f8bd1a27ecc71dba927
- feat: Auto detect Mixtral's slightly different format by @lukestanley in #1214

## [0.2.48]

- feat: Update llama.cpp to ggerganov/llama.cpp@15499eb94227401bdc8875da6eb85c15d37068f7
- feat: Add Google's Gemma formatting via chat_format="gemma" by @alvarobartt in #1210
- feat: support minItems/maxItems in JSON grammar converter by @nopperl in 3921e10770996d95a9eb22c8248bacef39f69365
- fix: Update from_pretrained defaults to match hf_hub_download and pull to local cache folder by @abetlen in e6d6260a91b7831733f7d1f73c7af46a3e8185ed
- fix: Raise exceptions when llama model or context fails to load by @abetlen in dd22010e85265ae840c76ec835d67a29ed852722
- docs: Update README.md to fix pip install llama cpp server by @audip in #1187

## [0.2.47]

- feat: Update llama.cpp to ggerganov/llama.cpp@973053d8b0d04809836b3339a50f68d9c842de90

## [0.2.46]

- feat: Update llama.cpp to ggerganov/llama.cpp@ba2135ccae7462470b3865c6e41d2e1d734eac05
- feat: Pull models directly from huggingface by @abetlen in #1206
- feat(low-level-api): Improve API static type-safety and performance. Low level api functions are positional args only now. by @abetlen in #1205

## [0.2.45]

- feat: Update llama.cpp to ggerganov/llama.cpp@89febfed9322c8849520dc63c93ee4f5fd72556e

## [0.2.44]

- feat: Update llama.cpp to ggerganov/llama.cpp@4524290e87b8e107cc2b56e1251751546f4b9051
- fix: create_embedding broken response for input type str by @abetlen in 0ce66bc080fe537590b05b24bf442480bf2dd045
- fix: Use '\n' seperator for EventSourceResponse by @khimaros in #1188
- fix: Incorporate embedding pooling layer fixes by @iamlemec in #1194

## [0.2.43]

- feat: Update llama.cpp to ggerganov/llama.cpp@8084d554406b767d36b3250b3b787462d5dd626f
- feat: Support batch embeddings by @iamlemec in #1186
- fix: submodule kompute is not included in sdist by @abetlen in 7dbbfdecadebe7750be650d9409959640ff9a460
- fix: fix: Update openbuddy prompt format by @abetlen in 07a783779a62a4aac0b11161c7e0eb983ff215f8

## [0.2.42]

- feat: Update llama.cpp to ggerganov/llama.cpp@ea9c8e11436ad50719987fa23a289c74b7b40d40
- fix: sample idx off-by-one error for logit_processors by @lapp0 in #1179
- fix: chat formatting bugs in `chatml-function-calling` by @abetlen in 4b0e3320bd8c2c209e29978d0b21e2e471cc9ee3 and 68fb71b6a26a1e57331868f959b47ab4b87851e1

## [0.2.41]

- feat: Update llama.cpp to ggerganov/llama.cpp@895407f31b358e3d9335e847d13f033491ec8a5b
- fix: Don't change order of json schema object properties in generated grammar unless prop_order is passed by @abetlen in d1822fed6b706f38bd1ff0de4dec5baaa3cf84fa

## [0.2.40]

- feat: Update llama.cpp to ggerganov/llama.cpp@3bdc4cd0f595a6096cca4a64aa75ffa8a3503465
- feat: Generic chatml Function Calling using chat_format="chatml-function-calling"` by @abetlen in #957
- fix: Circular dependancy preventing early Llama object free by @notwa in #1176
- docs: Set the correct command for compiling with syscl support by @akarshanbiswas in #1172
- feat: use gpu backend for clip if available by @iamlemec in #1175

## [0.2.39]

- feat: Update llama.cpp to ggerganov/llama.cpp@b08f22c882a1443e6b97081f3ce718a4d1a741f8
- fix: Fix destructor logging bugs by using llama_log_callback to avoid suppress_stdout_stderr by @abetlen in 59760c85eddc72dfcc1839f43760ef72c23d6874

## [0.2.38]

- feat: Update llama.cpp to ggerganov/llama.cpp@1cfb5372cf5707c8ec6dde7c874f4a44a6c4c915
- feat: Add speculative decoding by @abetlen in #1120
- fix: Pass raise_exception and add_generation_prompt to jinja2 chat template by @abetlen in 078cca0361bf5a94d2cf52ed04980d20e32d6f95

## [0.2.37]

- feat: Update llama.cpp to ggerganov/llama.cpp@fea4fd4ba7f6b754ac795387b275e1a014a77bde
- feat: Automatically set chat format from gguf by @abetlen in #1110

## [0.2.36]

- feat: Update llama.cpp to ggerganov/llama.cpp@2aed77eb06a329f0d82bb1c467f4244904d4073f
- feat: Add mistral instruct chat format as "mistral-instruct" by @Rafaelblsilva in #799

## [0.2.35]

- feat: Update llama.cpp to ggerganov/llama.cpp@d2f650cb5b04ee2726663e79b47da5efe196ce00

## [0.2.34]

- feat: Update llama.cpp to ggerganov/llama.cpp@6db2b41a76ee78d5efdd5c3cddd5d7ad3f646855
- feat: Add json schema mode by @abetlen in #1122

## [0.2.33]

- feat: Update llama.cpp to ggerganov/llama.cpp@faa3526a1eba458120987ed8269e5616385a76f4
- feat(server): include llama-cpp-python version in openapi spec by @abetlen in cde7514c3d28e6d52f272614e9957208c344dde5
- fix: use both eos and bos tokens as stop sequences for hf-tokenizer-config chat format. by @abetlen in 5b982d0f8c6f35242c8862ffdce00e17cea0b44f
- fix: GGUF metadata KV overrides, re #1011 by @phiharri in #1116
- fix: llama_log_set should be able to accept null pointer by @abetlen in c970d41a85381fd55235136f123422df0bf0c7e7

## [0.2.32]

- feat: Update llama.cpp to ggerganov/llama.cpp@504dc37be8446fb09b1ede70300250ad41be32a2
- fix: from_json_schema oneof/anyof bug by @jndiogo in d3f5528ca8bcb9d69d4f27e21631e911f1fb9bfe
- fix: pass chat handler not chat formatter for huggingface autotokenizer and tokenizer_config formats by @abetlen in 24f39454e91cf5dddbc4b6041aead4accc7c7a2d
- feat: Add add_generation_prompt option for jinja2chatformatter by @abetlen in 7f3209b1eb4ad3260ba063801fab80a8c25a2f4c
- feat: Add Jinja2ChatFormatter by @abetlen in be09318c26add8674ce494ae7cc480cce72a4146
- feat: Expose gguf model metadata in metadata property by @abetlen in 5a34c57e5479e50c99aba9b38218cc48e6560b81

## [0.2.31]

- feat: Update llama.cpp to ggerganov/llama.cpp@a5cacb22b2114fd9adf61c00cbb237384d86bced
- fix: Mirostat sampling now passes correct type to ctypes and tracks state during generation by @abetlen in 3babe3512cb95743108f2b595210c38ed6f1b904
- fix: Python3.8 support in server by @abetlen in 141293a75b564a8699e0acba1da24d9aa1cf0ab1

## [0.2.30]

- feat: Update llama.cpp to ggerganov/llama.cpp@57e2a7a52a819883f40dada8a2edc24ecf48186b
- feat(server): Add ability to load chat format from huggingface autotokenizer or tokenizer_config.json files by @abetlen in b8fc1c7d83ad4a9207c707ba1d954fe580286a01
- feat: Integration of Jinja2 Templating for chat formats by @teleprint-me in #875
- fix: Offload KQV by default by @abetlen in 48c3b77e6f558a9899de0e1155c7dc0c7958d8e8
- fix: Support Accept text/event-stream in chat and completion endpoints, resolves #1083 by @aniljava in #1088
- fix(cli): allow passing n_ctx=0 to openAI API server args to use model n_ctx_train field per #1015 by @K-Mistele in #1093

## [0.2.29]

- feat: Update llama.cpp to ggerganov/llama.cpp@4483396751c79dea540808b9cb9238245d06da2b
- feat: Add split_mode option by @abetlen in 84615adbc6855c8384807c42f0130f9a1763f99d
- feat: Implement GGUF metadata KV overrides by @phiharri in #1011
- fix: Avoid "LookupError: unknown encoding: ascii" when open() called in a destructor by @yieldthought in #1012
- fix: Fix low_level_api_chat_cpp example to match current API by @aniljava in #1086
- fix: Fix Pydantic model parsing by @DeNeutoy in #1087

## [0.2.28]

- feat: Update llama.cpp to ggerganov/llama.cpp@6efb8eb30e7025b168f3fda3ff83b9b386428ad6
- feat: Add ability to pass in penalize_nl param by @shankinson in #1068
- fix: print_grammar to stderr by @turian in #1052

## [0.2.27]

- feat: Update llama.cpp to ggerganov/llama.cpp@b3a7c20b5c035250257d2b62851c379b159c899a
- feat: Add `saiga` chat format by @femoiseev in #1050
- feat: Added `chatglm3` chat format by @xaviviro in #1059
- fix: Correct typo in README.md by @qeleb in (#1058)

## [0.2.26]

- feat: Update llama.cpp to ggerganov/llama.cpp@f6793491b5af6da75edad34d6f503ef86d31b09f

## [0.2.25]

- feat(server): Multi model support by @D4ve-R in #931
- feat(server): Support none defaulting to infinity for completions by @swg in #111
- feat(server): Implement openai api compatible authentication by @docmeth2 in #1010
- fix: text_offset of multi-token characters by @twaka in #1037
- fix: ctypes bindings for kv override by @phiharri in #1011
- fix: ctypes definitions of llama_kv_cache_view_update and llama_kv_cache_view_free. by @e-c-d in #1028

## [0.2.24]

- feat: Update llama.cpp to ggerganov/llama.cpp@0e18b2e7d0b5c0a509ea40098def234b8d4a938a
- feat: Add offload_kqv option to llama and server by @abetlen in 095c65000642a3cf73055d7428232fb18b73c6f3
- feat: n_ctx=0 now uses the n_ctx_train of the model by @DanieleMorotti in #1015
- feat: logits_to_logprobs supports both 2-D and 3-D logits arrays by @kddubey in #1002
- fix: Remove f16_kv, add offload_kqv fields in low level and llama apis by @brandonrobertz in #1019
- perf: Don't convert logprobs arrays to lists by @kddubey in #1021
- docs: Fix README.md functionary demo typo by @evelynmitchell in #996
- examples: Update low_level_api_llama_cpp.py to match current API by @jsoma in #1023

## [0.2.23]

- Update llama.cpp to ggerganov/llama.cpp@948ff137ec37f1ec74c02905917fa0afc9b97514
- Add qwen chat format by @yhfgyyf in #1005
- Add support for running the server with SSL by @rgerganov in #994
- Replace logits_to_logprobs implementation with numpy equivalent to llama.cpp by @player1537 in #991
- Fix UnsupportedOperation: fileno in suppress_stdout_stderr by @zocainViken in #961
- Add Pygmalion chat format by @chiensen in #986
- README.md multimodal params fix by @zocainViken in #967
- Fix minor typo in README by @aniketmaurya in #958

## [0.2.22]

- Update llama.cpp to ggerganov/llama.cpp@8a7b2fa528f130631a5f43648481596ab320ed5a
- Fix conflict with transformers library by kddubey in #952

## [0.2.21]

- Update llama.cpp to ggerganov/llama.cpp@64e64aa2557d97490b2fe1262b313e2f4a1607e3
- Make building llava optional by setting `CMAKE_ARGS="-DLLAVA_BUILD=OFF"` and using `LLAVA_CPP_LIB` to specify alternative path to shared library by @abetlen in e3941d9c674dbd9891dc3ceda390daeb21f05fd1

## [0.2.20]

- Update llama.cpp to ggerganov/llama.cpp@b38a16dfcff88d547f78f52d1bea31b84a05aff7
- Add `zephyr` chat format by @fakerybakery in #938
- Add `baichuan` chat format by @caiyesd in #938
- Add `baichuan-2` chat format by @caiyesd in #936
- Improve documentation for server chat formats by @jooray in #934
- Fix typo in README by @antonvice in 940
- Fix typo in the Open Orca chat format by @gardner in #947

## [0.2.19]

- Update llama.cpp to ggerganov/llama.cpp@0b871f1a04ef60e114bbe43004fd9c21114e802d
- Fix #569: stop parameter in chat completion api should accept str by @abetlen in 128dc4731fa846ead7e684a137ca57d8931b8899
- Document server host and port parameters by @jamesbraza in #768
- Do not set grammar to None when initializing LlamaGrammar by @mthuurne in #834
- Add mistrallite, intel, and openchat formats by @fakerybakery in #927
- Add support for min_p parameter by @tk-master in #921
- Fix #929: tokenizer adding leading space when generating from empty prompt by @abetlen in a34d48014192771d2e308a76c22f33bc0318d983
- Fix low level api example by @zocainViken in #925
- Fix missing package in openblas docker image by @ZisisTsatsas in #920

## [0.2.18]

- Update llama.cpp to ggerganov/llama.cpp@6bb4908a17150b49373b5f977685b2e180a04f6f

## [0.2.17]

- Update llama.cpp to ggerganov/llama.cpp@df9d1293defe783f42bc83af732d3c670552c541
- Hotfix: Set `CUDA_ARCHITECTURES=OFF` for `llava_shared` target on Windows by @abetlen in 4388f3341413110217b98c4f097ac5c590bdf40b

## [0.2.16]

- Update llama.cpp to ggerganov/llama.cp@a75fa576abba9d37f463580c379e4bbf1e1ad03c
- Add `set_seed` to `Llama` class by @abetlen in fd41ed3a908761d286102a019a34c2938a15118d
- Fix server doc arguments by @kjunggithub in #892
- Fix response_format handler in llava chat handler by @abetlen in b62c44983921197ed10a7d29dc4ba920e9979380
- Fix default max_tokens, chat completion is now unlimited (to context length) and completion is 16 tokens to match OpenAI defaults by @abetlen in e7962d2c733cbbeec5a37392c81f64185a9a39e8
- Fix json_schema_to_gbnf helper so that it takes a json schema string as input instead by @abetlen in faeae181b1e868643c0dc28fcf039f077baf0829
- Add support for $ref and $def in json_schema_to_gbnf to handle more complex function schemas by @abetlen in 770df344369c0630df1be14be9f9e301e7c56d24
- Update functionary chat handler for new OpenAI api by abetlen in 1b376c62b775b401653facf25a519d116aafe99a
- Fix add default stop sequence to chatml chat format by @abetlen in b84d76a844149216d511cfd8cdb9827148a1853c
- Fix sampling bug when logits_all=False by @abetlen in 6f0b0b1b840af846938ed74d0e8170a91c40e617

## [0.2.15]

- Update llama.cpp to ggerganov/llama.cpp@0a7c980b6f94a049cb804573df2d8092a34df8e4
- Add support for Llava1.5 multimodal models by @damian0815 and @abetlen in #821
- Update OpenAI API compatibility to match dev day update by @abetlen in #821
- Add seed parameter to completion and chat_completion functions of Llama class by @abetlen in 86aeb9f3a14808575d2bb0076e6acb4a30907e6a
- Add JSON mode support to constrain chat completion to JSON objects by @abetlen in b30b9c338bf9af316d497ea501d39f5c246900db

## [0.2.14]

- Update llama.cpp to ggerganov/llama.cpp@f0b30ef7dc1360922ccbea0a8cd3918ecf15eaa7
- Add support for Huggingface Autotokenizer Chat Formats by @bioshazard and @abetlen in #790 and bbffdaebaa7bb04b543dbf683a07276087251f86
- Fix llama-2 chat format by @earonesty in #869
- Add support for functionary chat format by @abetlen in #784
- Migrate inference from deprecated `llama_eval`API to `llama_batch` and `llama_decode` by @abetlen in #795

## [0.2.13]

- Update llama.cpp to ggerganov/llama.cpp@51b2fc11f7f605fff49725a4540e9a6ef7b51b70
- Fix name 'open' is not defined exception when deleting model by @abetlen in 011b95d7f34cbfc528af75a892757bd9a20838ab
- Fix tokenization of special characters by @antoine-lizee in #850

## [0.2.12]

- Update llama.cpp to ggerganov/llama.cpp@50337961a678fce4081554b24e56e86b67660163
- Fix missing `n_seq_id` in `llama_batch` by @NickAlgra in #842
- Fix for shared libraries on Windows that start with `lib` prefix by @sujeendran in #848
- Fix exception raised in `__del__` when freeing models by @cebtenzzre in #846
- Performance improvement for logit bias by @zolastro in #851
- Fix suffix check arbitrary code execution bug by @mtasic85 in #854
- Fix typo in `function_call` parameter in `llama_types.py` by @akatora28 in #849
- Fix streaming not returning `finish_reason` by @gmcgoldr in #798
- Fix `n_gpu_layers` check to allow values less than 1 for server by @hxy9243 in #826
- Supppress stdout and stderr when freeing model by @paschembri in #803
- Fix `llama2` chat format by @delock in #808
- Add validation for tensor_split size by @eric1932 #820
- Print stack trace on server error by @abetlen in d6a130a052db3a50975a719088a9226abfebb266
- Update docs for gguf by @johnccshen in #783
- Add `chatml` chat format by @abetlen in 305482bd4156c70802fc054044119054806f4126

## [0.2.11]

- Fix bug in `llama_model_params` object has no attribute `logits_all` by @abetlen in d696251fbe40015e8616ea7a7d7ad5257fd1b896

## [0.2.10]

- Fix bug 'llama_model_params' object has no attribute 'embedding' by @abetlen in 42bb721d64d744242f9f980f2b89d5a6e335b5e4

## [0.2.9]

- Fix critical bug in pip installation of v0.2.8 due to `.git` directory in ac853e01e1a217a578080a4e1b851d2d08450adf

## [0.2.8]

- Update llama.cpp to ggerganov/llama.cpp@40e07a60f9ce06e79f3ccd4c903eba300fb31b5e
- Add configurable chat formats by @abetlen in #711
- Fix rope scaling bug by @Josh-XT in #767
- Fix missing numa parameter in server by @abetlen in d9bce17794d0dd6f7962d10aad768fedecf3ab89

## [0.2.7]

- Update llama.cpp to ggerganov/llama.cpp@a98b1633d5a94d0aa84c7c16e1f8df5ac21fc850
- Install required runtime dlls to package directory on windows by @abetlen in 8d75016549e2ff62a511b1119d966ffc0df5c77b
- Add openai-processing-ms to server response header by @Tradunsky in #748
- Bump minimum version of scikit-build-core to 0.5.1 to fix msvc cmake issue by @abetlen in 1ed0f3ebe16993a0f961155aa4b2c85f1c68f668
- Update `llama_types.py` to better match the openai api, old names are aliased to new ones by @abetlen in dbca136feaaf7f8b1182c4c3c90c32918b1d0bb3

## [0.2.6]

- Update llama.cpp to 80291a1d02a07f7f66666fb576c5b1e75aa48b46

## [0.2.5]

- Fix docker images missing starlette-context dependency by @abetlen in 22917989003c5e67623d54ab45affa1e0e475410
- Fix loading dll in Windows Isolation Containers by @abetlen in 847466562573191efa655753d9252f308c4fbdb0
- Fix build issue on m1 macs by @abetlen in dbd3a6d1ed8416a8fd800127251e730153afa305
- Update docs to gguf and add hw acceleration docs for server by @jasonacox in #688

## [0.2.4]

- Add NUMA support. **NOTE** low level api users must call llama_backend_init at the start of their programs by abetlen in f4090a0bb2a2a25acfe28d31c82cc1aa273bedee
- Fix tensor_split server cli argument by @abetlen in c4c440ba2dc86d9de728a751311fdd1c8e3756fa
- Made all `Llama` init parameters into keyword-only parameters by @abetlen in c8f9b8a734b5b040379bbd93995ba177affab1fe
- Added server params for `low_vram`, `main_gpu`, `lora_base`, and `lora_path` by @abetlen in 2920c4bf7ee1412d6bba7846e0e1b7ef6d34043b
- Removed server params for `rms_norm_eps` and `n_gqa` by @abetlen in 2920c4bf7ee1412d6bba7846e0e1b7ef6d34043b
- Fix boolean cli options by @abetlen in c999325e8e4507f6c6249dd2fb8de7f8bf57f71e and 0449d29b9f940e437231a07b9d56550226558bac
- Silence Pydantic Settings warnings about `model_alias` setting by @earonesty in #705

## [0.2.3]

- Update llama.cpp to ggerganov/llama.cpp@71ca2fad7d6c0ef95ef9944fb3a1a843e481f314
- Add X-Request-ID request header for mirroring custom IDs by @devrimcavusoglu in #703
- Add pyproject extra for scikit-build-core to ensure compatible pathspec version by @abetlen in 6cfc54284b99ef1bff8193e2d5e483dbd89ada02
- Fix issue with Literal and Optional cli arguments not working by @abetlen in #702

## [0.2.2]

- Fix bug in pip install of v0.2.1 due to scikit-build-core removing all `.metal` files in the source distribution (see #701)

## [0.2.1]

- Fix bug in pip install of v0.2.0 due to .git folder being included in the source distribution (see #701)

## [0.2.0]

- Migrated to scikit-build-core build system by @abetlen in #499
- Use `numpy` views for `LogitsProcessor` and `StoppingCriteria` instead of python lists by @abetlen in #499
- Drop support for end-of-life Python3.7 by @abetlen in #499
- Convert low level `llama.cpp` constants to use basic python types instead of `ctypes` types by @abetlen in #499

## [0.1.85]

- Add `llama_cpp.__version__` attribute by @janvdp in #684
- Fix low level api examples by @jbochi in #680

## [0.1.84]

- Update llama.cpp

## [0.1.83]

- Update llama.cpp

## [0.1.82]

- Update llama.cpp

## [0.1.81]

- Update llama.cpp

## [0.1.80]

- Update llama.cpp

## [0.1.79]

- GGUF Support (breaking change requiring new model format)

## [0.1.78]

- Grammar based sampling via LlamaGrammar which can be passed to completions
- Make n_gpu_layers == -1 offload all layers

## [0.1.77]

- (llama.cpp) Update llama.cpp add support for LLaMa 2 70B
- (server) Add temporary n_gqa and rms_norm_eps parameters required for LLaMa 2 70B

## [0.1.76]

- (llama.cpp) Update llama.cpp add support for LLaMa 2 70B

## [0.1.75]

- Update llama.cpp

## [0.1.74]

- (server) OpenAI style error responses

## [0.1.73]

- (server) Add rope parameters to server settings

## [0.1.72]

- (llama.cpp) Update llama.cpp added custom_rope for extended context lengths

## [0.1.71]

- (llama.cpp) Update llama.cpp

- (server) Fix several pydantic v2 migration bugs

## [0.1.70]

- (Llama.create_completion) Revert change so that `max_tokens` is not truncated to `context_size` in `create_completion`
- (server) Fixed changed settings field names from pydantic v2 migration

## [0.1.69]

- (server) Streaming requests can are now interrupted pre-maturely when a concurrent request is made. Can be controlled with the `interrupt_requests` setting.
- (server) Moved to fastapi v0.100.0 and pydantic v2
- (docker) Added a new "simple" image that builds llama.cpp from source when started.
- (server) performance improvements by avoiding unnecessary memory allocations during sampling

## [0.1.68]

- (llama.cpp) Update llama.cpp

## [0.1.67]

- Fix performance bug in Llama model by pre-allocating memory tokens and logits.
- Fix bug in Llama model where the model was not free'd after use.

## [0.1.66]

- (llama.cpp) New model API

- Performance issue during eval caused by looped np.concatenate call
- State pickling issue when saving cache to disk

## [0.1.65]

- (llama.cpp) Fix struct misalignment bug

## [0.1.64]

- (llama.cpp) Update llama.cpp
- Fix docs for seed. Set -1 for random.

## [0.1.63]

- (llama.cpp) Add full gpu utilisation in CUDA
- (llama.cpp) Add get_vocab
- (llama.cpp) Add low_vram parameter
- (server) Add logit_bias parameter

## [0.1.62]

- Metal support working
- Cache re-enabled

## [0.1.61]

- Fix broken pip installation

## [0.1.60]

NOTE: This release was deleted due to a bug with the packaging system that caused pip installations to fail.

- Truncate max_tokens in create_completion so requested tokens doesn't exceed context size.
- Temporarily disable cache for completion requests

## [v0.1.59]

- (llama.cpp) k-quants support
- (server) mirostat sampling parameters to server
- Support both `.so` and `.dylib` for `libllama` on MacOS

## [v0.1.58]

- (llama.cpp) Metal Silicon support

## [v0.1.57]

- (llama.cpp) OpenLlama 3B support

## [v0.1.56]

- (misc) Added first version of the changelog
- (server) Use async routes
- (python-api) Use numpy for internal buffers to reduce memory usage and improve performance.
- (python-api) Performance bug in stop sequence check slowing down streaming.
