---
title: Llama Speculative Decoding
module_name: llama_cpp.llama_speculative
source_file: llama_cpp/llama_speculative.py
last_updated: 2026-12-31
version_target: "latest"
---

# Llama Speculative Decoding

[Choose an engine](#implementation-status) · [Quick start](#recommended-entry-point) · [Settings](#specconfig) · [Tuning](#benchmarking-and-tuning) · [API reference](#data-classes-and-interfaces)

## Overview

A draft engine predicts several tokens and the target checks them in one
batch. If the draft proposes `A B C` and the target selects `A B X`,
generation keeps `A B` and continues from `X`.

## Implementation Status

Choose by the files you have. Pass **one** configuration to
`Llama(speculative=...)`. All current engines use one sequence (`seq_id=0`).

| Available model or workload | `SpeculativeType` | Draft file |
| --- | --- | --- |
| [Built-in NextN heads](#built-in-target-mtp-heads) | `DRAFT_MTP` | Omit `draft_model_path` |
| [Separate MTP or Gemma assistant](#external-mtp-gguf) | `DRAFT_MTP` | Matching assistant GGUF |
| [DFlash family, automatic detection](#dflash-dflash2-and-dspark-engine) | `DRAFT_DFLASH` | Matching draft GGUF |
| [Require a specific head](#variant-detection-and-execution) | `DRAFT_DFLASH2`, `DRAFT_DSPARK` or `DRAFT_LILICORR` | Matching draft GGUF |
| [Repetitive text or code](#n-gram-map-engines) | `NGRAM_MAP_K` or `NGRAM_MAP_K4V` | None |

[EAGLE3 and DFly2](#speculativetype) are **unsupported in Python**.
`SpecConfig.validate()` rejects both before model loading.

**Using images?** Start with [Qwen MTP](../examples/vision/vision-qwen.md#mtp-image-chat)
or [Inkling 2 Mini with DFlash2 or DSpark](../examples/vision/vision-inkling2.md).
Both workflows need a compatible projector.

## Recommended Entry Point

This example uses a target GGUF with built-in MTP heads. For another engine,
replace `config` with one of the configurations below and use its matching target.

```python
from contextlib import closing

from llama_cpp import Llama
from llama_cpp.llama_speculative import SpecConfig, SpeculativeType

config = SpecConfig(spec_type=SpeculativeType.DRAFT_MTP, draft_n_max=2)

with closing(Llama(
    model_path="path/to/target-with-mtp.gguf",
    n_ctx=4096,
    n_batch=512,
    n_gpu_layers="all",
    speculative=config,
)) as llm:
    result = llm.create_completion(
        "Write a Python function to merge two sorted lists.\n",
        temperature=0.7,
        seed=17,
        max_tokens=256,
    )
    print(result["choices"][0]["text"])
    stats = llm.last_speculative_stats
    print("Accepted / verified:", stats["accepted"], "/", stats["verified"])
    print("Output tokens/s:", stats["generation_tokens_per_second"])
```

To measure speedup, repeat the request with `speculative=None` and compare
[wall time and throughput](#benchmarking-and-tuning).

## MTP Engine

`LlamaMTPDecoding` creates a dedicated draft context in both modes.
Choose the mode with `draft_model_path` when constructing `SpecConfig`.

### Built-in target MTP heads

Use the [example above](#recommended-entry-point) for built-in heads.
Omitting `draft_model_path` enables MTP tensor loading on the target.
Start with a short proposal and check how often the target accepts later
positions before increasing `draft_n_max`.

### External MTP GGUF

```python
config = SpecConfig(
    spec_type=SpeculativeType.DRAFT_MTP,
    draft_model_path="path/to/assistant.gguf",
    draft_n_max=2,
    draft_n_gpu_layers="all",
)
```

The target and assistant must have compatible vocabularies and matching
`n_embd_nextn()` widths. Gemma 4 detects shared KV automatically. For
[Qwen4](../../../examples/vision_qwen4/README.md), supply any target PLE
shards through `Llama(model_shards=...)` and draft shards through
`SpecConfig(draft_model_shards=...)`.

<details>
<summary>How MTP passes hidden states between the target and draft</summary>

### Lifecycle

After each synchronized target decode, MTP feeds each token and the
previous token's hidden state to the draft context. The first token uses
the pending state from the preceding batch. Gemma 4's shared-KV assistant
skips this catch-up step and keeps the selected target rows.

The draft restores its temporary branch before verification. On rejection,
both contexts keep the anchor and the accepted prefix.

### Device hidden-state transfer

Single-head MTP can read compatible device rows directly. Shared KV,
chained heads and unsupported backends use host transfer. Set
`LLAMA_MTP_DEV=0` before loading to force the host path.

Device capture leaves `get_embeddings_nextn()` and `get_embeddings_nextn_ith()`
unchanged. For an owned copy, use `get_embeddings_nextn_rows(row0, n_rows)`.
Consume borrowed rows before the next target decode.

### Lower-level embedding processing

Use `n_embd_inp()` for media inputs and `n_embd_nextn()` for hidden states.
On Qwen4-35B-A3B, `n_embd_out()` is 2,048 while a NextN row holds 8,192
floats. Preserve all four position planes for M-RoPE inputs.

</details>

## DFlash, DFlash2, and DSpark Engine

`LlamaDFlashDecoding` needs a separate draft GGUF. All four variants
share this class. The draft file determines the head in automatic mode.

```python
config = SpecConfig(
    spec_type=SpeculativeType.DRAFT_DFLASH,
    draft_model_path="path/to/draft.gguf",
    draft_n_max=7,
    draft_p_min=0.0,
    draft_n_gpu_layers="all",
)
```

### Variant detection and execution

`DRAFT_DFLASH` detects the variant from the GGUF. Inspect
`llm.speculative.resolved_type` after loading. An explicit variant such as
`DRAFT_DFLASH2` raises `ValueError` if the file contains a different head.

| Loaded head | `draft_p_min` filters | Maximum proposal |
| --- | --- | --- |
| DFlash v1 | Top-token probability | Block size − 1 |
| DFlash2 or LiliCorr | Selected transition probability | Block size − 1 |
| DSpark | Predicted acceptance confidence | Block size − 1, or the full block when sampling from the anchor |

Start with `draft_p_min=0`. DSpark requires zero if the draft lacks a
confidence head. DFlash2 and LiliCorr select tokens from a transition
table, so `draft_backend_sampling` has no effect on their selection.

[DFlash2 walkthrough](../examples/dflash2-speculative-decoding.md) · [DSpark example](../examples/speculative-decoding.md#run-a-dspark-sidecar)

<details>
<summary>How the draft reads target features and when it uses the device</summary>

### Lifecycle

The draft encodes target features into its KV cache and predicts a block
in one non-causal pass. The trained limit caps `draft_n_max` and
`draft_n_min`. The engine filters by confidence, discards short proposals,
then applies the per-call `n_max` limit. This last cap can shorten the
returned prefix without reducing the work of decoding the block.

- **DFlash2 and LiliCorr** select the strongest transition from the previous
  candidate index, starting at zero. The threshold applies to that row's
  normalized transition probabilities.
- **LiliCorr** always decodes the full trained block. Every noise token
  receives the preceding position's projected feature.
- **Inkling 2 DSpark** with `dflash.has_markov_context` uses the preceding
  projected state only at the anchor. The other noise rows get zero state.

### Target feature selection

The draft selects layers from `0` through `target_model.n_layer()` inclusive.
The last index selects the input to the output head. Missing
`dflash.target_feature_tap` defaults to `layer_input`. Some Qwen4 drafts
request `attn_input`. Unknown taps or unavailable attention inputs raise
`ValueError` during loading.

### Device feature transfer

With `verbose=True`, check for `target_features=device` or
`target_features=host`. Device transfer requires increasing layer IDs,
a backend that can read [device feature rows](LlamaBatch.md#device-feature-rows)
and native draft rollback without feature replay. LiliCorr uses host
transfer. Set `LLAMA_DFLASH_DEV=0` before loading to
[compare the host path](../examples/speculative-decoding.md#compare-host-and-device-feature-transfer).

</details>

## N-gram Map Engines

Use verified token history when the prompt or output repeats. No draft
weights are required.

```python
config = SpecConfig(
    spec_type=SpeculativeType.NGRAM_MAP_K,
    ngram_size_n=8,   # match the last eight tokens
    ngram_size_m=16,  # propose up to sixteen more
)
```

### K mode

`NGRAM_MAP_K` follows the latest valid match and shortens previously
rejected continuations. It keeps all matching positions unless capped.
`ngram_min_hits` has no effect in this mode.

### Server configuration

```bash
python -m llama_cpp.server --model /path/to/model/target.gguf \
  --draft_model ngram-map-k --draft_model_num_pred_tokens 10
```

The server accepts `ngram-map-k` and uses a fixed three-token key.
`--draft_model_num_pred_tokens` sets `ngram_size_m` and defaults to 10.
Omit `--draft_model` to disable speculative decoding.
The [server setting](../features/multi-model.md#per-model-settings) `--load_mtp true`
loads built-in MTP weights only. To generate with MTP, use the Python
`SpecConfig` API described on this page.

### K4V mode

`NGRAM_MAP_K4V` keeps the last four complete continuations per key by
default. `ngram_min_hits` counts **all observations for that key**.
The most frequent continuation must then occur at least twice as often
as all alternatives combined. With `ngram_min_hits=3`, `A, A, B` qualifies
and `A, B, C` does not.

Keep `ngram_min_hits` at or below the per-key cap. If complete matches
are rare, try a shorter `ngram_size_m`.

### Direct construction

<details>
<summary>Compare constructor defaults with the SpecConfig factory</summary>

`LlamaNGramMapDecoding` implements `LlamaSpecEngine` directly. Construct it
without a target context or use the [factory example](#create_spec_engineconfig).

| Constructor argument | Direct default | Corresponding `SpecConfig` field |
| --- | --- | --- |
| `ngram_size` | `3` | `ngram_size_n` (12) |
| `num_pred_tokens` | `10` | `ngram_size_m` (48) |
| `spec_type` | `NGRAM_MAP_K` | Select `NGRAM_MAP_K` or `NGRAM_MAP_K4V` explicitly. |
| `min_hits` | `2` | `ngram_min_hits` (1), used only by K4V |
| `max_entries_per_key` | `None` | `ngram_max_entries_per_key` |
| `sync_check_tokens` | `16` | Direct construction only. Controls how much recent history to compare when detecting an append. |

</details>

### Hybrid and recurrent targets

Keep `ctx_checkpoints > 0` for n-grams. Model-backed engines can use
`ctx_checkpoints=0` only when the target has native recurrent rollback
slots and the draft can follow its rollback. Otherwise generation raises
`RuntimeError`. See [hybrid checkpoints](../features/caching.md#hybrid-checkpoints-and-cache-misses).

## `SpeculativeType`

**Use enum members in Python and string aliases in configuration files.**
`SpeculativeType` follows [`common_speculative_type`](../../../vendor/llama.cpp/common/common.h).
Numeric IDs can change when llama.cpp inserts a mode.

| Task | Example |
| --- | --- |
| Select a mode | `config = SpecConfig(spec_type=SpeculativeType.DRAFT_DFLASH)` |
| Parse an alias | `SpeculativeType.from_str("dflash")` returns `SpeculativeType.DRAFT_DFLASH`. Unknown names raise `ValueError`. |
| Save the canonical name | `config.spec_type.to_str()` returns `"draft-dflash"` for this mode. |

> **Upgrading to 0.4.13** — Inserting `DRAFT_DFLY` shifted the previous
> IDs 4–12 up by one. For example, ID 5 now selects DFlash instead of DSpark.
> Old numeric settings and pickles can silently select a different engine.
> Before upgrading, use the original version to export each mode with
> `spec_type.to_str()`. Rebuild the configuration with `SpeculativeType.from_str()`
> and recreate any saved `Llama` objects. New pickles store the enum member name.

`is_draft()`, `is_ngram()` and `is_dflash_family()` classify an enum value.
`is_dflash()` matches only `DRAFT_DFLASH`. Family membership does not
guarantee engine support.

| Unsupported draft mode | Canonical name | Other accepted aliases | Missing implementation |
| --- | --- | --- | --- |
| `DRAFT_EAGLE3` | `draft-eagle3` | `eagle3` | EAGLE3 engine |
| `DRAFT_DFLY` | `draft-dfly` | `dfly`, `dfly2`, `draft-dfly2` | [C++ bridge](LlamaCppBindings.md#dfly2-bridge-todo) and HY4 Flash DFly2 engine |

Both modes return `True` from `is_draft()` and `False` from `is_dflash_family()`.
Use `is_eagle3()` or `is_dfly()` to distinguish them. `DRAFT_SIMPLE`,
`NGRAM_SIMPLE`, `NGRAM_MOD` and `NGRAM_CACHE` also lack Python engines.
`COUNT` is a sentinel.

## `SpecConfig`

`SpecConfig` is a mutable Python dataclass. Its constructor accepts all
fields below as keyword arguments. `SpecConfig()` defaults to `NONE`.
Each instance gets its own `draft_devices` list and `draft_model_kwargs`
dictionary.

Set the fields before constructing `Llama`. Changing the config later
does not resize native buffers or rebuild the engine. To compare settings,
create a new config and reload the model.

<details>
<summary>Reuse a configuration with a different draft length</summary>

```python
from dataclasses import replace
from llama_cpp.llama_speculative import SpecConfig, SpeculativeType

config = SpecConfig(spec_type=SpeculativeType.DRAFT_MTP, draft_n_max=2)
longer = replace(config, draft_n_max=4)
longer.validate()
assert config.max_draft_tokens() == 2
assert longer.max_draft_tokens() == 4
```

`replace()` makes a shallow copy. Pass new lists or dictionaries when
changing device placement or model overrides between runs.

</details>

**Leave room for the anchor.** The target verifies one sampled token
plus the proposal in a single batch. To use the full configured length,
allow `n_batch >= 1 + config.max_draft_tokens()`. Python caps proposals
at `n_batch - 1` and, on hybrid targets without checkpoints, at the
available native rollback slots. N-grams use `ngram_size_m` for length.

| Method | Return value and use |
| --- | --- |
| `config.enabled()` | `bool` indicating whether `spec_type` differs from `NONE`. |
| `config.validate()` | `None` on success. Invalid settings can raise `ValueError` and unsupported types can raise `NotImplementedError`. `Llama` calls it before loading. |
| `config.max_draft_tokens()` | Configured proposal limit as an integer, excluding the anchor. Runtime limits may reduce it. |
| `config.resolved_draft_n_gpu_layers()` | Native integer for draft offload. Maps `"auto"` to `-1` and `"all"` to `-2`. |

Validation does not open the GGUF or check model compatibility.
For EAGLE3 and DFly2, both `validate()` and `create_native_spec_engine()`
raise `NotImplementedError` even when `draft_model_path` is set.

### Common draft settings

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `spec_type` | `SpeculativeType` | `NONE` | [Engine selection](#implementation-status) |
| `draft_model_path` | `Optional[str]` | `None` | External GGUF. Required for the DFlash family. |
| `draft_model_shards` | `Optional[Sequence[str]]` | `None` | Extra draft paths, including PLE. Requires `draft_model_path`. |
| `draft_n_max` | `int` | `3` | Positive proposal limit for model-backed engines. |
| `draft_n_min` | `int` | `0` | Discard shorter proposals. Range from zero through `draft_n_max`. |
| `draft_p_min` | `float` | `0.0` | MTP probability or [head-specific threshold](#variant-detection-and-execution) in `[0, 1]`. |
| `draft_backend_sampling` | `bool` | `True` | Request backend candidate selection for MTP, DFlash v1 and DSpark where supported. |

Model-backed drafts choose candidates greedily. The target still uses
your sampling settings.

### External draft runtime settings

<details>
<summary>Device placement, CPU threads, KV cache and buffer overrides</summary>

Model loading fields apply when the engine loads a separate GGUF.
Built-in MTP shares the target's model weights.

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `draft_n_gpu_layers` | `Union[int, Literal["auto", "all"]]` | `"auto"` | GPU offload for the draft model. |
| `draft_devices` | `list[str]` | `[]` | Ordered backend device names. |
| `draft_cpu_moe` | `bool` | `False` | Place all expert weights on the CPU. Takes precedence over the layer count. |
| `draft_n_cpu_moe` | `int` | `0` | Place expert weights from the first N layers on the CPU. |
| `draft_tensor_buft_overrides` | `Optional[list[Any]]` | `None` | Tensor placement overrides with `pattern` and `buft` attributes. |
| `draft_model_kwargs` | `dict` | `{}` | Native model parameter overrides applied last. Unknown names raise `ValueError`. |

Draft context fields also apply to built-in MTP. The draft inherits
the target's logical batch capacity. DFlash-family engines may raise
both batch limits to fit a complete prediction block.

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `draft_n_threads` | `Optional[int]` | `None` | Single-token CPU work. Also sets the batch count unless overridden. |
| `draft_n_threads_batch` | `Optional[int]` | `None` | [Multi-token CPU work](#hybrid-cpus-and-speculative-decoding). |
| `draft_n_ubatch` | `int` | `0` | Physical microbatch size. Zero inherits the target setting. |
| `draft_type_k` | `Optional[int]` | `None` | Key cache element type. Inherits the target setting by default. |
| `draft_type_v` | `Optional[int]` | `None` | Value cache element type. Inherits the target setting by default. |

</details>

### N-gram settings

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `ngram_size_n` | `int` | `12` | Number of tokens in the lookup key. |
| `ngram_size_m` | `int` | `48` | Maximum continuation length. |
| `ngram_min_hits` | `int` | `1` | Minimum observations per key for K4V. |
| `ngram_max_entries_per_key` | `Optional[int]` | `None` | Per-key cap. Defaults to unlimited for K and four for K4V. |

<details>
<summary>Compatibility fields with no active Python decoding path</summary>

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `draft_p_split` | `float` | `0.1` | Reserved split probability. Current drafts follow a single path. |
| `ngram_mod_n_match` | `int` | `24` | Match length for `NGRAM_MOD`. |
| `ngram_mod_n_max` | `int` | `64` | Maximum proposal length for `NGRAM_MOD`. |
| `ngram_mod_n_min` | `int` | `48` | Minimum proposal length for `NGRAM_MOD`. |
| `lookup_cache_dynamic` | `Optional[str]` | `None` | Dynamic cache path for `NGRAM_CACHE`. |
| `lookup_cache_static` | `Optional[str]` | `None` | Static cache path for `NGRAM_CACHE`. |

`NGRAM_MOD` and `NGRAM_CACHE` fail validation. These fields have no
effect on K or K4V.

</details>

## Limitations and Lifecycle Notes

### Native draft positions and image batches

The complete media prompt must fit the context. Target positions must agree
with the Python token cursor before drafting.

| Engine | Handling of MTMD-prefilled media |
| --- | --- |
| MTP | Forwards embedding positions and right-shifted target states. |
| DFlash family | Injects advancing positions and skips multi-row batches pinned to one position. Inkling 2 DSpark also retains anchor state. |
| N-gram | Retains negative media IDs in history and stops proposals before those IDs. |

### Prefix-cache reuse and `reset`

| Situation | What to pass |
| --- | --- |
| New speculative text request | `reset=True` and the full prompt. The target and draft restart together. |
| Low-level continuation of the same live stream | `reset=False` and only new suffix tokens. No prefix matching occurs. |
| After `load_state()` | `reset=True` and the full text prompt. The snapshot lacks draft state, so `reset=False` raises `RuntimeError`. |
| MTMD prefill | Let the chat handler manage the handoff and preserve the evaluated prompt. |

### Draft checkpoint lifetime

An MTP or DFlash checkpoint belongs to the engine that captured it.
A new capture, reset or close invalidates the previous handle.
`save_state()` and `load_state()` raise `RuntimeError` during active
verification. Finish or close the generator before saving or loading.

## Runtime Statistics

Read `llm.last_speculative_stats` after generation finishes or the stream
closes. With `verbose=True`, the engine also prints a summary.

**Draft sampler timing.** Several draft samplers in llama.cpp's
`common/speculative.cpp` explicitly set `no_perf=false`. Python copies the
target context's setting into the draft context and uses it for the backend
draft sampler chain when one is attached. Python defaults to `no_perf=False`.
Setting [`Llama(no_perf=True)`](../core/Llama.md#native-performance-timing)
disables native timing for the target and draft. Python still records phase durations,
throughput, and acceptance rates in `llm.last_speculative_stats`.

| What to check | Metric | Interpretation |
| --- | --- | --- |
| First token | `time_to_first_token_seconds` | Active time from the start of drafting to the first generated token |
| Overall generation | `generation_tokens_per_second` | From speculative phase start through the last token, including time to first token |
| Steady generation | `sustained_tokens_per_second` | Output after the first token, excluding its latency |
| Verification | `acceptance_rate` | `accepted / verified` |
| Proposal yield | `draft_token_acceptance_rate` | Accepted draft tokens divided by all proposed tokens |
| Useful batches | `draft_batch_acceptance_rate` | Fraction of draft batches with at least one match |
| Draft length | `acceptance_rate_per_position`, `mean_accepted_length` | Matches by position and average accepted prefix length including the anchor |

Early stopping can leave proposals unverified, so the two token acceptance
rates can differ.

**Timing boundary.** For text prompts, the timer starts after the prompt
prefix is evaluated. It includes verification of the final prompt token
and pauses while the generator yields to the caller. For end-to-end
throughput, divide the output count by wall time from request start
through cleanup and synchronization.

<details>
<summary>Where did the time go?</summary>

| Phase | Counters to compare |
| --- | --- |
| Draft generation | `draft_seconds`, `draft_calls` |
| Target submission and waiting | `target_decode_seconds`, `target_sync_seconds` |
| Draft catch-up after synchronization | `process_seconds` |
| Rejection recovery | `native_rollbacks`, `checkpoint_rollbacks` |
| Saving and restoring state | `checkpoint_capture_seconds`, `checkpoint_restore_seconds`, `checkpoint_verification_reuses` |

</details>

## Benchmarking and Tuning

High acceptance improves latency only when the saved target work outweighs
drafting and rollback costs.

1. **Measure the baseline.** Warm up each configuration, alternate run order
   and keep the prompt, seed, context size and stopping rule fixed.
2. **Tune draft length.** If late positions rarely match, shorten the
   proposal. When raising `draft_p_min`, check whether the remaining
   proposals actually improve throughput.
3. **Check the output.** Compare token IDs and investigate the first
   divergence. [Batch shapes and quantization](../features/caching.md#quantization-and-batch-shapes)
   can change the order of nearly tied logits.

<details>
<summary>Run the comparison scripts from the repository root</summary>

Replace the example paths with compatible GGUF files. The MTP command
requires a target with built-in heads and a matching external draft.

```bash
# Scan N={6,8,10,12} x M={8,16,32,48} for K and K4V
python -m examples.benchmark.benchmark_speculative \
  --model model.gguf \
  --methods ngram-k ngram-k4v \
  --ngram-grid

# Compare ordinary, built-in MTP, and external MTP
python -m examples.high_level_api.high_level_api_mtp_speculative \
  --model target.gguf \
  --mtp-mode both \
  --draft-model mtp.gguf \
  --draft-tokens 2

# Compare ordinary decoding with external DFlash2
python -m examples.high_level_api.high_level_api_dflash_dspark_speculative \
  --algorithm dflash2 \
  --model target.gguf \
  --draft-model dflash2.gguf \
  --draft-tokens 7 \
  --draft-p-min 0 \
  --temperature 0
```

The [general benchmark](../../../examples/benchmark/benchmark_speculative.py)
uses `--mtp-draft-tokens` and `--ngram-draft-tokens`. The dedicated
[MTP](../../../examples/high_level_api/high_level_api_mtp_speculative.py)
and [DFlash-family](../../../examples/high_level_api/high_level_api_dflash_dspark_speculative.py)
scripts use `--draft-tokens`.

</details>

### Interpreting sampling benchmarks

These results compare Python sampling (`33d1c69`) with native
sample-and-accept (`e553295`). **Drafting was enabled on both paths.**
For the speedup over ordinary decoding, see the
[Inkling 2 Mini image benchmark](../examples/vision/vision-inkling2.md).

| Target and draft | Peak (tok/s) | Two-run rate (tok/s) | Two-run gain |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B Q4_K_M · MTP | 304.40 → 322.53 | 303.82 → 318.19 | 4.73% |
| Qwen4-35B-A3B Q8_0 + PLE · MTP | 71.55 → 72.56 | 70.67 → 71.96 | 1.83% |
| Inkling 2 Mini AD-Q4_K · DFlash2 Q8_0 | 146.77 → 148.48 | 146.02 → 148.07 | 1.40% |
| Inkling 2 Mini AD-Q4_K · DSpark Q8_0 | 135.77 → 164.90 | 135.63 → 159.99 | 17.96% |
| Gemma 4 E4B BF16 · MTP Assistant BF16 | 179.79 → 183.80 | 175.13 → 180.97 | 3.34% |

Inkling 2 Mini with DSpark gained **21.46% at peak** and **17.96% over
both runs**. Each pair produced identical token IDs, accepted counts and
verification counts. Two runs per path give only a limited estimate of
variation.

<details>
<summary>Hardware, sampling settings and timing boundaries</summary>

| Measurement | Method |
| --- | --- |
| Peak | Faster of two timed runs per path after warm-up |
| Two-run rate | 4,096 output tokens divided by combined elapsed time, reversing path order for the second pair |
| Workload | Same Python cookbook prompt, 2,048 output tokens per run |
| Sampling | `temp=0.7`, `top_p=0.9`, `repeat_penalty=1.1`, `seed=17` |
| Runtime | RTX 5090, i7-12700KF, `n_ctx=4096`, `draft_n_max=4`, `n_cpu_moe=16` for Qwen4 |
| Included | Prompt evaluation, generation, closing the generator and final synchronization |
| Excluded | Model loading, tokenization and context reset |

</details>

### Stopping at EOG

`create_completion()` stops at an end-of-generation (EOG) token by default.
`ignore_eos=True` skips that check and leaves EOG logits unchanged. When
using [`Llama.generate()`](../core/Llama.md#generate) directly, check
`llama_vocab_is_eog()` for each token and close the generator on exit.

In a separate list-merging test at `temperature=0`, Qwen4 reached EOG at
token 463 and Gemma at 944. Forcing Gemma to continue produced 1,104 copies
of `<turn|>`. Only 23 of the extra 4,320 verified draft tokens matched.

| Gemma 4 E4B stopping rule | Output tokens including EOG | Accepted / verified drafts | Acceptance |
| --- | ---: | ---: | ---: |
| Stop at first EOG | 944 | 670 / 1,100 | 60.91% |
| Continue to the fixed limit | 2,048 | 693 / 5,420 | 12.79% |

Report fixed-length stress tests separately from normal replies.

### Hybrid CPUs and speculative decoding

On an i7-12700KF, the calling thread sampled more slowly on an efficiency
core (E-core) than on a performance core (P-core). Each value averages
2,048 native draws from one synchronized logits row per model after
warm-up. Only the calling thread was pinned. These measurements exclude
model decoding and drafting.

| Target | P-core (µs/draw) | E-core (µs/draw) |
| --- | ---: | ---: |
| Qwen4-35B-A3B | 194.58 | 423.32 |
| Gemma 4 E4B | 240.16 | 459.41 |

- **Target threads.** A single-token microbatch uses `n_threads`. Verifying
  multiple tokens uses `n_threads_batch` even during generation. Compare
  default scheduling with a P-core set before adding E-cores. Keep worker
  counts fixed and record calling-thread affinity separately.
- **Draft threads.** The draft inherits both target counts. Setting only
  `draft_n_threads` changes both draft counts. Set `draft_n_threads_batch`
  separately for multi-token work.
- **CPU MoE.** [Tune expert placement](../core/Llama.md#cpu-moe-on-hybrid-processors)
  for each model and machine. With `cpu_moe=False`, vary `n_cpu_moe` and
  reload between runs. Leave VRAM for the draft and KV cache. An external
  draft has its own `draft_cpu_moe` and `draft_n_cpu_moe`. The device and host
  expert caches (`moe_cache_size` and `moe_cache_host_size`) apply only to the
  target. Draft contexts also reset `moe_cache_cpu_share` to zero.

The Qwen4 test held `n_cpu_moe=16` and both target thread counts at `8`.
The optimal split depends on the model and hardware. Across six pairs of
2,048-token runs, sampling saved 0.188 s while target decode took 0.149 s
longer on average. The net saving was 0.027 s after other work. Default scheduling
leaves the cause of the decode variation unresolved.

## Data classes and interfaces

[High-level calls](#calling-the-high-level-api) · [Engine API](#engine-reference) · [Deprecated APIs](#deprecated-apis)

Import the following types from `llama_cpp.llama_speculative`.
For most applications, choose a `SpeculativeType` and put it in a
`SpecConfig`. The configuration describes **what to load**. The engine
tracks **what the target has verified** for the current request.

| Type | Kind | Role |
| --- | --- | --- |
| [`SpeculativeType`](#speculativetype) | `IntEnum` | Selects the algorithm in `config.spec_type`. |
| [`SpecConfig`](#specconfig) | Dataclass | Stores loading options, proposal limits and n-gram settings. |
| [`LlamaSpecEngine`](#llamaspecengine) | Abstract base class | Defines how `Llama` asks for proposals and reports verification results. |
| [`LlamaNGramMapDecoding`](#direct-construction) | Concrete engine | Indexes verified token history for K or K4V lookup. |
| [`LlamaMTPDecoding`](#mtp-engine) | Concrete engine | Uses target hidden states with built-in heads or an external assistant. |
| [`LlamaDFlashDecoding`](#dflash-dflash2-and-dspark-engine) | Concrete engine | Uses selected target features with DFlash, DFlash2, DSpark or LiliCorr. |

The two model-backed engines share the private
[`_LlamaModelDraftEngine`](#_llamamodeldraftengine) base. For a custom
algorithm, implement `LlamaSpecEngine` directly.

### What does `Llama` store?

| Constructor argument | `llm.speculative_config` | `llm.speculative` |
| --- | --- | --- |
| `speculative=None` | `None` | `None` |
| `speculative=SpecConfig()` | The disabled config | `None` |
| `speculative=config` with an enabled type | The supplied config | An engine created by the [factory](#engine-factories) |
| `speculative=engine` | `None` | The supplied engine |

After generation, [`llm.last_speculative_stats`](#runtime-statistics)
is a separate dictionary of request metrics. A draft checkpoint is an
opaque engine-owned handle. Neither belongs to `SpecConfig`.

### Calling the high-level API

Pass `speculative` when creating `Llama`. Use `None` or `SpecConfig()` to
disable drafting. With an enabled config, `Llama` sizes the output buffers,
creates the engine and handles verification and rollback.

| Call | Input | Result |
| --- | --- | --- |
| `llm.create_completion(prompt)` | Text or a list of token IDs | Completion dictionary. Read `result["choices"][0]["text"]`. |
| `llm(prompt)` | Text | Same response format. Set `max_tokens` explicitly when comparing these calls. |
| `llm.create_chat_completion(messages=...)` | Chat messages | Chat completion dictionary. Read `result["choices"][0]["message"]`. |
| [`llm.generate(tokens)`](../core/Llama.md#generate) | Token IDs | Generator of token IDs. Handle [EOG](#stopping-at-eog) and close on early exit. |

The completion APIs return iterators of chunks with `stream=True`.
Use `temperature` for completions and `temp` for `generate()`.
Finish or close the stream before reading [`llm.last_speculative_stats`](#runtime-statistics).

## Engine Reference

[Output sizing](#speculative_output_limits) · [Factories](#engine-factories) · [Request and rollback hooks](#llamaspecengine)

For ordinary generation, pass a `SpecConfig` and let `Llama` call the hooks.
You can also pass an initialized `LlamaSpecEngine` as `speculative`.
In that case `llm.speculative_config` is `None`, so size the target buffers
yourself. `llm.close()` closes the attached engine, including a custom one.

### `speculative_output_limits()`

`speculative_output_limits(n_batch, n_parallel, n_draft)` returns
`(n_outputs_max, n_outputs_max_per_seq)` for the target context. Each
sequence needs the anchor plus up to `n_draft` outputs. Both capacities
are capped at `n_batch`. For example, `(8, 2, 4)` gives `(8, 5)`.
Nonpositive batch or sequence counts raise `ValueError`. Negative draft
lengths count as zero.

With an enabled `SpecConfig`, `Llama` reserves the full `n_batch` when
`logits_all=True` or `embeddings=True` because prefill can return every
row. The server enables `logits_all` by default. With both flags off,
`Llama` uses the smaller verification limits above.

### Engine Factories

#### `create_spec_engine(config)`

Returns a `LlamaNGramMapDecoding` for K or K4V. A valid model-backed
configuration raises `RuntimeError` here because it needs a target context.

<details>
<summary>Run a draft step without a GGUF</summary>

```python
from contextlib import closing
from llama_cpp.llama_speculative import SpecConfig, SpeculativeType, create_spec_engine

config = SpecConfig(
    spec_type=SpeculativeType.NGRAM_MAP_K,
    ngram_size_n=2,
    ngram_size_m=2,
)
history = [7, 8, 9, 10, 7, 8]
with closing(create_spec_engine(config)) as engine:
    engine.begin(history[:-1])
    proposal = engine.draft_at_position(history, pos0=5, id_last=8, n_max=2)
    assert proposal.tolist() == [9, 10]
    engine.accept(1)  # Simulate the target matching only token 9.
    shorter = engine.draft_at_position(history, pos0=5, id_last=8, n_max=2)
    assert shorter.tolist() == [9]
```

The anchor is `8` at position `5`. The last two tokens match the earlier
`7, 8`, so the proposal contains only the following `9, 10`. The simulated
feedback limits the next proposal for that key to one token.

</details>

#### `create_native_spec_engine(...)`

Pass `config` and four required keyword arguments. `target_model` and
`target_context` are initialized `LlamaModel` and `LlamaContext` wrappers.
`model_params` and `context_params` are their native parameter structures.
The optional `verbose` flag defaults to `True`.

The factory returns `LlamaMTPDecoding` for MTP or
`LlamaDFlashDecoding` for the DFlash family. Other types raise
`NotImplementedError`. If you construct the engine yourself, close it
before releasing the target context and model.

### `LlamaSpecEngine`

`LlamaSpecEngine` is an abstract base class for a single active decoding
sequence. Subclass it to supply a custom engine. Only `draft()` is abstract.
A stateless implementation can derive every proposal from `input_ids`.
If the engine retains state across calls, implement the processing,
rollback and cleanup hooks for that state.

<details>
<summary>Implement a minimal custom engine and test its return type</summary>

This example predicts `10` after the token pair `7, 8`. The numbers are
illustrative token IDs. Use IDs from the target vocabulary in an application.

```python
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from llama_cpp.llama_speculative import LlamaSpecEngine, speculative_output_limits

class PairDraft(LlamaSpecEngine):
    def draft(
        self, input_ids: Sequence[int], *,
        n_past: int, id_last: int, n_max: int, seq_id: int = 0,
    ) -> NDArray[np.intc]:
        if n_max > 0 and len(input_ids) >= 2 and input_ids[-2] == 7 and id_last == 8:
            return np.array([10], dtype=np.intc)
        return np.empty(0, dtype=np.intc)

engine = PairDraft()
proposal = engine.draft_at_position([7, 8], pos0=1, id_last=8, n_max=1)
assert proposal.dtype == np.intc and proposal.tolist() == [10]
total, per_seq = speculative_output_limits(n_batch=512, n_parallel=1, n_draft=1)
```

To attach it, use `Llama(model_path=path, speculative=engine, n_batch=512,
n_outputs_max=total, n_outputs_max_per_seq=per_seq)`. Here both output
limits are two, one for the anchor and one for the proposal. For a hybrid
target, keep `ctx_checkpoints > 0` because the base class defaults to
`can_follow_target_native_rollback() == False`.

</details>

### Data passed to an engine

The first text step holds back the final prompt token as the anchor.
Built-in engines use `seq_id=0`.

| Value | Type or layout | Lifetime and meaning |
| --- | --- | --- |
| `input_ids` | `Sequence[int]` | Verified history ending in `id_last`. Treat it as read-only and copy any tokens needed later. |
| `pos0` / `n_past` | `int` | Native position of the anchor. Use the supplied position even when media changes the relationship to history length. |
| Proposal | `NDArray[np.intc]` of shape `(N,)` | Return only the continuation, with `0 <= N <= n_max`. An empty array requests ordinary decoding for this step. |
| `n_accepted` | `int` | Length of the matching proposal prefix. Excludes the anchor. |
| `process_media(batch)` input | `mtmd_helper_embd_batch` | Borrowed `embd` rows of shape `(n_tokens, n_embd)` and `pos` planes of shape `(n_pos, n_tokens)`. Valid only during the callback. |

<details>
<summary>Request hooks, arguments and return values</summary>

All hooks in this table except `process_media` accept an optional `seq_id=0`.
Only the two drafting calls return tokens. The other hooks return `None`.

| Hook | When it runs and what to pass |
| --- | --- |
| `process_tokens(tokens, positions, outputs)` | After each synchronized target decode, including prompt prefill. Supply one position and one Boolean output flag per token. |
| `process(batch)` | Compatibility hook for a borrowed `llama_batch`. The default `process_tokens` forwards to an overridden `process`. Consume rows before the callback returns. |
| `process_media(batch)` | Optional MTMD callback for borrowed media rows. Custom engines must declare `supports_predecoded_media=True` to accept prefilled prompts. |
| `begin(prompt_tokens)` | Once before the first draft, with the already decoded prefix. Prefill callbacks can run before `begin`. |
| `draft_at_position(input_ids, *, pos0, id_last, n_max)` | Called by `Llama`. The default implementation checks `pos0 >= 0` and forwards it as `n_past` to `draft`. |
| `draft(input_ids, *, n_past, id_last, n_max)` | Predict a continuation using the history and anchor position. Respect the per-call limit even when the engine supports longer drafts. |
| `accept(n_accepted)` | Report how many proposed tokens matched, excluding the anchor. Zero means the first proposal token was rejected. Hybrid recovery can handle this step directly. |

</details>

<details>
<summary>Checkpoint, rejection and cleanup hooks</summary>

Before verifying a nonempty proposal, `Llama` calls
`take_verification_checkpoint(seq_id=0)`. This can reuse a draft-time
snapshot or call `checkpoint(seq_id=0)`. The result is an opaque handle
or `None` for a stateless engine.

| Rejection path | How the engine realigns |
| --- | --- |
| Ordinary target | `truncate(position)` discards state starting at the first rejected position. `accept(n_accepted)` follows. |
| Hybrid target with native rollback | After the target removes its suffix, `rollback_verified(checkpoint, n_accepted)` keeps the anchor and matching prefix. |
| Hybrid target with checkpoint replay | `restore(checkpoint)` restores draft state. The target replays the anchor and accepted tokens through the processing hooks. |

Both hybrid rejection paths skip a separate `accept()` call.
`can_follow_target_native_rollback()` reports the engine's capability.
The target also needs enough recurrent slots for the proposal.

- `checkpoint_stats()` returns a dictionary of counts and durations.
  `reset_checkpoint_stats()` clears those metrics for a new request.
- `clear()` resets request state and keeps model resources for reuse.
  `close()` releases owned resources and should tolerate repeated calls.

### `_LlamaModelDraftEngine`

`LlamaMTPDecoding` and `LlamaDFlashDecoding` both inherit from this private
subclass of `LlamaSpecEngine`. It handles vocabulary checks, context
settings, candidate selection and native cleanup. The engine owns its
draft context, batches and any external draft model. Built-in MTP borrows
the target model.

</details>

## Deprecated APIs

### `LlamaDraftModel`

- **0.3.48** introduced `SpecConfig` and `LlamaSpecEngine`, deprecated the
  `Llama(draft_model=...)` callback and removed `LlamaPromptLookupDecoding`.
- **0.4.12** removes the `LlamaDraftModel` class and the Python constructor's
  `draft_model` keyword. Passing that keyword raises `TypeError`, even when
  its value is `None`.

### Migrating to 0.4.12

| Previous use | How to migrate |
| --- | --- |
| `draft_model=None` | Omit the keyword or pass `speculative=None`. |
| Prompt lookup | Pass `speculative=SpecConfig(spec_type=SpeculativeType.NGRAM_MAP_K)`. [Choose the key and proposal lengths](#n-gram-map-engines). |
| Custom `__call__(input_ids)` | Implement [`LlamaSpecEngine.draft()`](#llamaspecengine) and pass the instance as `speculative=engine`. Return up to `n_max` continuation IDs, excluding the anchor. |
| External draft GGUF | Set `draft_model_path` on the corresponding MTP or DFlash-family `SpecConfig`. |

The [server option](#server-configuration) `--draft_model ngram-map-k`
selects an algorithm and remains available. The loader accepts the legacy
`draft_model=None` field. If a pickle contains a callback, recreate the model
with the new interface and save it again. For saved `SpecConfig` instances,
see the [0.4.13 enum migration](#speculativetype).

## Related Links

- [Stateful decoding examples](../examples/speculative-decoding.md) · [DFlash2 setup](../examples/dflash2-speculative-decoding.md)
- [Llama API](../core/Llama.md) · [Batch inputs](LlamaBatch.md) · [Caching and checkpoints](../features/caching.md)
- [Engine source](../../../llama_cpp/llama_speculative.py) · [Generation loop](../../../llama_cpp/llama.py)
