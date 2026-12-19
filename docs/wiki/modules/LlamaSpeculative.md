---
title: Llama Speculative Decoding
module_name: llama_cpp.llama_speculative
source_file: llama_cpp/llama_speculative.py
last_updated: 2026-12-19
version_target: "latest"
---

# Llama Speculative Decoding

## Overview

`llama_cpp.llama_speculative` implements the Python side of the stateful
speculative-decoding lifecycle used by `llama.cpp`. A speculative engine proposes
one or more tokens, the target model verifies `[id_last, draft...]` in one batch,
and the generation loop accepts the matching prefix or rolls rejected state back.

New code should pass a `SpecConfig` to `Llama(speculative=...)`. The old
`Llama(draft_model=...)` callback path and `LlamaDraftModel` are deprecated
compatibility APIs.

The current engines support one sequence (`seq_id=0`). High-level MTP supports
Qwen3.5 MTMD image chat; its lower-level `process()` also accepts embedding batches.
N-gram engines can use an MTMD-prefilled prompt. Their history retains media IDs,
but proposed continuations stop before the first negative media ID.
The MTMD chat handler can also forward image batches to DFlash-family engines.
Inkling 2 Mini uses its vision projector in all modes. The
[image-chat example](../examples/vision/vision-inkling2.md) compares DFlash2
and DSpark against ordinary decoding. See the [MTMD boundaries](#native-draft-positions-and-image-batches).

## Implementation Status

`SpeculativeType` mirrors `common_speculative_type` from `llama.cpp`, so the enum
contains algorithms that do not yet have Python engines.

| Type | Python engine | Status | Availability |
|---|---|---|---|
| `DRAFT_MTP` | `LlamaMTPDecoding` | Implemented for built-in and external MTP | Since `0.3.48` |
| `DRAFT_DFLASH` | `LlamaDFlashDecoding` | Generic routing for external DFlash, DFlash2, DSpark, and LiliCorr GGUFs | Variant selection follows the checked-out native loader |
| `DRAFT_DSPARK` | `LlamaDFlashDecoding` | Implemented for external DSpark GGUFs | Since `0.3.49` |
| `DRAFT_DFLASH2` | `LlamaDFlashDecoding` | Explicit DFlash2 selector-head selection | Current source |
| `DRAFT_LILICORR` | `LlamaDFlashDecoding` | Explicit LiliCorr scorer-head selection | Current source |
| `NGRAM_MAP_K` | `LlamaNGramMapDecoding` | Implemented | Since `0.3.48` |
| `NGRAM_MAP_K4V` | `LlamaNGramMapDecoding` | Implemented | Since `0.3.48` |
| `DRAFT_EAGLE3` | none | Declared, not implemented | — |
| `DRAFT_SIMPLE` | none | Declared, not implemented | — |
| `NGRAM_SIMPLE` | none | Declared, not implemented | — |
| `NGRAM_MOD` | none | Declared, not implemented | — |
| `NGRAM_CACHE` | none | Declared, not implemented | — |

Selecting an unimplemented type raises `NotImplementedError` during validation or
engine creation. Eagle3, DFlash, and DSpark require `draft_model_path`; Eagle3
is accepted by configuration validation but does not yet have a native Python
engine.

### Version availability

- `0.3.48` introduced the stateful, text-only MTP path for both target-internal
  NextN heads and compatible external MTP GGUFs. The K and K4V n-gram engines
  were also available in this release.
- `0.3.49` introduced external DFlash, DFlash2, and DSpark support
  through `LlamaDFlashDecoding`. DFlash2 uses `DRAFT_DFLASH` and is detected
  from the sidecar's selector metadata. This functionality was not part of the
  `0.3.48` release.
- `0.4.4-preview` introduced LiliCorr support through `LlamaDFlashDecoding`,
  using `DRAFT_DFLASH` and automatic detection of `lilicorr.candidate_topk`.

## Recommended Entry Point

```python
from llama_cpp import Llama
from llama_cpp.llama_speculative import SpecConfig, SpeculativeType

llm = Llama(
    model_path="path/to/model-with-mtp.gguf",
    n_ctx=4096,
    n_batch=512,
    n_gpu_layers="all",
    speculative=SpecConfig(
        spec_type=SpeculativeType.DRAFT_MTP,
        draft_n_max=2,
        draft_p_min=0.0,
    ),
)
```

`Llama` validates the configuration, reserves enough target output rows for the
verification batch, creates the correct engine, and closes owned draft resources
with the target model.

Do not pass both `draft_model` and `speculative`; `Llama` rejects that combination.

## `SpeculativeType`

```python
class SpeculativeType(enum.IntEnum):
    ...
```

Useful helpers include:

| Method | Description |
|---|---|
| `is_draft()` | True for model-backed draft-family types. |
| `is_ngram()` | True for n-gram-family types. |
| `is_eagle3()` | True only for `DRAFT_EAGLE3`. |
| `is_mtp()` | True only for `DRAFT_MTP`. |
| `is_dflash()` | True only for `DRAFT_DFLASH`. |
| `is_dspark()` | True only for `DRAFT_DSPARK`. |
| `is_dflash2()` | True only for `DRAFT_DFLASH2`. |
| `is_lilicorr()` | True only for `DRAFT_LILICORR`. |
| `is_dflash_family()` | True for the four DFlash-family configuration types. |
| `is_none()` | True only for `NONE`. |
| `to_str()` | Returns the `llama.cpp`-style name, such as `draft-mtp`. |
| `from_str(value)` | Parses canonical names and aliases such as `mtp`, `ngram-k`, and `ngram-k4v`. |

## `SpecConfig`

The enum follows the current vendor order: DFlash2 and LiliCorr are 6 and 7,
the n-gram types move to 8 through 12, and `COUNT` is 13. Persist canonical names
such as `ngram-map-k` rather than numeric IDs; older saved integers are not
automatically migrated. `from_str()` also accepts `dflash2` and `lilicorr`.

```python
@dataclass
class SpecConfig:
    ...
```

`SpecConfig` mirrors the relevant `llama.cpp --spec-*` settings and contains
additional Python-engine settings.

### Common draft settings

| Field | Default | Description |
|---|---:|---|
| `spec_type` | `NONE` | Selected speculative algorithm. |
| `draft_n_max` | `3` | Maximum proposed tokens for draft-family engines. |
| `draft_n_min` | `0` | Discard a proposal shorter than this value. |
| `draft_p_split` | `0.1` | Reserved split probability matching `llama.cpp`. |
| `draft_p_min` | `0.0` | MTP/DFlash token-probability threshold, DFlash2 selector-transition threshold, or DSpark predicted acceptance-confidence threshold. |
| `draft_model_path` | `None` | External draft GGUF. Omit it for built-in target MTP heads. |
| `draft_model_shards` | `None` | Additional draft GGUF shards, including a compatible external PLE table. Requires `draft_model_path`; supply a sequence of paths, not a comma-separated string. |
| `draft_backend_sampling` | `True` | Use compact backend candidates instead of full vocabulary rows for MTP, DFlash v1, and DSpark where supported. DFlash2 and LiliCorr use their selector lattices and leave this request inactive. |

### External draft runtime settings

| Field | Default | Description |
|---|---:|---|
| `draft_n_gpu_layers` | `"auto"` | Draft offload setting: integer, `"auto"`, or `"all"`. |
| `draft_n_threads` | `None` | Draft generation thread count. |
| `draft_n_threads_batch` | `None` | Draft prompt/batch thread count. When omitted, it follows `draft_n_threads` if that field is set; otherwise it inherits the target default. |
| `draft_n_ubatch` | `0` | Physical draft micro-batch size; `0` inherits the target setting. Mirrors `--spec-draft-n-ubatch`. |
| `draft_cpu_moe` | `False` | Keep all draft MoE expert tensors on CPU. |
| `draft_n_cpu_moe` | `0` | Keep the first N draft MoE layers on CPU. |
| `draft_devices` | `[]` | Ordered backend device names for the draft model. |
| `draft_tensor_buft_overrides` | `None` | Native tensor buffer-type overrides retained for the lifetime of the external draft model. |
| `draft_type_k`, `draft_type_v` | `None` | Optional draft KV-cache data types. |
| `draft_model_kwargs` | `{}` | Additional native draft model parameters. |

The draft context inherits the target context's logical batch capacity and uses
`draft_n_ubatch` when nonzero. Engines may increase capacity to fit their noise
block. `draft_model_kwargs` configures model loading, so it cannot override the
draft context's `n_ubatch`. The target's extra shards are supplied separately via
[`Llama(model_shards=...)`](../core/Llama.md#loading-additional-gguf-shards).

Python draft engines use greedy proposals and target-token matching. Upstream
probabilistic rejection sampling and synthetic-acceptance benchmarking controls
are not currently exposed by `SpecConfig`.

Draft proposals use greedy candidate selection. `draft_backend_sampling`
controls where candidates are processed; it does not enable upstream
probabilistic drafting or rejection sampling with a proposal distribution.
Target verification still uses the application's configured sampling settings.

### N-gram settings

| Field | Default | Description |
|---|---:|---|
| `ngram_size_n` | `12` | Number of verified tokens in the lookup key. |
| `ngram_size_m` | `48` | Maximum continuation length. This is independent of `draft_n_max`. |
| `ngram_min_hits` | `1` | Minimum cached continuations required by K4V. |
| `ngram_max_entries_per_key` | `None` | Optional Python cache cap. K4V resolves `None` to 4. |

`max_draft_tokens()` resolves the active algorithm's real verification length:
draft-family engines use `draft_n_max`, while K and K4V use `ngram_size_m`.
The resulting length must not exceed `Llama.n_batch - 1` because `id_last` and
all draft tokens must remain in one verification batch. With `ctx_checkpoints=0`
on a hybrid target, its native recurrent rollback window also caps this length.

Other configuration helpers are `enabled()`, which tests for a non-`NONE`
algorithm; `resolved_draft_n_gpu_layers()`, which maps `"auto"` and `"all"` to
their native values; and `validate()`, which checks implementation status,
ranges, and required sidecar paths before model loading.

`ngram_mod_n_match`, `ngram_mod_n_max`, `ngram_mod_n_min`,
`lookup_cache_dynamic`, and `lookup_cache_static` are retained for alignment
with the corresponding `llama.cpp` algorithm families. Their Python engines are
not implemented, so these fields are not currently actionable.

## `speculative_output_limits()`

```python
total_outputs, outputs_per_sequence = speculative_output_limits(
    n_batch, n_parallel, n_draft
)
```

This public helper mirrors `common_speculative_get_output_limits()` from
`llama.cpp`. It reserves at most `1 + n_draft` target outputs per sequence for
the complete `[id_last, draft...]` verification block, capped by `n_batch`, and
then caps the combined capacity for all configured sequences. `Llama` uses the
result while constructing its target context; callers normally do not need to
invoke it themselves. Non-positive `n_batch` or `n_parallel` values raise
`ValueError`.

## `LlamaSpecEngine`

```python
class LlamaSpecEngine(abc.ABC):
    ...
```

This is the public base interface for stateful engines. Applications normally
provide `SpecConfig` instead of constructing or driving an engine directly.

| Method | Generation-loop role |
|---|---|
| `begin(prompt_tokens, seq_id=0)` | Initialize request state after the prompt prefix is decoded. |
| `process(batch, seq_id=0)` | Consume target tokens and hidden rows after target decode has completed and synchronized. |
| `draft(input_ids, n_past, id_last, n_max, seq_id=0)` | Return only continuation tokens, never `id_last`. |
| `accept(n_accepted, seq_id=0)` | Commit acceptance feedback for the last proposal. |
| `checkpoint(seq_id=0)` | Capture opaque draft-side state before verification. |
| `take_verification_checkpoint(seq_id=0)` | Reuse a draft-time checkpoint when possible. |
| `restore(checkpoint, seq_id=0)` | Restore rejected draft-side state. |
| `reset_checkpoint_stats()` | Reset per-request checkpoint counters and accumulated durations. |
| `can_follow_target_native_rollback()` | Report whether the engine can realign its own state after target native rollback. This does not test target snapshot capacity. |
| `rollback_verified(checkpoint, n_accepted, seq_id=0)` | Keep the sampled token and accepted prefix after native target rollback. |
| `truncate(position, seq_id=0)` | Remove state at and after an absolute position. |
| `clear()` | Clear request state but keep reusable model resources. |
| `close()` | Release owned resources. Calls are expected to be idempotent. |
| `checkpoint_stats()` | Return per-request capture and restore metrics. |

The target model and target context always remain owned by `Llama`.

## `_LlamaModelDraftEngine`

```python
class _LlamaModelDraftEngine(LlamaSpecEngine):
    ...
```

This private base class contains the native plumbing shared by
`LlamaMTPDecoding` and `LlamaDFlashDecoding`. It is an implementation extension
point, not a public engine that applications should instantiate. It deliberately
does not define graph inputs, draft layout, checkpoint semantics, or acceptance
state; concrete engines continue to implement those algorithm-specific parts.

Its shared responsibilities are:

| Helper area | Responsibility |
|---|---|
| Model compatibility | Check vocabulary type, enabled BOS/EOS behavior, vocabulary-size tolerance, shared token text, and close a rejected sidecar safely. |
| Model parameters | Apply draft GPU layers, devices, CPU MoE placement, tensor buffer overrides, arbitrary model parameter overrides, and the algorithm-specific `load_mtp` flag. |
| Context parameters | Copy target defaults while forcing `embeddings=False` and unspecified pooling, then apply draft threads and KV types. |
| Candidate selection | Prefer backend top-k candidate buffers; fall back to selecting from the top ten entries of the full CPU logits row. |
| Native buffers | Copy transient ctypes embedding rows into owned NumPy arrays before another graph execution invalidates their pointers. |
| Lifecycle | Retain ctypes arrays, detach sampling, then close batches, draft context, sampler, and an engine-owned model in a shutdown-safe, idempotent order. |

To add another model-backed algorithm, subclass `_LlamaModelDraftEngine`, call
`_init_model_draft_engine()` before allocating native resources, load and
validate an external sidecar with `_load_draft_model()` when needed, derive its
context from `_build_draft_context_params()`, and enable backend sampling only
after `draft_context` exists. The subclass must still implement the
`LlamaSpecEngine` request hooks and call `_close_draft_resources()` from an
idempotent `close()`.

`clear()` synchronizes draft work before clearing KV and resetting the backend
sampler. If sampler detachment fails during close, its owner remains alive
through native context destruction, which synchronizes pending work. Cleanup
attempts every remaining resource before reporting an error. Sampler setup and
MTP initialization failures also release partially initialized resources.

Ownership is intentionally asymmetric: the target model and context are always
borrowed from `Llama`; every concrete engine owns its draft context and batches;
an external draft model is engine-owned, while built-in MTP borrows the target
model containing its NextN heads.

Ordinary decoding and target verification merge the target vocabulary's
`tokenizer.ggml.suppress_tokens` with user logit biases in the sampling chain.
Suppressed IDs receive `-inf` before top-k/top-p filtering, and user biases are
applied once. Reasoning-budget forcing preserves the forced token's existing
score and masks other tokens, so it cannot override suppression or grammar masks.
MTP CPU drafting reads the list from its draft model (the target
model for internal heads, or the external sidecar) and masks those IDs before
top-k selection and probability normalization. Backend-selected tokens bypass
the CPU chain, as in the native sampler. DFlash2 and LiliCorr lattice traversal
does not add this CPU filter; target verification still uses the target list.

## MTP Engine

`LlamaMTPDecoding` orchestrates the native NextN/MTP graph while participating in
the same `LlamaSpecEngine` lifecycle.

The built-in and external MTP paths have been tested with the Qwen3.5,
Qwen3.6, and Qwen3.8 model families. External MTP has also been tested with
[Qwen4-35B-A3B](../../../examples/vision_qwen4/README.md) and with a
`gemma4` target paired with a compatible `gemma4-assistant` GGUF. Other model
families may work when their GGUF tensors are compatible, but they have not yet
been validated.

The engine reads target hidden-state rows and advances a dedicated MTP
context. It uses native recurrent snapshots when the draft context provides
enough slots and a partial on-device checkpoint otherwise. The engine reuses
the draft checkpoint for target verification.
Partial hybrid checkpoints restore recurrent state without restoring attention
KV, so the engine also removes the draft's KV suffix after device restoration.
Backend sampling avoids copying a full vocabulary-sized logits row to Python
when the backend exposes compact candidate buffers. This is especially
important for large vocabularies.

### Lifecycle

1. **Initialize:** borrow the target model for built-in heads or load an
   external MTP sidecar, create an MTP context linked through `ctx_other`, and
   enable target/draft NextN hidden outputs. `begin()` warns about incomplete
   non-shared draft prompt coverage; shared-KV assistants use target memory.
2. **Process:** after each synchronized target decode, `process()` copies the
   target NextN rows and advances the draft context. Shared-memory assistants
   such as `gemma4-assistant` skip the ordinary catch-up decode.
3. **Draft:** `draft()` checkpoints the draft context, predicts up to
   `draft_n_max` continuation tokens from `id_last` and the pending hidden row,
   then restores the speculative branch. That same checkpoint is retained for
   the upcoming target verification.
4. **Verify and commit:** the target verifies `[id_last, draft...]`. `accept()`
   advances the pending hidden row after a fully handled step; rejection uses
   `rollback_verified()` or `restore()` to discard the rejected suffix while
   retaining the sampled token and accepted prefix.
5. **Reset or close:** `clear()` removes request-local memory and sampler state;
   `close()` additionally releases the draft batch/context, sampler, and an
   engine-owned external sidecar model.

Shared-KV assistants enable masked target NextN output so Gemma4 can prune
unselected prompt rows before its shared layers. Output-free prompt batches
leave the pending hidden row unchanged and clear temporary verification rows.
Sparse prefill retains the selected final row using its original batch index;
verification batches that select every token retain all rows for acceptance and
rollback. Non-shared MTP contexts request unmasked hidden output for catch-up on
every target row.

### Device hidden-state transfer

With compatible native symbols and backends, non-shared, single-head MTP keeps
target NextN rows in a device buffer. Catch-up batches reference original target
batch indices through `state_rows`; only the pending hidden row is copied to the
host. The reserved row at `target_context.n_batch()` carries the previous pending
state for sequence 0. Acceptance fetches the retained row when needed; fallback
replay copies the accepted prefix before restoring the draft context.

Shared-KV assistants such as Gemma4 and chained NextN heads retain the host path.
Backends that reject device state rows fall back to host capture. The state-row
functions are required public C APIs in the current native build; older
libraries without them cannot be imported. Set `LLAMA_MTP_DEV=0` before
constructing `Llama` to force host capture.
Closing the engine destroys its draft readers before releasing the target's
device buffer.

For manual processing, `LlamaContext.get_embeddings_nextn_rows(row0, n_rows)`
returns an owned float32 matrix and `set_embeddings_nextn_rows(row0, rows)`
uploads one. Configure capture with `set_embeddings_nextn_dev(True)` and attach
the source with `draft_context.set_ctx_state_src(target_context)`; both return
whether the native path is usable. While device capture is enabled, ordinary
`get_embeddings_nextn()` / `_ith()` host buffers are not updated. Borrowed device
rows must be consumed before the next target decode.

### Lower-level embedding processing

`process_tokens()` receives the tokens, positions, and requested output rows
from a successful target submission. The existing `process()` hook also accepts
a decoded legacy `llama_batch`. MTMD passes borrowed embedding rows directly to
the MTP engine. Embedding rows use the target's `n_embd_inp()`, and the separate
NextN states use `n_embd_nextn()` on both host and device. For example,
Qwen4-35B-A3B has 2,048 floats per output embedding and 8,192 per NextN state.
For non-shared contexts, the first row carries the pending state from the
preceding batch. Each subsequent row carries the previous target row's state.
This handoff continues across text and embedding batches.

Scalar positions are retained. For M-RoPE and IM-RoPE, all four position planes
are converted from native section-major storage to entry-major coordinates for
`LlamaBatchExt`. The temporal coordinate remains the cache position used by
catch-up and rollback. Explicit positions and sequence `0` are required.
Empty batches and batches with both or neither legacy input pointers are ignored.

The embedding catch-up builder is created on first use and reused. Input
features and hidden states are submitted separately through `add_embeddings(...,
states=...)`, or device `state_rows` when enabled. Host-mode non-shared contexts
fetch dense NextN rows once per target batch.
Verification records own the media features and coordinates needed for replay.
If accepted and rejected image rows share a cache position, rollback restores
the checkpoint and replays the retained prefix instead of truncating by position.
Temporary builder rows are released after catch-up; `clear()` and `close()`
release retained media data.

Call `process()` immediately after every successful target decode, before its
outputs are replaced. This engine support does not connect the MTMD chat
handler's native prefill callbacks or enable multimodal high-level generation.

### Built-in target MTP heads

```python
llm = Llama(
    model_path="path/to/model-with-mtp.gguf",
    n_batch=512,
    n_gpu_layers="all",
    speculative=SpecConfig(
        spec_type=SpeculativeType.DRAFT_MTP,
        draft_n_max=2,
        draft_p_min=0.0,
    ),
)
```

When `draft_model_path` is absent, `Llama` automatically enables target MTP
tensor loading. The draft context uses the target model's NextN heads.

### External MTP GGUF

```python
llm = Llama(
    model_path="path/to/target.gguf",
    n_batch=512,
    n_gpu_layers="all",
    speculative=SpecConfig(
        spec_type=SpeculativeType.DRAFT_MTP,
        draft_model_path="path/to/mtp.gguf",
        draft_n_max=2,
        draft_n_gpu_layers="all",
        draft_backend_sampling=True,
    ),
)
```

The engine owns a separate external model and draft context. Initialization
verifies vocabulary type, vocabulary size/token compatibility, and matching
`n_embd_nextn()` widths before creating the draft context.
Multiple NextN heads are chained only when the model exposes more than one head
and its memory is not shared with the target. Shared-memory assistants execute
their layers through their native graph instead.

The `gemma4-assistant` architecture is a special external-MTP case: its context
is linked to the `gemma4` target through `ctx_other`, it consumes target hidden
states and target token embeddings, and its attention memory shares selected
target KV layers. `LlamaMTPDecoding` detects this shared-memory relationship and
automatically skips ordinary draft-context catch-up while using the same target
position for successive draft proposals. No architecture-specific user option
is required beyond supplying the compatible assistant GGUF. With a matching
multimodal projector, the same shared-KV path can consume MTMD-prefilled media
through `process_media()`; available media types depend on the projector and
native MTMD backend.

For Qwen3.8 27B, testing so far suggests `draft_n_max=2` as the best starting
point. This is not a universal optimum: GPU, backend, quantization, prompt,
sampling settings, and whether MTP is built in or external can change the
result. Run `examples.benchmark.benchmark_speculative` in the intended
deployment environment and choose the fastest stable value.

Larger `draft_n_max` values increase the verification batch and rollback
exposure and are only useful when later-position acceptance remains high.

## DFlash, DFlash2, and DSpark Engine

`LlamaDFlashDecoding` implements the DFlash-family block-diffusion paths. It
extracts the target layers requested by the draft GGUF, runs the draft encoder,
injects the fused rows into the draft KV cache, and decodes the complete
non-causal mask block in one call. DFlash2 adds selector candidate and transition
outputs; DSpark uses the same cache and block path with its additional Markov
and confidence heads.

### Variant detection and execution

The engine queries `llama_model_dflash_variant()` after loading the sidecar.
This reports the native loader's selected head rather than inferring a variant
from selector width or LiliCorr metadata. `DRAFT_DFLASH` accepts any DFlash-family
head, including DSpark, and selects the corresponding execution path. Explicit
`DRAFT_DSPARK`, `DRAFT_DFLASH2`, and `DRAFT_LILICORR` configurations must match
the loaded head; mismatches and non-DFlash drafts raise `ValueError` before
creating the draft context. Owned draft resources are released on failure.

`resolved_type` reports the actual execution type without changing the caller's
`SpecConfig`. DFlash2's selector width remains fixed by the GGUF and is not a
runtime tuning parameter. LiliCorr retains the draft encoder's projected target
features and passes the preceding position's projection as a separate hidden
state on every noise token. LiliCorr always decodes the full trained
`dflash.block_size`, even when `draft_n_max` is smaller, then reads at most
`draft_n_max` candidate transitions. Its projection cache follows checkpoints,
accepted-prefix recovery, and request resets. Missing anchor features raise an
error instead of reusing a projection from another position.

The resolved variant controls the draft output path:

| Variant | NextN output | Candidate selection | `draft_backend_sampling` |
|---|---|---|---|
| DFlash v1 | Masked rows | Top token from vocabulary logits | Supported |
| DFlash2 | Unmasked rows | Packed selector lattice | Not activated |
| LiliCorr | Unmasked rows | Packed candidate/transition lattice | Not activated |
| DSpark | Masked rows | Markov/confidence output | Supported where applicable |
| Inkling 2 DSpark | Unmasked rows | Context-conditioned Markov/confidence output | Supported where applicable |

The Inkling 2 DSpark sidecar declares `dflash.has_markov_context`. After each injection,
the engine retains the projected NextN rows near the current position. The
noise batch carries the previous position's row as its anchor state and zero
state on the remaining rows. Drafting resumes once the anchor state is available.
Context rows follow checkpoint restore and accepted-prefix rollback.

For each DFlash2 or LiliCorr position, the packed output contains `K` candidate token IDs
and `K x K` transition scores. The engine starts from predecessor index zero,
selects the strongest transition for that predecessor, emits the corresponding
candidate ID, and carries the selected index into the next row. When
`draft_p_min > 0`, the selected transition is normalized across that row's `K`
scores and drafting stops before a transition below the threshold.

### Lifecycle

1. **Initialize:** load and validate the external sidecar, read its target-layer,
   block, selector, RoPE, and attention metadata, create injection/noise batches,
   enable selected target input taps, and configure the resolved variant's
   output mode.
2. **Process prompt and begin:** each synchronized text decode calls
   `process_tokens()`, which passes the configured target-layer rows through device
   references or host copies to the fused encoder/KV-injection draft decode.
   After prompt evaluation, `begin()` verifies that this processing populated
   the complete draft prompt;
   later target decodes continue through the same path.
3. **Draft:** `draft()` captures a native or partial on-device checkpoint,
   decodes one anchor-plus-mask block, applies DFlash token probability,
   DFlash2 selector-transition probability, or DSpark confidence filtering,
   restores the transient noise branch, and retains the checkpoint for
   verification.
4. **Verify and commit:** the target verifies `[id_last, draft...]`. `accept()`
   clears temporary feature-row bookkeeping; rejection either removes the draft
   suffix natively or restores the checkpoint and replays only the sampled
   token plus accepted target features.
5. **Reset or close:** `clear()` empties request-local cache and sampler state;
   `close()` releases both batches, the draft context, sampler, and
   external sidecar model, then disables device feature capture on the target.

All variants currently require an external draft GGUF:

```python
llm = Llama(
    model_path="path/to/target.gguf",
    n_ctx=8192,
    n_batch=512,
    n_gpu_layers="all",
    speculative=SpecConfig(
        # DRAFT_DFLASH automatically selects the loaded DFlash-family head.
        spec_type=SpeculativeType.DRAFT_DFLASH,  # or an explicit DRAFT_DFLASH2/DRAFT_DSPARK/DRAFT_LILICORR
        draft_model_path="path/to/dflash-dflash2-or-dspark.gguf",
        draft_n_max=7,
        draft_p_min=0.0,
        draft_n_gpu_layers="all",
        # Used by DFlash v1/DSpark; remains inactive for DFlash2.
        draft_backend_sampling=True,
    ),
)
```

Testing covers compatible Qwen3.6 DFlash and Qwen3.8 DSpark target/draft pairs.
DFlash2 has been validated with `Qwen3.8-27B-Q5_K_M.gguf` and the compatible
`Qwen3.8-27B-DFlash2-Q8_0.gguf` sidecar. Short greedy comparisons matched the
ordinary decoder's output tokens, and selector drafting, verification,
acceptance, and native rollback all completed successfully. Other GGUF pairs
may work when their vocabulary, target-layer metadata, selector layout, and
embedding dimensions are compatible, but they have not yet been validated.
LiliCorr has regression coverage for block layout, lattice selection, projected
feature ownership, and rollback. End-to-end model tests require
`LLAMA_TEST_LILICORR_MODEL` and `LLAMA_TEST_LILICORR_DRAFT`.
The `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` target and matching
`NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr.gguf` sidecar passed real-model
tests on an RTX 5090. These checks cover full eight-token noise blocks,
per-call draft caps, verification and rollback, interrupted streaming and retry,
and lattice parity with direct native C API state-batch submission.

The requested minimum and maximum draft lengths are clamped to the GGUF's
`dflash.block_size`.
DFlash, DFlash2, and LiliCorr can produce at most `block_size - 1` tokens. DSpark can
produce `block_size` tokens when `dflash.sample_from_anchor=true`; otherwise it
also uses `block_size - 1`. For DFlash, `draft_p_min` filters the selected
top-token probability. For DFlash2, it filters the selected transition
probability within the current predecessor row. For DSpark, it filters the
model's predicted acceptance confidence.
DFlash, DFlash2, and DSpark use the configured, trained-clamped draft length
for the noise block; LiliCorr always uses the full trained block.
A smaller per-call `n_max` caps the returned prefix after probability filtering
and the resolved `draft_n_min` check; it does not reduce the decoded mask block.
For example, a complete three-token proposal satisfying `draft_n_min=3` can
return one token when the call specifies `n_max=1`. This preserves the full
non-causal block's predictions and matches the native driver's filtering order.
When a DSpark sidecar declares `dflash.has_confidence_head=false`, probability
filtering requires `draft_p_min=0`.

DFlash v1 and DSpark read `tokenizer.ggml.suppress_tokens` from the draft
vocabulary. CPU candidate selection masks these IDs before top-k selection
and probability normalization; compact backend candidates are also filtered
when selected on the CPU. Native output buffers are preserved. If suppression
leaves no finite candidate, drafting raises an error and restores its checkpoint.
When compact logits are available, probabilities are recomputed from the
masked logits instead of renormalizing rounded backend probabilities. A token
already selected by the backend bypasses CPU filtering, matching the native
sampler's fast path. Suppression never expands a compact candidate pool back
to the full vocabulary.

The engine keeps verification blocks atomic and checks every draft-memory
removal. Transformer drafts and recurrent/hybrid drafts with enough native
snapshot slots use suffix removal; other recurrent/hybrid drafts use a partial
on-device checkpoint plus accepted-prefix replay. A failed native removal is a
fatal state-alignment error rather than a runtime fallback trigger.

When an older DFlash draft lacks RoPE sections, llama.cpp can supply them
while creating the draft context for an M-RoPE target. Python reads the
resolved draft RoPE type after context creation. Both host and device
feature injection use `[text, text, text, 0]` for M-RoPE and IM-RoPE,
and a single position otherwise.

### Target feature selection

The draft GGUF selects the target layers. IDs range from `0` through
`target_model.n_layer()` inclusive. The last ID selects the input to the
output head, used by models such as Nemotron DFlash.

The engine reads `dflash.target_feature_tap` automatically
for both host and device transfer.

| Draft metadata | Features captured from the target |
| --- | --- |
| `layer_input` or missing key | Layer inputs, preserving the behavior of older drafts. |
| `attn_input` | Inputs to the attention block, as requested by some Qwen4 DFlash2 drafts. |

An unknown value or a target that cannot provide the requested attention
inputs raises `ValueError` during initialization. Use a compatible draft
and target pair. Switching transfer paths cannot change the required inputs.

The engine submits rows in draft `n_ubatch` chunks, preserving their target
batch indices. The draft graph combines encoding and KV injection in one decode.

### Device feature transfer

The current source can keep captured target-layer features in a native device
buffer and submit row references to the draft context. This avoids downloading,
concatenating, and uploading the target features in Python. Applications using
`Llama(speculative=...)` do not need to construct those references themselves.

The engine selects this path during construction when all of the following hold:

- The loaded native library provides `llama_set_embeddings_layer_inp_dev`,
  `llama_supports_embd_row`, and `llama_batch_ext_add_embd_row`.
- Target layer IDs are strictly increasing, matching the buffer's layer order.
- The draft backend can read the target feature buffer. Device placement alone
  does not guarantee this; unsupported placements fall back to host copies.
- The draft uses native suffix rollback without accepted-feature replay.
- The sidecar is DFlash, DFlash2, or DSpark. LiliCorr retains its host projection
  path because it needs projected anchor features.

`LLAMA_DFLASH_DEV` defaults to `1`. Set it to `0` before constructing `Llama`
to force host copies; set it to `1` or leave it unset to allow device transfer.
Changing the environment after construction does not switch an existing engine.
With `verbose=True`, startup output includes `target_features=device` or
`target_features=host`.

An unreadable device buffer, unordered taps, or a draft rollback path requiring
replay select host copies. The device-feature functions are public C APIs in
the current native build. Host mode still uses
the configured model devices and fused draft graph. Feature transfer is separate
from whether checkpoints store recurrent tensors on the device.

Device rows borrow the target's latest captured batch. They are consumed before
another target decode replaces that buffer, and the draft is closed before the
buffer is released. For manual submission and ownership rules, see
[device feature rows](LlamaBatch.md#device-feature-rows).

## N-gram Map Engines

`LlamaNGramMapDecoding` incrementally indexes verified token history and does not
load a draft model.

### K mode

`NGRAM_MAP_K` stores `n-gram key -> historical positions`. It drafts from the
latest valid match and stores acceptance feedback so a previously rejected
continuation is shortened on later attempts. In this mode, `ngram_min_hits` is
not used as a confidence gate, matching the current `llama.cpp` K behavior.

K mode retains all matching positions unless `ngram_max_entries_per_key` is set.
It generally has the highest recall and can benefit from long `M` values on
highly repetitive content.

### K4V mode

`NGRAM_MAP_K4V` stores `n-gram key -> fixed-size continuation values`. It:

1. keeps at most four recent continuations per key by default, matching
   `COMMON_NGRAM_MAX_VALUES` in `llama.cpp`;
2. chooses the most frequent continuation;
3. skips drafting unless the strongest continuation is at least twice as
   frequent as all alternatives combined; and
4. applies `ngram_min_hits` and previous acceptance feedback.

K4V is more selective and uses more token storage per key. Shorter continuation
lengths may work better because only complete M-token values are indexed.

### Direct construction

Direct construction is useful for custom engines and tests:

```python
from llama_cpp.llama_speculative import (
    LlamaNGramMapDecoding,
    SpeculativeType,
)

engine = LlamaNGramMapDecoding(
    ngram_size=8,
    num_pred_tokens=16,
    spec_type=SpeculativeType.NGRAM_MAP_K4V,
    min_hits=1,
    max_entries_per_key=4,
    sync_check_tokens=16,
)
```

The old string `mode="k"` / `mode="k4v"` argument is not supported. Pass the
corresponding `SpeculativeType` enum.

### Hybrid and recurrent targets

Transformer targets can usually discard rejected verification rows with native
KV removal. Hybrid or recurrent targets need checkpoint-backed rollback for
n-gram speculation:

```python
llm = Llama(
    model_path="path/to/hybrid-model.gguf",
    speculative=SpecConfig(
        spec_type=SpeculativeType.NGRAM_MAP_K,
        ngram_size_n=8,
        ngram_size_m=16,
    ),
    ctx_checkpoints=16,
    checkpoint_on_device=True,
)
```

On-device checkpoints avoid copying recurrent tensor payloads through host
memory. Checkpoint count and timing are exposed in `last_speculative_stats`.

MTP can use `ctx_checkpoints=0` when the target has native recurrent rollback
slots and the engine can follow target rollback. Draft rollback can still use
device checkpoints and replay. See [Hybrid checkpoint limits](../features/caching.md#hybrid-checkpoints-and-cache-misses).

## Engine Factories

### `create_spec_engine(config)`

Creates token-history-only engines that do not require initialized native model
resources. It currently creates K and K4V n-gram engines.

### `create_native_spec_engine(...)`

Creates engines that need an initialized target model/context. It currently
creates MTP, DFlash, and DSpark engines and may own an external draft
model/context. The word `native` describes those resource dependencies; the
lifecycle orchestration is still implemented in Python.

Most callers should not invoke either factory directly. `Llama` selects the
correct one from `SpecConfig`.

## Runtime Statistics

After generation, `Llama.last_speculative_stats` contains the most recent
request's metrics. Important keys include:

| Key | Meaning |
|---|---|
| `drafted`, `verified`, `accepted` | Proposal and verification token counts. |
| `begin_calls`, `draft_calls`, `process_calls`, `accept_calls` | Speculative lifecycle call counts. |
| `generated_drafts`, `accepted_drafts` | Draft-batch counts. |
| `draft_batch_acceptance_rate` | Draft batches with at least one accepted token divided by generated draft batches. |
| `accepted_draft_tokens` | Number of proposed draft tokens accepted by target verification. |
| `draft_token_acceptance_rate` | Accepted draft tokens divided by proposed tokens. |
| `mean_accepted_length` | Sampled token plus mean accepted draft prefix. |
| `acceptance_rate_per_position` | Acceptance probability at each draft position. |
| `begin_seconds`, `draft_seconds`, `accept_seconds` | Speculative engine lifecycle time outside target verification. |
| `target_decode_seconds` | Host time spent submitting target decode work. |
| `target_sync_seconds` | Time spent waiting for target decode/verification to complete. |
| `process_seconds` | Hidden-state processing and draft-context catch-up after the target synchronization boundary. |
| `checkpoint_captures`, `checkpoint_restores`, `checkpoint_verification_reuses` | Checkpoint operations and draft-time checkpoints reused for verification. |
| `checkpoint_native_captures`, `checkpoint_native_restores` | Native suffix-removal checkpoint operations. |
| `checkpoint_device_captures`, `checkpoint_device_restores` | Partial on-device state checkpoint operations. |
| `checkpoint_native_verification_rollbacks` | Draft contexts realigned directly after target native rollback. |
| `checkpoint_buffer_bytes` | Total serialized metadata buffer bytes allocated for on-device checkpoints. |
| `checkpoint_capture_seconds`, `checkpoint_restore_seconds` | Checkpoint overhead. |
| `verification_steps` | Target verification batches that contained draft tokens. |
| `rollbacks`, `native_rollbacks`, `checkpoint_rollbacks` | Target rollback paths. |
| `acceptance_rate` | Accepted draft tokens divided by target-verified draft tokens. |
| `generation_tokens`, `generation_seconds`, `generation_tokens_per_second` | Delivered-token throughput from speculative-phase start through the last token, including TTFT. |
| `time_to_first_token_seconds` | Time to first generated token. |
| `sustained_tokens`, `sustained_seconds`, `sustained_tokens_per_second` | Throughput after the first token, excluding TTFT. |

`decode_tokens`, `decode_seconds`, and `decode_tokens_per_second` remain aliases
for the corresponding generation measurements.

With `verbose=True`, the same information is printed in a multi-line summary at
the end of `Llama.generate`.

## Benchmarking and Tuning

MTP and n-gram draft lengths are independent parameters. The general benchmark
CLI uses `--mtp-draft-tokens` for MTP and `--ngram-draft-tokens` for n-gram
methods. DFlash, DFlash2, and DSpark use `--draft-tokens` in their dedicated
example.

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
  --temperature 0 \
  --ignore-eos
```

N-gram speedups are workload-sensitive. Repetitive structured output can benefit
substantially, while low-repetition prose can be neutral or slower. Model-backed
acceptance also depends on the target, draft tensors, sampling settings, prompt,
and configured draft length. Measure TTFT, sustained speed, acceptance by
position, target decode/sync time, and rollback cost together. For DFlash v1,
DSpark, and other vocabulary-sampling engines, keep backend sampling enabled
unless profiling shows otherwise. DFlash2 always selects from its compact
selector lattice and therefore reports backend sampling as inactive.

Compare host and device feature transfer with the same prompt, draft length,
sampling settings, and output token count. Warm each path before measuring and
repeat or interleave measurements to reduce ordering effects. A lower
`process_seconds` does not guarantee higher total throughput: draft computation,
target verification, and acceptance also contribute. Raising DSpark's
`draft_p_min` can improve the acceptance fraction while discarding useful draft
work and slowing generation. See the [runnable comparison guide](../examples/speculative-decoding.md#compare-host-and-device-feature-transfer).

## Limitations and Lifecycle Notes

### Native draft positions and image batches

`LlamaSpecEngine.draft_at_position(..., pos0=...)` takes the native position of
the anchor token, independently of the token-history length. It delegates to the
existing `draft(n_past=...)` interface, whose `n_past` keyword also denotes a
position. Existing engine subclasses can continue implementing `draft()`.

DFlash-family engines skip embedding batches with multiple rows pinned to the
same position (the first and last row positions match), following llama.cpp's
image handling. Injecting these rows can exhaust a windowed draft cache. Single
embedding rows and batches with advancing positions still pass through normally.

High-level speculative generation requires generated-token native positions
consistent with the Python token cursor.
It checks the next native target position against the token cursor and rejects a
mismatch before drafting: target verification and rollback still use token-based
positions. MTMD records media spans using the helper's returned native position.

The MTMD chat handler accepts prefilled prompts for `NGRAM_MAP_K` and
`NGRAM_MAP_K4V`. Media is evaluated by MTMD first; n-gram history and lookup keys
retain negative media IDs, while proposals are truncated before the first such
ID so only vocabulary tokens are drafted. MTP consumes every media sub-batch
through a post-decode callback, preserving embedding positions and forwarding
right-shifted target hidden states to its draft context. Qwen3.5-9B-MTP with its
matching projector is covered by high-level image tests under native and device
rollback modes. See the [image-chat example](../examples/vision/vision-qwen.md#mtp-image-chat).
DFlash-family engines use the same callback to consume target-layer features.
Media rows with advancing positions are injected into the draft cache. Pinned
image batches follow the native skip rule above. Inkling 2 DSpark also retains
the projected NextN state for use at the next draft anchor. The complete prompt
must fit the context so the target and draft can be rebuilt together.

### Draft checkpoint lifetime

MTP and DFlash checkpoints belong to one engine and its current capture.
Capturing a new checkpoint makes an older capture stale. `clear()`, `close()`,
and a failure during restoration also invalidate the capture identity. Restoring an old
checkpoint or one from another engine raises `RuntimeError` before native restore.
This preliminary rejection does not invalidate the current valid capture.
The same valid draft-time checkpoint can still be reused during verification.
MTP's native `rollback_verified()` also validates the capture before mutating
state. Native rollback failures invalidate it. This path keeps the accepted
hidden row directly; accepted feature blocks are copied only when restoration
and replay are necessary, including media rows that share a native position.
MTP's transient checkpoint copies its boundary `pending_h` row and restores it
with the draft context; verification rows are rebuilt on the replay path.

These transient checkpoints are separate from `HybridCheckpointCache` prompt
history and from `LlamaState`. A complete target snapshot does not include draft
hidden states, pending features, or sampler progression. See
[state restoration](../core/Llama.md#save_state-and-load_statestate).
After `load_state()`, speculative generation requires a fresh request with
`reset=True` and the complete text prompt; `reset=False` raises `RuntimeError`
because the public snapshot did not restore draft state.

### Prefix-cache reuse and `reset`

`HybridCheckpointCache` currently saves and restores only the target context.
Model-backed speculative engines also maintain draft-side state. For MTP this
includes the draft context and the `pending_h` hidden-state handoff, which must
remain at exactly the same token position as the target.

`generate()` defaults to `reset=True`. Without speculative decoding, that mode
attempts to reuse the longest matching target prefix. With a speculative engine
enabled, the current implementation instead clears the target and engine state
together before prompt evaluation. Restoring only the target cache without a
matching draft checkpoint could leave the two contexts misaligned. Consequently,
cross-request longest-prefix reuse is not currently available while speculative
decoding is enabled through ordinary text generation. An explicit MTMD prefill
handoff follows its own path and preserves the already evaluated prompt for
MTP and n-gram engines. MTP media requests rebuild both contexts before prefill
and require the complete prompt to fit without context shifting. These behaviors
are separate from checkpoints and
rollback inside one speculative generation.

Do not use `reset=False` as a cache-reuse workaround. It blindly appends the
provided tokens to the existing context instead of performing prefix matching.
It is safe only for callers that manage the low-level token stream and pass
strictly new suffix tokens. Supporting general prefix reuse requires a coupled
checkpoint containing both the target state and the corresponding speculative
state.

* MTMD-prefilled generation supports MTP, DFlash-family, and n-gram engines
  with compatible target models and projectors.
* Current engines support only `seq_id=0`; parallel sequence decoding is not yet
  supported.
* Speculation still runs target verification. Low acceptance or expensive
  rollback can make it slower than ordinary decoding.
* Greedy runs can diverge from ordinary output because different verification
  batch shapes may change rounding and the order of close logits, including with
  quantized weights. Benchmarks report the first divergent token as a diagnostic.
  See [quantization and batch shapes](../features/caching.md#quantization-and-batch-shapes).
* Explicitly call `Llama.close()` in long-running applications so external draft
  resources are released before interpreter shutdown.

## Deprecated APIs

`LlamaDraftModel` and `Llama(draft_model=...)` remain for legacy stateless
callbacks. They do not use the stateful engine lifecycle, native recurrent
rollback, phase statistics, or MTP resource management. New code should use
`SpecConfig`.

`LlamaPromptLookupDecoding` is no longer part of this module. Use
`NGRAM_MAP_K` or `NGRAM_MAP_K4V` instead.

## Related Links

* [Index/Home](https://github.com/JamePeng/llama-cpp-python/blob/main/docs/wiki/index.md)
* [Llama Core](https://github.com/JamePeng/llama-cpp-python/blob/main/docs/wiki/core/Llama.md)
* [MTP example](https://github.com/JamePeng/llama-cpp-python/blob/main/examples/high_level_api/high_level_api_mtp_speculative.py)
* [DFlash/DFlash2/DSpark example](https://github.com/JamePeng/llama-cpp-python/blob/main/examples/high_level_api/high_level_api_dflash_dspark_speculative.py)
* [DFlash2 walkthrough](https://github.com/JamePeng/llama-cpp-python/blob/main/docs/wiki/examples/dflash2-speculative-decoding.md)
* [DFlash2 overview](https://inco.ai/blog/dflash2/)
* [Speculative benchmark](https://github.com/JamePeng/llama-cpp-python/blob/main/examples/benchmark/benchmark_speculative.py)
