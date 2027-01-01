---
title: llama.cpp ctypes Bindings
module_name: llama_cpp.llama_cpp
source_file: llama_cpp/llama_cpp.py
last_updated: 2027-01-01
version_target: "latest"
---

# llama.cpp ctypes Bindings

## Overview

The low-level Python bindings for `llama.cpp` and ggml are maintained directly
in the source tree. Because this interface follows the bundled native code, the
source files are the authoritative and most current reference.

## Source References

Refer to the following files according to the level of API you need:

- [`llama_cpp/llama_cpp.py`](../../../llama_cpp/llama_cpp.py) for the direct
  Python bindings corresponding to the `llama.cpp` C API.
- [`llama_cpp/_ggml.py`](../../../llama_cpp/_ggml.py) for GGML allocators,
  backends, schedulers and selected tensor operations.
- [`llama_cpp/_internals.py`](../../../llama_cpp/_internals.py) for the managed
  internal Python wrappers built on top of those bindings.
- [`llama_cpp/llama.py`](../../../llama_cpp/llama.py) for the high-level public
  `Llama` interface used by applications.

For the native declarations against which these bindings are maintained, refer
to the headers under [`vendor/llama.cpp`](../../../vendor/llama.cpp). General
application usage is documented in [Llama](../core/Llama.md).
For managed internal batch builders and their native conversion paths, see
[Llama Batch](LlamaBatch.md). See the [C++ bridge TODO list](#apis-requiring-a-c-bridge)
for native APIs that ctypes cannot call directly.

## Native 1.0 API compatibility

Use native libraries built from the vendor revision shipped with the Python
package. The 1.0 API removes deprecated exports; Python no longer binds those
names. Existing low-level callers should migrate as follows:

| Removed API | Replacement |
|---|---|
| `llama_load_model_from_file`, `llama_free_model`, `llama_new_context_with_model` | `llama_model_load_from_file`, `llama_model_free`, `llama_init_from_model` |
| `llama_n_ctx_train`, `llama_n_embd`, `llama_n_layer`, `llama_n_head`, `llama_n_vocab` | Corresponding `llama_model_n_*` queries; use `llama_vocab_n_tokens` for vocabulary size. |
| `llama_token_get_*`, `llama_token_is_*` | Corresponding `llama_vocab_get_*` and `llama_vocab_is_*` queries. |
| `llama_token_bos/eos/eot/sep/nl/pad` and `llama_token_fim_*` | Corresponding `llama_vocab_*` accessors. |
| `llama_add_bos_token`, `llama_add_eos_token` | `llama_vocab_get_add_bos`, `llama_vocab_get_add_eos` |
| `llama_get_state_size`, `llama_copy_state_data`, `llama_set_state_data` | `llama_state_get_size`, `llama_state_get_data`, `llama_state_set_data`; copy/set calls require an explicit buffer size. |
| `llama_load_session_file`, `llama_save_session_file` | `llama_state_load_file`, `llama_state_save_file` |
| `llama_set_warmup` | Perform warmup evaluations explicitly. There is no replacement toggle. |
| `llama_sampler_init_grammar_lazy` | `llama_sampler_init_grammar_lazy_patterns`; triggers are regex patterns rather than literal trigger words. |

The native CLS accessor and the managed `LlamaModel.token_cls()` were removed.
Use `token_bos()` only if the model defines BOS as its classification token.

`llama_context_params` no longer contains `defrag_thold`. GGML removes
`GGML_OP_ADD1`, `GGML_OP_DIAG_MASK_INF`, and `GGML_OP_DIAG_MASK_ZERO`; subsequent
operation IDs have changed across vendor revisions. Read `GGML_OP.GGML_OP_COUNT`
from the bindings that match your native build and use named members when
inspecting tensor operations.
The removed `GGML_PREC_DEFAULT` alias is replaced by `GGML_PREC_UNDEFINED`.

## Model loading and layer queries

Start with `params = llama_model_default_params()`. If `params.no_alloc` is
true, the ctypes binding passes `LLAMA_LOAD_MODE_NONE` to native loaders
that take `llama_model_params` by value. It leaves the caller's `params.load_mode`
unchanged, so the same parameters can be reused after clearing `no_alloc`.

Pass a live model handle to these queries. The managed `LlamaModel` and
public `Llama` wrappers expose the same methods.

| Native binding | Python method | Result |
| --- | --- | --- |
| `llama_model_n_layer(model)` | `n_layer()` | Logical layer count excluding NextN prediction layers. |
| `llama_model_n_layer_nextn(model)` | `n_layer_nextn()` | Number of NextN prediction layers. |
| `llama_model_n_layer_offload(model)` | `n_layer_offload()` | Weight layer count for device placement (`uint32_t`). Requires the [staging extension](#optional-staging-extensions). |
| `llama_model_n_layer_swa(model)` | `n_layer_swa()` | Number of layers using sliding-window attention. |
| `llama_model_n_swa(model)` | `n_swa()` | Sliding-window size in tokens. |
| `llama_model_n_embd_nextn(model)` | `n_embd_nextn()` | Floats per NextN/MTP state row. |

See [model inspection](../core/Llama.md#model-inspection) for a working example.

## Model quantization

Start with `params = llama_model_quantize_default_params()` and set
`params.ftype` to a `llama_ftype` value. See the
[quantization example](../../../examples/low_level_api/quantize.py) for file handling.

The ternary format PTQ1_0 has separate enum members for
model files (`llama_ftype.LLAMA_FTYPE_MOSTLY_PTQ1_0`), GGML files
(`GGMLFType.GGML_FTYPE_MOSTLY_PTQ1_0`) and tensors (`GGMLType.GGML_TYPE_PTQ1_0`).

The native `llama_model_quantize_params` structure now ends with
`dkl_probes`. Rebuild custom libraries against the matching vendor revision.
A layout mismatch can corrupt memory even when retrieving defaults.

Leave `dkl_probes` null for ordinary quantization. To guide type selection
with measured delta-KL scores, supply an importance matrix (`imatrix`) and
set either `target_bpw` (bits per weight) or `target_size` (bytes).
For each tensor, measure a finite, positive score using the type returned by
[`llama_quant_get_fallback_type(tensor, GGMLType.GGML_TYPE_Q2_K)`](#quantization-and-memory-queries).
The quantizer ignores scores for other types and rejects duplicate name/type pairs.

Given the configured `params` and measured `rows` of `(name_bytes, ggml_type, dkl)`,
leave the last entry zero-initialized for the null name. Keep `probes` alive
until `llama_model_quantize()` returns.

```python
from llama_cpp import llama_model_probe_data

probes = (llama_model_probe_data * (len(rows) + 1))()
for i, (name, tensor_type, score) in enumerate(rows):
    probes[i] = llama_model_probe_data(name, tensor_type, score)
params.dkl_probes = probes
```

## GGML graph operations

These optional functions in `llama_cpp._ggml` operate on native graphs.
Calling one on a build that lacks its symbol raises `RuntimeError`.

| Operation | Usage |
|---|---|
| `ggml_flash_attn_ext_set_sinks(a, sinks)` | Supply one F32 sink per query head. Pass `None` to clear the sinks. |
| `ggml_flash_attn_ext_set_bias(a, bias, bias_idxs)` | Supply an F32 bias table and I32 indices. Pass `None` for both to clear the bias. Supplying a table without indices triggers a native assertion in the bundled revision. |
| `ggml_mul_mat_ext` / `ggml_mul_mat_id_ext` | Build dense or expert matrix products. Use `ggml_needs_scale(weight_type)` to check whether to supply a weight scale. |
| `ggml_get_compute_type(ctx)`, `ggml_set_compute_type(ctx, type)` | Read or set the result type for subsequent `MUL_MAT` and `MUL_MAT_ID` operations. Choose F32 (default) or BF16. |
| `ggml_set_type(tensor, type)` | Override one such result immediately after creating the operation, before allocation or use by another operation. Views are unsupported. |

For BF16, check both the operation and its consumers with
`ggml_backend_dev_supports_op(device, op)`. The new `compute_type` field
changes the native `ggml_context` layout.

Existing callers can still use `ggml_flash_attn_ext_add_indexed_bias` and
`ggml_flash_attn_ext_has_indexed_bias`. GGML marks both deprecated. The
suggested query replacement, `ggml_flash_attn_ext_bias_is_indexed`, is an
internal inline helper with no exported symbol.

### Allocators and schedulers

The bindings cover the public functions in
[`ggml-alloc.h`](../../../vendor/llama.cpp/ggml/include/ggml-alloc.h) and
[`ggml-backend.h`](../../../vendor/llama.cpp/ggml/include/ggml-backend.h).
Use a representative worst-case graph when planning buffers.

| Task | Graph allocator | Backend scheduler |
| --- | --- | --- |
| Measure sizes in bytes | `ggml_gallocr_reserve_n_size` | `ggml_backend_sched_reserve_size` |
| Reserve buffers | `ggml_gallocr_reserve` or `ggml_gallocr_reserve_n` | `ggml_backend_sched_reserve` |
| Allocate the graph | `ggml_gallocr_alloc_graph` | `ggml_backend_sched_alloc_graph` |
| Share a parent's buffers | `ggml_gallocr_new_child` | `ggml_backend_sched_new_child` |
| Check before reusing a graph | `ggml_gallocr_can_reuse` | `ggml_backend_sched_can_reuse` |
| Release each handle | `ggml_gallocr_free` | `ggml_backend_sched_free` |

Run graphs that share buffers one at a time. Child schedulers require the
same devices and buffer types. Call `ggml_backend_sched_synchronize` before
switching after asynchronous work. If the reuse check fails, rebuild and
allocate the graph again.

Use `ggml_backend_sched_set_copy_callback` to intercept weight copies,
`ggml_backend_meta_device` to group devices, and
`ggml_backend_compare_graph_backend` to compare results. Keep Python
callbacks and their user data alive while native code can call them.

## Sampler parameters

The current penalties constructor is
`llama_sampler_init_penalties(n_vocab, penalty_last_n, penalty_repeat,
penalty_freq, penalty_present)`: pass the vocabulary size first. The Python
binding and managed `LlamaSampler.add_penalties()` use this five-argument form.
Repeat penalty must be positive; frequency and presence penalties must be finite.

The raw penalties and DRY constructors clamp negative history lengths to zero,
disabling their histories. Resolve a context-size sentinel before calling the
C API. The public `Llama` methods resolve `-1` to `n_ctx_seq()` and preserve
`0` as disabled. Standalone internal `LlamaSamplingContext` construction only
has a model, so its `-1` fallback uses `model.n_ctx_train()`.

DRY takes a vocabulary handle, not a model or context handle. With DRY enabled,
native code skips empty sequence breakers, truncates each to 40 bytes before
deduplication, and processes at most `LLAMA_DRY_MAX_SEQ_BREAKERS = 64` distinct
breakers. Each distinct breaker requires a vocabulary scan during initialization.
This constant is a macro exposed by Python, not a new DLL function.

Use `llama_sampler_init_temp_ext(t, delta, exponent)` for dynamic temperature.
Adaptive-P, Mirostat, greedy, and distribution samplers select a token and belong
at the end of a manually assembled chain. `llama_sampler_sample()` both samples
and accepts a token; do not call `llama_sampler_accept()` again for that token.
For several outputs from one sampler, consume outputs in order without gaps.
Chain addition transfers ownership; free the chain once rather than freeing its
children separately. See [high-level sampling](../core/Llama.md#sampling-parameters-and-precedence)
for request defaults and Mirostat precedence.

## Vocabulary and tokenization

`llama_model_get_vocab(model)` returns a borrowed vocabulary handle; keep the
model open while querying it. `llama_vocab_type(vocab)` returns a member of
`LlamaVocabType`, including `LLAMA_VOCAB_TYPE_PLAMO3 = 8`. The separately exposed
`llama_vocab_pre_type` enum follows the internal `llama-vocab.h`, including
`SOPRANO = 65`, `TEKKEN_NUM3 = 66`, `ZONOS3 = 67`, and `RAON = 68`; it is not the return type of
`llama_vocab_type()` and does not imply a public pre-tokenizer query function.

Special-token queries preserve `LLAMA_TOKEN_NULL` (`-1`) for absent tokens.
Use `llama_vocab_is_eog()` to test generation termination, since EOS and EOT
can both end generation. `llama_vocab_get_text()` returns copied native token
text, while `llama_token_to_piece()` produces rendered token bytes. The
suppressed-token query returns borrowed storage; `LlamaModel.suppress_tokens()`
copies it into a Python list.

`llama_tokenize()` takes an explicit input byte length, so embedded NUL bytes
are supported. Its `add_special` flag enables model-configured special-token
insertion; the high-level native tokenizer retains the historical `add_bos`
parameter name for this flag. `parse_special` separately controls recognition
of special-token text. A negative result usually gives the required token
capacity, but `INT32_MIN` indicates overflow and must not become an allocation
size. The managed tokenizer raises `RuntimeError` for that sentinel.

The output arguments of `llama_token_to_piece()` and `llama_detokenize()`
require writable storage, such as `ctypes.create_string_buffer()`, with lengths
in bytes. Do not pass immutable Python bytes as output buffers. Token pieces
are not NUL-terminated; use the returned byte count instead of `.value` when
the result may contain embedded NUL bytes.

## Optional staging extensions

The staging APIs in [`llama-ext.h`](../../../vendor/llama.cpp/src/llama-ext.h)
allow breaking changes and C++ types. Python binds model queries, quantization
helpers, graph reservation, pooling spans and attention scopes. Assign entries
with `llama_batch_ext_set_pool_span`, set a span's role with
`llama_batch_ext_set_pool_span_type`, and read its output by ID with
`llama_get_embeddings_pool_span`. `LLAMA_MAX_POOL_SPANS` (64) is the pooling
limit. Query `llama_n_spans_max(ctx)` for the active limit per microbatch,
which can be higher for decision heads. For packed questions, set each entry's
scope with `llama_batch_ext_set_attn_scope`.
See the [batch submission rules](LlamaBatch.md#submission-and-outputs)
for range and context restrictions.

Each binding accepts a plain C symbol and platform-specific MSVC, Mach-O, and
ELF C++ symbol names. These are alternative export names for one function,
not separate APIs. These aliases apply to the remaining staging declarations;
promoted functions resolve their plain C export names.

These bindings are optional at import. An explicit call raises `RuntimeError`
when its symbol is unavailable; importing the package does not make an older
native build support the API. Successful symbol resolution establishes neither
model nor backend support.

### Architecture and decision-head queries

| Binding | Result |
|---|---|
| `llama_arch_name(arch)` | Canonical architecture name as Python `bytes`, or `b"unknown"`. |
| `llama_arch_supports_sm_tensor(arch)` | Whether the architecture supports `LLAMA_SPLIT_MODE_TENSOR`. |
| `llama_arch_supports_mixed_batch(arch)` | Whether token and embedding inputs can share a native microbatch. |
| `llama_arch_supports_save(arch)` | Whether native model saving supports the architecture. |
| `llama_model_decision_label(model, i)` | Decision-head label as Python `bytes`, or `None` past the label list. |

The architecture queries take integer `llm_arch` values from the loaded native
build's [`llama-arch.h`](../../../vendor/llama.cpp/src/llama-arch.h). These IDs
are not model handles and can change between builds. Python does not provide a
stable architecture-ID enumeration. Decision-label indices are `uint32_t`;
the model must remain open during the call. Returned strings are copied into
Python bytes and require no native free.

### Quantization and memory queries

Pass arguments positionally. For per-device queries, use
`dev = llama_model_get_device(model, i)` with
`0 <= i < llama_model_n_devices(model)`. Keep the model open while using
the borrowed handle.

| Binding | How to read the result |
| --- | --- |
| `llama_quant_get_fallback_type(tensor, type)` | GGML type compatible with the tensor shape. Pass a tensor type such as the integer returned by `llama_ftype_get_default_type(ftype)`. |
| `llama_get_memory_available()` | Host RAM available without swapping, in bytes. Zero means unknown. |
| `llama_model_lazy_size(model)` | Bytes of host weights read on demand from the mapped file. |
| `llama_model_moe_cache_host_experts_size(model)` | Total bytes of host experts eligible for device caching, including scales. This value measures eligible weights, not allocated cache memory. |
| `llama_model_moe_cache_borrow_n_tokens(model, dev)` | Largest microbatch in tokens that keeps experts in the device compute buffer. Zero means the device lends no buffer. |
| `llama_get_moe_cache_borrow_size(ctx, dev)` | Bytes used for cached experts, or the planned size with `no_alloc=True`. |
| `llama_get_compute_shareable(ctx)` | Whether a compatible paired context can share compute buffers. A true result alone does not confirm sharing is active. |
| `llama_test_get_moe_cache_borrow_info(ctx, dev)` | Diagnostic snapshot with cached layer count (`n_layers`), microbatch limit (`n_tokens`) and fill count (`n_fill`). |
| `llama_test_get_moe_cache_host_info(ctx)` | Returns a `llama_test_moe_cache_host_info` snapshot by value. Check `n_slots` for host capacity, `device_misses`, `hits`, `misses` and `fallback` for expert uploads, and `large_hits` and `large_misses` for large batches. |

### Sequence state and feature capture

`llama_state_seq_compat_id(ctx)` and
`LlamaContext.state_seq_compat_id()` expose the same 64-bit ID as
[`Llama.state_seq_compat_id()`](../core/Llama.md#model-inspection).

`llama_uses_kv_rows(ctx)` reports whether fused KV rows are active.
Both `LlamaContext` and `Llama` expose `uses_kv_rows()`.

Call `llama_set_embeddings_layer_inp_attn(ctx, True)` before decoding to
capture attention inputs for layers enabled with `llama_set_embeddings_layer_inp`.
It returns `False` if unsupported. Pass `False` to restore layer inputs.
The [DFlash engine](LlamaSpeculative.md#target-feature-selection) handles
this choice automatically.

## Public speculative decoding API

`llama_model_dflash_variant(model)` returns `llama_dflash_variant` as a C enum
(`ctypes.c_int`): `NONE=-1`, `DFLASH=0`, `DFLASH2=1`, `DSPARK=2`, or
`LILICORR=3` (with the `LLAMA_DFLASH_VARIANT_` prefix). The native model loader
selects the head. This required C export has no C++ aliases and is exposed by
the managed `LlamaModel.dflash_variant()` method. Use it for driver routing;
selector width is a layout query rather than a complete variant discriminator.

Eighteen former staging declarations now live in
[`llama.h`](../../../vendor/llama.cpp/include/llama.h), including NextN output
capture, layer-input capture, device rows, peer-context access, and the three
DFlash selector/target-layer queries. These are required C bindings with no
C++ symbol aliases. `llama_set_embd_state_src` is renamed to
`llama_set_ctx_state_src`; the managed context method is now
`LlamaContext.set_ctx_state_src(source)` as well. NextN row offsets and counts
remain `ctypes.c_int64` on every platform.

The following bindings support DFlash-family feature transfer:

| Binding | Purpose |
|---|---|
| `llama_set_embeddings_layer_inp_dev(ctx, value)` | Capture enabled target layer inputs in a device buffer, with rows in input batch order and layers in ascending ID order. Configure before decoding. |
| `llama_supports_embd_row(ctx)` | Report whether the draft context's backends can read the feature buffer of its `ctx_other`. Enable capture on the peer before querying. |
| `llama_batch_ext_add_embd_row(batch, seq_id, row)` | Append a borrowed device feature row. Returns its batch index or a negative add error code; positions must be set separately. |

For NextN/MTP transfers, allocate `n_rows * llama_model_n_embd_nextn(model)`
float32 values. Device rows start at zero and include one pending row per
sequence after the `llama_n_batch(ctx)` batch rows.

| Binding | Purpose |
|---|---|
| `llama_set_embeddings_nextn_dev(ctx, value)` | Enable unmasked NextN capture in a device buffer; returns whether the buffer can be used. |
| `llama_get_embeddings_nextn_rows(ctx, row0, n_rows, out)` | Copy device state rows to caller-owned float32 storage. |
| `llama_set_embeddings_nextn_rows(ctx, row0, n_rows, data)` | Copy host float32 rows into the device state buffer, including reserved pending rows. |
| `llama_set_ctx_state_src(ctx, ctx_src)` | Borrow `ctx_src`'s device state buffer for draft inputs; `None` detaches it. |
| `llama_batch_ext_set_embd_state_row(batch, idx, row)` | Assign an entry's state row. All submitted entries must use device state rows, or none may use them. |

The managed speculative engine checks backend support before selecting device
transfer, with host copies as the fallback when device transfer is rejected.
A missing public C export prevents import and requires matching native libraries. See
[device feature transfer](LlamaSpeculative.md#device-feature-transfer) and
[batch ownership](LlamaBatch.md#device-feature-rows).

## APIs requiring a C++ bridge

These TODOs cover unbound `LLAMA_API` and `GGML_API` functions whose
signatures expose C++ strings or containers. For multimodal APIs, see
the [MTMD bridge TODOs](MTMDCppBindings.md#apis-requiring-a-c-bridge).

Resolving a symbol does not let ctypes construct or destroy C++ containers.
Keep those objects in C++ and expose a C ABI with explicit lengths, buffer
capacities and ownership. Copying a pointer into an output array leaves
ownership of the underlying tensor or buffer with the native object.

### llama-ext queries

[`llama-ext.h`](../../../vendor/llama.cpp/src/llama-ext.h) declares these staging APIs.

**Architecture and decision heads**

- [ ] `llama_arch_all()` — Copy the `std::vector<llm_arch>` into an array of architecture IDs.
- [ ] `llama_arch_from_string(name)` — Convert the input bytes to a `std::string` and return the architecture ID.
- [ ] `llama_arch_kv_name(arch, key)` — Copy the returned `std::string` into a caller-owned buffer.
- [ ] `llama_model_decision_calibration(model, name)` — Copy the `std::vector<float>` of raw/calibrated pairs. A missing table returns zero pairs.

**Memory and quantization**

- [ ] `llama_get_memory_breakdown(ctx)` — Flatten the `llama_memory_breakdown` map into rows keyed by buffer type, with model, context and compute bytes.
- [ ] `llama_memory_get_tensors(mem)` — Copy the `std::vector<ggml_tensor *>` into an array of borrowed tensor pointers.
- [ ] `llama_memory_get_buffers(mem)` — Copy the `std::vector<ggml_backend_buffer_t>` of buffers touched by a state write. Empty caches return zero buffers.
- [ ] `llama_quant_get_tensors(model, name)` — Return all matching pointers from the `std::vector<ggml_tensor *>`, including tied weights. Upstream plans to remove this helper during the quantization refactor.

### DFly2 bridge TODO

[`llama-ext.h`](../../../vendor/llama.cpp/src/llama-ext.h) declares the HY4 Flash
drafting API in C++:

```cpp
LLAMA_API bool llama_dfly_draft(llama_context * ctx, std::vector<llama_dfly_request> & requests, int32_t n_draft);
```

- [ ] `llama_dfly_draft(ctx, requests, n_draft)` — Accept `seq_id`, `anchor`
  and `pos` per sequence. Copy each request's token and confidence vectors
  into caller-owned buffers with per-sequence counts.

Native HY4 Flash DFly2 now allows a quantized target KV cache and an
`mmproj`. It still requires causal attention and a dedicated draft model.
Python recognizes [`draft-dfly`](LlamaSpeculative.md#speculativetype) but
rejects execution until the bridge and DFly2 engine are available.

### Internal GGUF writer

This helper is declared in [`ggml-impl.h`](../../../vendor/llama.cpp/ggml/src/ggml-impl.h).

- [ ] `gguf_write_to_buf(ctx, buf, only_meta)` — Copy the serialized `std::vector<int8_t>` into a byte buffer and report its length. Preserve metadata-only mode.
