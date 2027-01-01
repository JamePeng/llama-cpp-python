---
title: Llama Class
module_name: llama_cpp.llama
source_file: llama_cpp/llama.py
class_name: Llama
last_updated: 2027-01-01
version_target: "latest"
---

# Llama

## Overview

The `Llama` class is the core, high-level Python wrapper for a `llama.cpp` model. It handles model loading, memory management (KV cache), tokenization, and generation (both base text completion and chat formatting). It includes advanced features like dynamic LoRA routing, dual-mode hybrid/recurrent checkpointing, speculative decoding, and context shifting.

## Role in the Library

`Llama` is the main user-facing entry point for loading a GGUF model and
creating a native `llama.cpp` context. It exposes completion, chat, tokenization,
embedding, state, sampling, and runtime configuration APIs through one managed
object.

Use `Llama` when one application needs a general-purpose model interface.
For embedding-only applications, `LlamaEmbedding` provides embedding-oriented
defaults and additional reranking helpers while inheriting the same model and
context lifecycle.

For manual context submission, see [Llama Batch](../modules/LlamaBatch.md) for
the internal builders, range limits, output indices, and cleanup rules.

## Constructor (`__init__`)

Initialize the model and context. Normal inference construction allocates model
and context resources according to the loading and offloading parameters.
`vocab_only=True` avoids loading weight tensors, while `no_alloc=True` simulates
model allocation for inspection and planning rather than inference.

For HTTP deployments, check the [Python server settings](../features/multi-model.md#per-model-settings).
The server has its own defaults for GPU offloading, batch size, context length and logits.

### Core Model & Hardware Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model_path` | `str` | **Required** | Model file path (GGUF format) |
| `model_shards` | `Optional[Sequence[str]]` | `None` | Extra GGUF files, including external PLE tables. The main model stays first; repeated paths are deduplicated. Native numbered-shard discovery and validation still apply. |
| `mmproj_path` | `Optional[str]` | `None` | Optional multimodal projection GGUF. When provided, `Llama` creates a generic MTMD chat handler; it replaces an explicitly supplied `chat_handler`. Prefer passing it by keyword. |
| `n_gpu_layers` | `Union[int, Literal["auto", "all"]]` | `"auto"` | Maximum number of model layers stored in VRAM:<br>• `auto`/`-1`: auto-selected by llama.cpp<br>• `all`/`-2`: all possible layers<br>• positive integer N: offload up to N layers<br>• `0`: disable layer offload |
| `cpu_moe` | `bool` | `False` | Keep MoE expert weights on the CPU across all layers. Takes precedence over `n_cpu_moe`. |
| `n_cpu_moe` | `int` | `0` | Keep expert weights in the first N model layers on the CPU. See [CPU MoE on hybrid processors](#cpu-moe-on-hybrid-processors). |
| `split_mode` | `int` | `LLAMA_SPLIT_MODE_LAYER` | Choose [how to distribute the model across GPUs](#gpu-split-modes). |
| `load_mode` | `int` (`llama_load_mode`) | `LLAMA_LOAD_MODE_AUTO` | How model data is loaded. `AUTO` lets llama.cpp choose from device capabilities; the explicit `LLAMA_LOAD_MODE_*` values are described below. |
| `lazy_mode` | `int` (`llama_lazy_mode`) | `LLAMA_LAZY_MODE_AUTO` | Controls on-demand reads for architecture-marked tensors when mmap is active. |
| `main_gpu` | `int` | `0` | Device index for single-GPU mode (`LLAMA_SPLIT_MODE_NONE`). RPC devices precede selected local GPUs in the device order. |
| `tensor_split` | `Optional[List[float]]` | `None` | Proportional split of tensors across GPUs (max `LLAMA_MAX_DEVICES`). With RPC, supply one value per selected remote and local GPU device, in device order. |
| `rpc_servers` | `Optional[Union[str, Sequence[str]]]` | `None` | RPC endpoints as `host:port` strings or one comma-separated string. Each endpoint may expose multiple devices. Requires an available RPC backend and compatible server. |
| `rpc_local_devices` | `Optional[Sequence[str]]` | `None` | Local GPU device names to include after RPC devices. `None` selects default local GPUs; `[]` selects only remote devices. Requires `rpc_servers`. |
| `kv_overrides` | `Optional[Dict[str, Union[bool, int, float, str]]]` | `None` | Key-value overrides for the model metadata. |
| `vocab_only` | `bool` | `False` | Load model metadata and vocabulary without weight tensors. |
| `check_tensors` | `bool` | `False` | Validate tensor data while loading the model. This increases load time. |
| `use_extra_bufts` | `bool` | `True` | Allow extra backend buffer types, including supported weight-repacking paths. |
| `no_host` | `bool` | `False` | Bypass the ordinary host buffer so compatible extra buffer types can be used. Advanced backend option. |
| `no_alloc` | `bool` | `False` | Simulate tensor allocation for [model inspection](#model-inspection). Overrides `load_mode` with `LLAMA_LOAD_MODE_NONE`. |
| `load_mtp` | `bool` | `False` | Load the target model's NextN/MTP tensors. This is enabled automatically for built-in MTP through `speculative`; normally it should not be set manually. |
| `numa` | `Union[bool, int]` | `False` | [CPU thread placement](#numa-strategies) on multi-node NUMA systems. |

RPC registration is process-wide, but each `Llama` instance passes its own
explicit device list. RPC model construction rejects row split mode and fails
if a configured server is unavailable; it does not fall back to local GPUs.
See [RPC model offloading](../features/rpc.md) for setup, lifecycle, and
multimodal device selection.

#### Loading additional GGUF shards

`model_shards` accepts additional local paths, including paths on other drives.
The loader uses `llama_model_load_from_splits()` when distinct extra files are
present. Pass a sequence, not a comma-separated string. Files must exist before
loading; native validation checks tensor and shard compatibility. Constructor
serialization preserves the extra paths.

For a model exported with the vendor converter's `--no-ple` and `--ple-only`
options from the same checkpoint:

```python
from contextlib import closing
from llama_cpp import Llama

with closing(Llama(model_path="./model-no-ple.gguf",
                   model_shards=["./model-ple.gguf"])) as llm:
    print(llm.create_completion("Hello", max_tokens=32)["choices"][0]["text"])
```

The native loader also permits an extra shard containing only
`per_layer_token_embd.weight` to replace an existing PLE table. The table must
match the model. For a separate speculative draft, use
[`SpecConfig.draft_model_shards`](../modules/LlamaSpeculative.md#specconfig).

#### Model Load Modes

`load_mode` replaces the legacy `use_mmap`, `use_direct_io`, and `use_mlock`
arguments. It accepts a member of `llama_cpp.llama_load_mode`:

| Value | Integer | Description |
| :--- | :---: | :--- |
| `LLAMA_LOAD_MODE_AUTO` | `-1` | Default. Auto-detect the loading behavior from device capabilities; currently resolves to mmap where supported and ordinary loading otherwise. |
| `LLAMA_LOAD_MODE_NONE` | `0` | Use no special model-loading mode. |
| `LLAMA_LOAD_MODE_MMAP` | `1` | Memory-map the model. |
| `LLAMA_LOAD_MODE_MLOCK` | `2` | Keep the loaded model in RAM rather than allowing it to be swapped or compressed. |
| `LLAMA_LOAD_MODE_MMAP_MLOCK` | `3` | Memory-map the model and keep its mapped pages in RAM. |
| `LLAMA_LOAD_MODE_DIRECT_IO` | `4` | Use direct I/O when it is available. |

With `no_alloc=True`, Python always uses `LLAMA_LOAD_MODE_NONE`, even if you
select a mode explicitly. This avoids a native assertion when `AUTO` or an
explicit mode selects memory mapping. Serialized settings retain the effective
mode. To run inference, load the model again with `no_alloc=False`.

`lazy_mode` accepts a member of `llama_cpp.llama_lazy_mode`:

| Value | Integer | Description |
| :--- | :---: | :--- |
| `LLAMA_LAZY_MODE_OFF` | `0` | Read complete tensors up front. |
| `LLAMA_LAZY_MODE_AUTO` | `1` | Default. Lazily read architecture-marked tensors only when they are larger than 4 GiB. Requires mmap. |
| `LLAMA_LAZY_MODE_ON` | `2` | Read rows of every architecture-marked tensor on demand. Requires mmap. |

```python
import llama_cpp

llm = llama_cpp.Llama(
    model_path="models/model.gguf",
    load_mode=llama_cpp.llama_load_mode.LLAMA_LOAD_MODE_MMAP_MLOCK,
    lazy_mode=llama_cpp.llama_lazy_mode.LLAMA_LAZY_MODE_AUTO,
)
```

As of **0.4.12**, passing any of the old loading flags to `Llama()` raises
`TypeError`, even when set to `False`. Omit them for automatic loading or
choose the mode below. Older pickles use this mapping on restore. An explicit
`load_mode` takes precedence over legacy flags.

| Legacy configuration | Replacement |
| :--- | :--- |
| `use_mmap=False, use_mlock=False` | `load_mode=LLAMA_LOAD_MODE_NONE` |
| `use_mmap=True, use_mlock=False` | `load_mode=LLAMA_LOAD_MODE_MMAP` |
| `use_mmap=False, use_mlock=True` | `load_mode=LLAMA_LOAD_MODE_MLOCK` |
| `use_mmap=True, use_mlock=True` | `load_mode=LLAMA_LOAD_MODE_MMAP_MLOCK` |
| `use_direct_io=True` | `load_mode=LLAMA_LOAD_MODE_DIRECT_IO` |

#### GPU Split Modes

Pass a member of `llama_cpp.llama_split_mode` as `split_mode`.
`n_gpu_layers` controls how much to offload. For multiple GPUs,
`tensor_split=[3, 1]` requests a 3:1 distribution in device order.

| Member | Value | Behavior |
| --- | ---: | --- |
| `LLAMA_SPLIT_MODE_NONE` | 0 | Use the GPU selected by `main_gpu`. |
| `LLAMA_SPLIT_MODE_LAYER` | 1 | Distribute layers and their KV cache across GPUs (default). |
| `LLAMA_SPLIT_MODE_ROW` | 2 | Split supported weight matrices by row. Unavailable with RPC. |
| `LLAMA_SPLIT_MODE_TENSOR` | 3 | Split weights and KV cache for tensor parallelism (experimental). |

`TENSOR` requires a supported architecture and [Flash Attention](#attention-and-flash-attention).
Leave both `moe_cache_size` and `moe_cache_host_size` at zero in this mode.

#### NUMA Strategies

On GNU/Linux hosts with multiple NUMA nodes, select a process-wide strategy
before loading the first model. Pass these constants directly from `llama_cpp`.

| Constant | Value | CPU thread placement |
| --- | ---: | --- |
| `GGML_NUMA_STRATEGY_DISABLED` | 0 | Skip NUMA initialization (`False`, default). |
| `GGML_NUMA_STRATEGY_DISTRIBUTE` | 1 | Spread threads across nodes (`True`). |
| `GGML_NUMA_STRATEGY_ISOLATE` | 2 | Keep threads on the node where initialization ran. |
| `GGML_NUMA_STRATEGY_NUMACTL` | 3 | Respect the CPU affinity set by `numactl`. |

### Context & Batch Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `seed` | `int` | `LLAMA_DEFAULT_SEED` | RNG seed used by the model. `LLAMA_DEFAULT_SEED` requests a random seed. |
| `n_ctx` | `int` | `512` | Requested total native context capacity. Set to `0` to load from model metadata. Use `n_ctx_seq()` for the resolved single-sequence window. |
| `n_keep` | `int` | `256` | Preferred number of leading tokens to preserve during automatic context shifting. |
| `n_batch` | `int` | `2048` | Maximum number of tokens in a logical prompt-processing batch. The effective value cannot exceed `n_ctx`. |
| `n_ubatch` | `int` | `512` | Maximum number of tokens in a physical micro-batch processed by llama.cpp. |
| `n_seq_max` | `int` | `1` | Capacity for independent sequence states. Non-unified KV partitions total context among these slots. Ordinary generation uses sequence 0; embedding calls split automatically at this limit. |
| `n_rs_seq` | `int` | `0` | Experimental recurrent-state snapshots retained per sequence for rollback. `0` disables rollback snapshots. |
| `n_outputs_max` | `int` | `0` | Maximum outputs in a physical batch. `0` uses the effective `n_batch`; encoder models also use `n_batch` regardless of this override. |
| `n_outputs_max_per_seq` | `int` | `1` | Maximum outputs per sequence with an attached backend sampler. `0` uses the effective `n_outputs_max`; larger values are capped at that limit. |
| `moe_cache_size` | `int` | `0` | Experimental device cache budget in bytes for MoE experts kept in host memory, distributed among devices like layers. `0` disables it. Requires a GPU and MoE model; tensor parallelism is unsupported. See [Qwen4 cache tuning](#qwen4-35b-a3b-moe-cache-tuning). |
| `moe_cache_cpu_share` | `float` | `0.0` | Experimental share of MoE cache misses computed on CPU instead of uploaded to GPU when caching is enabled. Must be finite and in `[0, 1]`; `0` uploads all misses. Preserved when serializing and restoring constructor settings. |
| `moe_cache_host_size` | `int` | `0` | Experimental host RAM budget in bytes for an LRU cache between the device cache and memory-mapped expert weights. Requires `moe_cache_size > 0` when enabled. Zero disables only the host tier. |
| `n_threads` | `Optional[int]` | `None` | CPU threads for single-token microbatches. Defaults to half the logical CPU count, rounded down, with a minimum of one. |
| `n_threads_batch` | `Optional[int]` | `None` | CPU threads for multi-token microbatches, including prompt processing and speculative verification. Defaults to the logical CPU count. |
| `ctx_type` | `int` | `LLAMA_CONTEXT_TYPE_DEFAULT` | [Context type](#context-types) for the main model or an MTP draft. |

**Caching file-backed MoE experts.** When expert weights exceed available RAM,
try `moe_cache_size=512 * 1024**2` and `moe_cache_host_size=2 * 1024**3`
for a 512 MiB device cache and a 2 GiB host cache. The host tier uses RAM
that would otherwise be available to the OS page cache. Layers skip this tier
if their experts are already pinned or all fit in the device cache. Check `n_slots` and `hits` with
[`llama_test_get_moe_cache_host_info(llm.ctx)`](../modules/LlamaCppBindings.md#quantization-and-memory-queries)
before increasing the budget.

#### Context Types

| `llama_cpp.llama_context_type` member | Value | Use |
| --- | ---: | --- |
| `LLAMA_CONTEXT_TYPE_DEFAULT` | 0 | Main inference context, including the target of speculative decoding. |
| `LLAMA_CONTEXT_TYPE_MTP` | 1 | Draft context for a model with MTP layers. |

For [MTP decoding](../modules/LlamaSpeculative.md#mtp-engine), configure
`speculative` with `SpecConfig`. Python sets the draft context type automatically.

### Embedding, Attention & KV Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `embeddings` | `bool` | `False` | Enable embedding extraction alongside logits. Must be `True` before calling `embed()` or `create_embedding()`. |
| `pooling_type` | `int` | `LLAMA_POOLING_TYPE_UNSPECIFIED` | Choose a [pooling mode](../features/embeddings-rerank.md#pooling-modes) such as `llama_cpp.LLAMA_POOLING_TYPE_MEAN`. The default follows model metadata. |
| `attention_type` | `Optional[int]` | `LLAMA_ATTENTION_TYPE_UNSPECIFIED` | [Attention mask](#attention-and-flash-attention). `None` follows model metadata. |
| `logits_all` | `bool` | `False` | Retain logits for every evaluated token instead of only requested outputs. Completion log probabilities require this mode. |
| `flash_attn_type` | `Optional[int]` | `LLAMA_FLASH_ATTN_TYPE_AUTO` | [Flash Attention](#attention-and-flash-attention) setting. `None` selects `AUTO`. |
| `rope_scaling_type` | `Optional[int]` | `LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED` | [RoPE scaling mode](#rope-scaling-modes). `None` follows model metadata. |
| `rope_freq_base` | `float` | `0.0` | RoPE base frequency override. `0.0` follows model metadata. |
| `rope_freq_scale` | `float` | `0.0` | RoPE frequency scaling override. `0.0` follows model metadata. |
| `yarn_ext_factor` | `float` | `-1.0` | YaRN extrapolation mix factor. A negative value follows model metadata. |
| `yarn_attn_factor` | `float` | `1.0` | YaRN attention magnitude scaling factor. |
| `yarn_beta_fast` | `float` | `32.0` | YaRN low-correction dimension. |
| `yarn_beta_slow` | `float` | `1.0` | YaRN high-correction dimension. |
| `yarn_orig_ctx` | `int` | `0` | Original YaRN context size. `0` follows model metadata. |
| `offload_kqv` | `bool` | `True` | Offload K, Q, and V tensor operations to the selected device when supported. |
| `no_perf` | `bool` | `False` | Set to `True` to disable [native performance timing](#native-performance-timing) for prefill, decode, and sampling. |
| `op_offload` | `Optional[bool]` | `None` | Whether supported host tensor operations may be offloaded to a device. `None` keeps llama.cpp's default. |
| `swa_full` | `Optional[bool]` | `None` | Use a full-size sliding-window-attention cache. `None` keeps llama.cpp's default. |
| `kv_unified` | `Optional[bool]` | `None` | Use a shared KV buffer for all sequences; otherwise total capacity is partitioned across `n_seq_max` slots. `None` preserves the native default. `LlamaEmbedding` forces `True`. |
| `kv_offload_dir` | `Optional[Union[str, os.PathLike[str]]]` | `None` | Added in 0.4.12. Directory for a temporary memory-mapped KV file on supported sparse attention models. Requires Linux or macOS. `None` or an empty string disables it. |
| `type_k` / `type_v` | `Optional[int]` | `None` | [KV cache data types](#kv-cache-data-types) for keys and values. `None` keeps the native default for each. |
| `type_act` | `Optional[int]` | `None` | [Activation precision](#activation-precision) for intermediate tensors. Defaults to F32. |

#### Native performance timing

`Llama` and the Python server default to `no_perf=False`, matching llama.cpp's
`common_params` and `common_params_sampling`. Both low-level C API factories,
`llama_context_default_params()` and `llama_sampler_chain_default_params()`,
return `no_perf=True`. If you build a context and sampler chain directly, set
`no_perf=False` on each to collect both sets of timings.

- Use `verbose=False` to suppress timing reports while keeping timing enabled.
- Use `no_perf=True` to stop accumulating native prefill (`t_p_eval_ms`),
  decode (`t_eval_ms`), and sampler (`t_sample_ms`) times. With timing disabled,
  these fields stay at zero on a fresh context and chain. Use elapsed wall
  time to measure end-to-end throughput.
- Token counts, sampler accept counts, model load time, response `usage`, and
  [Python speculative decoding statistics](../modules/LlamaSpeculative.md#runtime-statistics)
  remain available.

#### Attention and Flash Attention

`attention_type` controls which tokens can attend to each other.
`flash_attn_type` controls how the backend computes attention.

| `llama_cpp.llama_attention_type` member | Value | Behavior |
| --- | ---: | --- |
| `LLAMA_ATTENTION_TYPE_UNSPECIFIED` | -1 | Use the model's attention mask (default). |
| `LLAMA_ATTENTION_TYPE_CAUSAL` | 0 | Each token can attend to itself and earlier tokens. |
| `LLAMA_ATTENTION_TYPE_NON_CAUSAL` | 1 | Allow attention to later tokens as well. |

| `llama_cpp.llama_flash_attn_type` member | Value | Behavior |
| --- | ---: | --- |
| `LLAMA_FLASH_ATTN_TYPE_AUTO` | -1 | Let llama.cpp select the implementation (default). |
| `LLAMA_FLASH_ATTN_TYPE_DISABLED` | 0 | Disable Flash Attention. |
| `LLAMA_FLASH_ATTN_TYPE_ENABLED` | 1 | Request Flash Attention on a compatible backend. |

Tensor parallelism and a quantized **V** cache require Flash Attention.
For either setting, llama.cpp enables it under `AUTO` and rejects
`DISABLED` during context creation.

#### Activation precision

Pass `type_act=GGMLType.GGML_TYPE_BF16` to request BF16 activations or
`GGMLType.GGML_TYPE_F32` for F32. Import `GGMLType` from `llama_cpp._ggml`.
This experimental setting leaves weight quantization and KV cache types unchanged.

Draft contexts inherit the request. Each context checks its model and devices
independently and falls back to F32 if needed, for example with CPU layers,
LoRA adapters or the MoE expert cache. Check `resolve_act_type` in verbose
logs to see the result. `context_params.type_act` records the requested type.

#### KV Cache Data Types

Set `type_k` and `type_v` independently of the GGUF weight quantization.
Import `GGMLType` from `llama_cpp._ggml`. Common choices include the following.

| `GGMLType` member | Value | Storage |
| --- | ---: | --- |
| `GGML_TYPE_F16` | 1 | Half precision (native default for both K and V). |
| `GGML_TYPE_F32` | 0 | Single precision. |
| `GGML_TYPE_BF16` | 30 | BFloat16. |
| `GGML_TYPE_Q8_0` | 8 | 8-bit block quantization. |
| `GGML_TYPE_Q4_0` | 2 | 4-bit block quantization. |

Lower precision can save memory at the cost of accuracy. Some architectures
require matching K and V types. With Flash Attention, the quantization block
size must divide the corresponding attention head dimension.

This example uses a text-generation GGUF on one GPU with Flash Attention
and Q8_0 cache support. If the model or backend rejects Q8_0, omit both
cache overrides to use the defaults.

```python
import llama_cpp as lc
from llama_cpp._ggml import GGMLType

llm = lc.Llama(
    model_path="/path/to/model/model.gguf",
    n_gpu_layers="all",
    split_mode=lc.llama_split_mode.LLAMA_SPLIT_MODE_NONE,
    flash_attn_type=lc.llama_flash_attn_type.LLAMA_FLASH_ATTN_TYPE_AUTO,
    type_k=GGMLType.GGML_TYPE_Q8_0,
    type_v=GGMLType.GGML_TYPE_Q8_0,
    verbose=False,
)
try:
    result = llm.create_completion(prompt="The sky is", max_tokens=16)
    print(result["choices"][0]["text"])
finally:
    llm.close()
```

#### RoPE Scaling Modes

Use the model's trained settings unless its documentation specifies an
override. Set `n_ctx` separately to request the runtime context size.

| `llama_cpp.llama_rope_scaling_type` member | Value | Behavior |
| --- | ---: | --- |
| `LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED` | -1 | Follow the model's scaling configuration (default). |
| `LLAMA_ROPE_SCALING_TYPE_NONE` | 0 | Disable scaling and force the frequency scale to 1. |
| `LLAMA_ROPE_SCALING_TYPE_LINEAR` | 1 | Apply linear scaling using `rope_freq_scale`. |
| `LLAMA_ROPE_SCALING_TYPE_YARN` | 2 | Use YaRN with the `yarn_*` parameters above. |
| `LLAMA_ROPE_SCALING_TYPE_LONGROPE` | 3 | Use LongRoPE on a model with the required scaling factors. |

### Advanced, Chat & Sampling Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `chat_format` | `Optional[str]` | `None` | String specifying the chat template (e.g., `"llama-2"`, `"chatml"`). Guessed from GGUF if None. |
| `chat_handler` | `Optional[LlamaChatCompletionHandler]` | `None` | Optional custom handler. See [Qwen image chat](../examples/vision/vision-qwen.md) for a custom multimodal handler. |
| `chat_template_name` | `Optional[str]` | `None` | Named chat template passed to the generic MTMD handler created by `mmproj_path`. |
| `chat_handler_kwargs` | `Dict[str, Any]` | `{}` | Additional keyword arguments passed to the generic MTMD chat handler created by `mmproj_path`. |
| `tokenizer` | `Optional[BaseLlamaTokenizer]` | `None` | Override [`tokenize()` and `detokenize()`](#tokenization-and-special-tokens). The default uses the model's GGUF vocabulary. |
| `speculative` | `Optional[Union[SpecConfig, LlamaSpecEngine]]` | `None` | Pass a [configuration or engine](../modules/LlamaSpeculative.md#data-classes-and-interfaces). Omit it for ordinary generation. |
| `ctx_checkpoints` | `int` | `16` | Max hybrid/recurrent prompt checkpoints to keep. `0` disables these snapshots. Ordinary text requests can still extend the live prefix; branching or shorter prompts require a fresh prefill. See [zero-checkpoint limits](../features/caching.md#hybrid-checkpoints-and-cache-misses). |
| `checkpoint_interval` | `int` | `4096` | Token interval for saving periodic Hybrid/Recurrent checkpoints during long prompt evaluation. |
| `checkpoint_on_device` | `bool` | `False` | Store Hybrid/Recurrent checkpoint tensor payloads in `llama_context`-owned device buffers via `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`. Reduces device-to-host copy overhead, but only one active checkpoint per `seq_id` is safe. |
| `spm_infill` | `bool` | `False` | Use the Suffix/Prefix/Middle order for infill instead of Prefix/Suffix/Middle. |

> **0.4.12 constructor changes**
>
> - Remove `last_n_tokens_size`. Set `penalty_last_n` on `sample()`, `generate()`,
>   `create_completion()`, or `create_chat_completion()` to control repetition
>   history. Older pickles discard the unused constructor setting.
> - Omit `mul_mat_q`. The backend selects matrix multiplication kernels.
> - Remove `draft_model`, including `draft_model=None`. See the
>   [speculative decoding migration guide](../modules/LlamaSpeculative.md#migrating-to-0412).

### Runtime Logging Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `verbose` | `bool` | `True` | Backward-compatible boolean native logging switch. `False` keeps only error-level llama.cpp / ggml logs; `True` enables debug-level native logs. If `verbosity` is provided, `verbosity` takes precedence over `verbose`. |
| `verbosity` | `Optional[Union[int, str, bool]]` | `None` | Fine-grained llama.cpp-style native runtime log verbosity. Numeric levels: `0=output`, `1=error`, `2=warning`, `3=info`, `4=trace`, `5=debug`. Use `verbosity=3` for llama.cpp-style default info logs. String aliases such as `"silent"`, `"quiet"`, `"info"`, `"trace"`, and `"debug"` are also accepted. |
| `log_filters` | `Optional[Sequence[str]]` | `None` | Optional substring filters for native runtime logs. If any provided substring appears in a decoded backend log message, that message is suppressed. The default logger may include built-in filters for noisy low-level logs such as `CUDA Graph id %d reuse` messages. Pass an empty list `[]` to disable default substring filtering. |
| `log_filters_case_sensitive` | `bool` | `True` | Whether `log_filters` should match case-sensitively. Defaults to `True` for predictable low-level backend log filtering. |

Unknown extra constructor keywords are accepted through `**kwargs` for
compatibility but are not applied to model or context parameters. Use explicit
named parameters from the current signature.

---

## Core Methods

### Model inspection

Use these methods on an open `Llama` instance. All return integers. **Model**
values describe the loaded GGUF. **Context** values reflect the settings
resolved when this instance was created.

| Method | Source | Result |
| --- | --- | --- |
| `n_ctx()` | Context | Total context capacity in tokens across all sequences. |
| `n_ctx_seq()` | Context | Capacity in tokens for one sequence. Use this to budget a prompt and its reply. Added in 0.4.6. |
| `n_spans_max()` | Context | Maximum distinct [pooling or decision spans](../modules/LlamaBatch.md#submission-and-outputs) per physical microbatch. |
| `state_seq_compat_id()` | Context | 64-bit ID for the sequence state layout and RoPE settings, independent of token history. |
| `uses_kv_rows()` | Context | Whether the native context is using the fused KV rows path. |
| `n_ctx_train()` | Model | Training context length in tokens. It can differ from the runtime capacity. |
| `n_embd()` | Model | Hidden dimension of the model. |
| `n_embd_inp()` | Model | Input embedding width, including any extra input features. |
| `n_embd_out()` | Model | Output embedding width, which can differ from the hidden dimension. |
| `n_embd_nextn()` | Model | Width of one [NextN/MTP hidden state](../modules/LlamaSpeculative.md#lower-level-embedding-processing) in floats. |
| `n_layer()` | Model | Logical layer count excluding NextN prediction layers. |
| `n_layer_nextn()` | Model | Number of NextN prediction layers declared in the GGUF. |
| `n_layer_offload()` | Model | Weight layers counted for device placement, including NextN and excluding extra KV slots that reuse weights. |
| `n_layer_swa()` | Model | Number of layers using sliding-window attention (SWA). |
| `n_swa()` | Model | Sliding-window size in tokens reported by the native backend. |
| `n_head()` | Model | Attention head count in the first layer. |
| `n_head_kv()` | Model | Key/value head count in the first layer. |
| `n_params()` | Model | Total parameter count, independent of the storage size in bytes. |
| `n_vocab()` | Model | Number of tokens in the model vocabulary. |
| `pooling_type()` | Context | Active [pooling mode](../features/embeddings-rerank.md#pooling-modes), such as `LLAMA_POOLING_TYPE_MEAN`. |

Changing `n_gpu_layers` affects where weights are loaded. For the same
model, `n_layer_offload()` returns the same count even on a CPU-only run.

Before reusing a sequence across two loaded instances, compare
`source.state_seq_compat_id() == destination.state_seq_compat_id()`.
If the IDs differ, evaluate the prompt again. If they match, also verify
that the model weights and active adapters match.

To inspect a full GGUF without loading weights for inference, use
`no_alloc=True`. Keep `vocab_only=False` for architecture queries.
A vocabulary-only load skips layer metadata, so querying the first layer's
head counts can abort the process.

```python
from llama_cpp import Llama

llm = Llama(model_path="/path/to/model/model.gguf", no_alloc=True, verbose=False)
try:
    print(f"Runtime context: {llm.n_ctx()} total, {llm.n_ctx_seq()} per sequence")
    print(f"Training context: {llm.n_ctx_train()} tokens")
    print(f"Hidden size: {llm.n_embd()}")
    print(f"Embedding widths: {llm.n_embd_inp()} input, {llm.n_embd_out()} output")
    print(f"Layers: {llm.n_layer()}, NextN: {llm.n_layer_nextn()}")
    print(f"Weight layers for device placement: {llm.n_layer_offload()}")
    print(f"SWA: {llm.n_layer_swa()} layers, {llm.n_swa()} tokens per window")
    print(f"First layer: {llm.n_head()} attention heads, {llm.n_head_kv()} KV heads")
    print(f"Parameters: {llm.n_params():,}, vocabulary: {llm.n_vocab():,}")
    print(f"Pooling mode: {llm.pooling_type()}")
finally:
    llm.close()
```

For the capacity available to a running application, query its own instance.
See [context and sequence limits](#n_ctx-and-n_ctx_seq) for how `n_seq_max`
and `kv_unified` affect the result.

### Tokenization and special tokens

Use `llm.tokenize()` to count tokens or prepare input for `eval()` and
[`generate()`](#generate). Use `llm.detokenize()` to turn token IDs back
into bytes. For tokenization alone, load the GGUF with `vocab_only=True`.

| Method | Returns | Usage |
| --- | --- | --- |
| `tokenize(text, add_bos=True, special=False)` | `List[int]` | Pass UTF-8 bytes. Use `add_bos=False` to count just the supplied text. |
| `detokenize(tokens, prev_tokens=None, special=False)` | `bytes` | Pass a list of IDs. Set `special=True` to display special token spellings. |
| `tokenizer()` | `LlamaTokenizer` | Get a wrapper around the native vocabulary. Its `encode()` and `decode()` helpers work with Python strings. |

With the default tokenizer, two independent options control special tokens.

- **`add_bos`** enables the model's automatic boundary tokens, which can
  include BOS, EOS or a separator. A defined BOS ID does not guarantee
  automatic insertion. Disable insertion if the input already includes
  the required boundaries.
- **`special`** on input recognizes control markers written in the text.
  Keep it off for ordinary user text. Enable it for a formatted prompt
  whose markers should become token IDs. The native wrapper returned by
  `llm.tokenizer()` defaults to `special=True` in `tokenize()` and `encode()`.

Since **0.4.13** ([#201](https://github.com/JamePeng/llama-cpp-python/issues/201)),
streaming and non-streaming completions preserve configured reasoning tags
when each is a single control token that does not end generation. Other
control tokens stay hidden. Direct `llm.detokenize()` calls still default
to `special=False`. See [reasoning tags and token budgets](#reasoning-tags-and-token-budgets).

If you supplied `tokenizer=` to the constructor, `llm.tokenize()` and
`llm.detokenize()` delegate to it. A custom tokenizer may use `prev_tokens`
for incremental decoding. The default ignores it. `llm.tokenizer()` and
the ID queries below always use the loaded model's vocabulary.

#### Vocabulary IDs

| Method | Meaning |
| --- | --- |
| `token_bos()` | Beginning of sequence (BOS). |
| `token_eos()` | End of sequence (EOS). |
| `token_eot()` | End of turn (EOT). May share an ID with EOS. |
| `token_sep()` | Separator between segments. |
| `token_nl()` | Newline ID reported by the vocabulary. Some tokenizers fall back to the padding ID. |
| `token_pad()` | Padding for shorter inputs. |
| `token_mask()` | Placeholder for masked input. |

These methods return integers. Check for `LLAMA_TOKEN_NULL` (`-1`) before
using an ID. Zero is valid. Use IDs from the same vocabulary as the model.

#### Count tokens and decode English, Chinese, Japanese and Korean text

```python
from llama_cpp import LLAMA_TOKEN_NULL, Llama

samples = {
    "English": "The weather is nice today.",
    "Chinese": "今天天气很好。",
    "Japanese": "今日はいい天気です。",
    "Korean": "오늘은 날씨가 좋아요.",
}

llm = Llama(model_path="/path/to/model/model.gguf", vocab_only=True, verbose=False)
try:
    for language, text in samples.items():
        raw = text.encode("utf-8")
        ids = llm.tokenize(raw, add_bos=False)
        print(language, text)
        print("Text only:", len(ids), ids)
        print("With model defaults:", llm.tokenize(raw))
        print("Decoded:", llm.detokenize(ids).decode("utf-8"))

    pad = llm.token_pad()
    if pad != LLAMA_TOKEN_NULL:
        print("Padding ID and spelling:", pad, llm.detokenize([pad], special=True))
finally:
    llm.close()
```

The two token lists can be identical. For a chat request, the text-only
count excludes the template's role markers and other formatting.

Token counts vary by language and vocabulary. Some tokenizers normalize
case or spacing, or map unsupported text to an unknown token. A single token can
contain only part of a UTF-8 character. Decode a complete sequence or use
an incremental UTF-8 decoder when streaming.

### Static helpers

Call these methods directly on `Llama` without loading a model.

| Method | Returns | Usage |
| --- | --- | --- |
| `Llama.logits_to_logprobs(logits, axis=-1)` | `np.ndarray` | Convert logits to log probabilities along the specified axis (the last axis by default). |
| `Llama.longest_token_prefix(current_ids, new_tokens, verbose=False)` | `int` | Count consecutive matching token IDs from the start of both sequences. |

### `create_decision`

With a SystemOne decision GGUF loaded, pass the input as `state` and a
dictionary of named questions as `questions`. Each name identifies the
corresponding entry in `result["answers"]`.

```python
result = llm.create_decision(
    state="I was charged twice. Please refund the duplicate.",
    questions={
        "refund": {"type": "noul", "instructions": "Is the customer requesting a refund?"}
    },
)
print(result["answers"]["refund"]["noul"])
```

Use `noul` for the probability that a statement holds, `choice` to select
an option, or `score` to rate the input against ordered criteria.
`result["usage"]["input_tokens"]` counts tokens across all evaluated prompts.
The output token count is zero.

The GGUF metadata selects the scoring head. Missing decision metadata raises
`NotImplementedError`. The optional `model` keyword sets the response label.

- See [SystemOne decision examples](../../../examples/decision_examples/README.md)
  for supported models, question formats and batch limits.
- See [multimodal decisions](../modules/LlamaMultimodal.md#multimodal-decisions)
  for projector setup with `mmproj_path` and media inputs via `files`, `images` or `audio`.

### `create_chat_completion`

Generates a chat response using the configured `chat_format` or `chat_handler`.
It also accepts `presence_penalty` as a compatibility alias for the primary
`present_penalty` parameter; an explicitly non-default `present_penalty` takes
precedence.

```python
import llama_cpp

model = llama_cpp.Llama(model_path="models/qwen2.5-7b-instruct.gguf", n_gpu_layers=-1)

response = model.create_chat_completion(
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain KV caching."}
    ],
    temperature=0.7,
    max_tokens=2048
)
print(response["choices"][0]["message"]["content"])
```

#### Per-request template variables

Pass `chat_template_kwargs` to `create_chat_completion()` to set Jinja
variables for one request. Choose keys and values the template reads, such as
`{"enable_thinking": True}` or `{"reasoning_effort": "high"}`.
Keep `messages`, `tools` and `add_generation_prompt` outside this dictionary.
Template flags affect the prompt. Use `reasoning_budget` to limit generation
and `reasoning_format` to choose how the reply is returned.

#### Reasoning output

The standard text and [MTMD chat](../modules/LlamaMultimodal.md#template-selection-and-media-injection)
handlers and the [chat endpoint](../features/multi-model.md#request-options-and-upgrades)
accept these `reasoning_format` values.

| Value | Non-streaming `message` | Streaming `delta` |
| --- | --- | --- |
| `"auto"` (default) | Keep the existing template behavior | Same |
| `"none"` | Keep the generated text in `content` | Same |
| `"deepseek"` | Split the first tagged block into `reasoning_content` | Same |
| `"deepseek-legacy"` | Split the first tagged block | Keep the generated text in `content` |

The format names follow llama.cpp and work across model families.
For a template that ends the prompt with an open `<think>` block, use
the following settings.

```python
reply = model.create_chat_completion(
    messages=[{"role": "user", "content": "Why do leap years exist?"}],
    chat_template_kwargs={"enable_thinking": True},
    reasoning_format="deepseek",
    reasoning_start_in_prompt=True,
    max_tokens=1024,
)
message = reply["choices"][0]["message"]
print(message.get("reasoning_content", ""))
print(message["content"])
```

- If the model generates both markers, leave `reasoning_start_in_prompt=False`.
  Set `reasoning_start` and `reasoning_end` for other delimiters. Without an
  opener, the reply stays in `content`.
- If generation stops inside a block, partial reasoning stays in
  `reasoning_content`. For streaming, collect both fields independently.
  A marker can span chunks, and a single chunk can contain both fields.
- Forced tool calls, assistant prefill and the dedicated ASR handler keep
  their existing output formats. Raw `create_completion()` output is unchanged.

**Template example.** In `auto` mode, the text Jinja handler recognizes
[EXAONE 4.0](../../../vendor/llama.cpp/models/templates/LGAI-EXAONE-EXAONE-4.0-32B.jinja)
with thinking enabled and [EXAONE Deep](../../../vendor/llama.cpp/models/templates/LGAI-EXAONE-EXAONE-Deep-32B.jinja).
It splits only when the rendered prefix opens `<think>` or `<thought>`,
respectively. Other templates keep inline output by default. Use explicit
settings for custom templates.

#### Reasoning tags and token budgets

`max_tokens` covers the entire reply. `reasoning_budget` limits the first
reasoning block. Its default, `-1`, leaves that block unrestricted.

| Reasoning block at the end of the prompt | Python setting |
| --- | --- |
| Open block, e.g. `<think>\n` | `reasoning_start_in_prompt=True` |
| No block yet. The model generates the opener. | `reasoning_start_in_prompt=False` (default) |
| Closed block, e.g. `<think></think>` | Leave `reasoning_budget=-1` |

With `False`, Python looks for the opener in the first 32 generated tokens
by default (`reasoning_start_max_tokens`).

> [!NOTE]
> These examples use the listed GGUFs and [official llama.cpp templates](https://github.com/ggml-org/llama.cpp/tree/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/models/templates).
> If a custom template moves, splits or combines tags, [check the rendered prompt and token IDs](#checking-a-different-chat-template).

#### Qwen3.5 and Qwen4 reasoning tags

Both templates supply `<think>` when thinking is enabled, so the reply may
contain only `</think>`. Keep `reasoning_end="</think>"`. Using that tag as
a `stop` sequence cuts off the final answer.

| Setting or behavior | Qwen3.5-0.8B Q4_K_M | Qwen4-35B-A3B Q8_0 |
| --- | --- | --- |
| Prefix with `enable_thinking=True` | `<think>\n` | `<think>` |
| Prefix with `enable_thinking=False` | `<think>\n\n</think>\n\n` | `<think></think>` |
| Tag type and default `detokenize()` output | `USER_DEFINED` (visible) | `CONTROL` (hidden) |
| Forced close in llama.cpp | `\n</think>` | `</think>` |
| Python `reasoning_budget_message` to match that close | `"\n"` | Leave unset |

<details>
<summary>Why Qwen3.5 can generate two closing tags</summary>

With `reasoning_budget=64`, llama.cpp counts the prefilled newline, leaving
63 tokens. Python counts 64 generated tokens. Qwen4 has no trailing newline,
so both start with 64.

In one greedy Qwen3.5-0.8B run, Python forced `</think>` at token 65 and
the model generated it again at token 272. Adding `reasoning_budget_message="\n"`
reduced duplicate closings from 3 of 8 arithmetic prompts to 0 of 8.
A short budget can still lead to incorrect answers.

</details>

#### Reasoning settings for other models

For a new reply with thinking enabled, keep `reasoning_start="<think>"`
and `reasoning_end="</think>"` unless the table lists a different pair.
See also [llama.cpp's chat parsers](https://github.com/ggml-org/llama.cpp/tree/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/common/parsers).

| Model or template | `reasoning_start_in_prompt` | Tags or template behavior |
| --- | --- | --- |
| Qwen3.8-27B, Nanbeige4.3-3B | `True` | Same prompt suffixes as Qwen3.5 |
| Qwen3-4B-Thinking-2507 | `True` | Prefills `<think>\n` even with `enable_thinking=False` |
| DeepSeek-R1-Distill-Qwen-32B | `True` | Prefills `<think>\n` |
| GLM-4.7-Flash, DeepSeek-V3.2, DeepSeek-V4 | `True` | Prefills `<think>` |
| Qwen3-0.6B, GLM-4.6, Kimi-K2-Thinking | `False` | Model generates the opener |
| Gemma 4 E4B IT | `False` | `<\|channel>thought` / `<channel\|>` |
| Inkling 2 Mini | `False` | `<\|content_thinking\|>` / `<\|end_message\|>` |
| Ministral-3-14B-Reasoning-2512 | `False` | `[THINK]` / `[/THINK]` |
| MiniMax-M3 (enabled / adaptive) | `True` / `False` | `<mm:think>` / `</mm:think>` |
| GPT-OSS | `False` | `<\|channel\|>analysis<\|message\|>` / `<\|end\|>` |
| Kimi-K3 | `True` | `<\|open\|>think<\|sep\|>` / `<\|close\|>think<\|sep\|>` |

**Gemma 4 E4B** can skip the thought channel. The system token `<|think|>`
requests thinking but leaves the assistant block unopened.

<details>
<summary>Inkling 2 Mini example and shared closing tag</summary>

Inkling uses `<|end_message|>` for both reasoning and the answer. With
`reasoning_format="deepseek"`, the first closing tag ends the reasoning
block. A second closing tag can remain in `content`. Avoid using this marker
as a global `stop`, which would cut off the answer.

```python
response = llm.create_chat_completion(
    messages=messages,
    reasoning_format="deepseek",
    reasoning_start="<|content_thinking|>",
    reasoning_end="<|end_message|>",
    reasoning_start_in_prompt=False,
    reasoning_budget=64,
    max_tokens=256,
)
```

See also [Inkling 2 image chat](../examples/vision/vision-inkling2.md#generate-an-answer).

</details>

#### Checking a different chat template

1. Inspect the assistant prefix. If a tag spans the prompt and reply, set
   `reasoning_start` to the generated part, including any leading spaces.
2. Match `reasoning_end` to the closing sequence. The sampler can match
   multiple tokens, but the decoder only restores single control tokens.
3. Check the IDs with the target GGUF (`vocab_only=True` is sufficient).
   For example, `ggml-vocab-qwen35.gguf` splits each tag into three tokens.
   The tested Qwen3.5 and Qwen4 models use `248068` for `<think>` and
   `248069` for `</think>`.

```python
for tag in (b"<think>", b"</think>"):
    ids = llm.tokenize(tag, add_bos=False, special=True)
    print(ids, llm.detokenize(ids), llm.detokenize(ids, special=True))
```

### Structured JSON Output

Pass `response_format={"type": "json_object"}` to constrain the response to
valid JSON. Add a `schema` property when the output must follow a specific JSON
Schema:

```python
response = model.create_chat_completion(
    messages=[{"role": "user", "content": "Extract: Ada is 36 years old."}],
    response_format={
        "type": "json_object",
        "schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
            },
            "required": ["name", "age"],
        },
    },
    temperature=0.0,
)
```

The schema is converted to a llama.cpp grammar. Keep schemas small and explicit
for better reliability with compact models.

### Tool Calling

Chat handlers and model templates that support tool calling accept OpenAI-style
`tools` and `tool_choice` arguments:

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]

response = model.create_chat_completion(
    messages=[{"role": "user", "content": "What is the weather in Shanghai?"}],
    tools=tools,
    tool_choice="auto",
)

tool_calls = response["choices"][0]["message"].get("tool_calls")
```

Tool syntax and automatic selection depend on the model's chat template. Pass a
specific `tool_choice` object to force one named function when the active handler
supports it.

### `create_chat_completion_openai_v1`

This method accepts the same arguments as `create_chat_completion()` but returns
typed objects from the OpenAI Python package instead of dictionaries. Install
the optional dependency first with `pip install openai`.

```python
response = model.create_chat_completion_openai_v1(
    messages=[{"role": "user", "content": "Say hello in one sentence."}],
    max_tokens=64,
)

print(response.choices[0].message.content)
```

With `stream=True`, it returns an iterator of typed `ChatCompletionChunk`
objects.

The OpenAI SDK's typed `finish_reason` currently does not include the local
`"abort"` extension. If an interrupted response is converted through this
method, the SDK may raise a validation error. Use `create_chat_completion()`
directly when the caller needs to handle `finish_reason="abort"`.

### `create_completion` / `__call__`

Generates standard text completion from a raw string prompt.

For OpenAI naming compatibility, both methods accept `presence_penalty` as an
optional alias. Internally it is normalized to the primary `present_penalty`
parameter only when `present_penalty` remains at its default value.

```python
import llama_cpp

model = llama_cpp.Llama(model_path="models/llama-3-8b.gguf")
output = model("The capital of Japan is", max_tokens=10, stop=["\n"])
print(output["choices"][0]["text"])
```

### `generate`

This low-level generator takes prompt token IDs and yields one token ID at
a time. Use a text-generation model loaded as `llm` with `vocab_only=False`
and `no_alloc=False`. Pass `temp` for temperature. Since `generate()` has
no `max_tokens` argument, this example uses `islice` to cap the output at
64 tokens and stops early on any end-of-generation (EOG) token.

```python
from contextlib import closing
from itertools import islice
from llama_cpp import llama_model_get_vocab, llama_vocab_is_eog

vocab = llama_model_get_vocab(llm.model)
prompt = llm.tokenize(b"def fibonacci(n):")
stream = llm.generate(
    tokens=prompt,
    temp=0.2,
    top_k=40,
    top_p=0.95,
    min_p=0.05,
    repeat_penalty=1.05,
    penalty_last_n=64,
    seed=42,
    reset=True,
)

output = []
with closing(stream):
    for token in islice(stream, 64):
        if llama_vocab_is_eog(vocab, token):
            break
        output.append(token)
print(llm.detokenize(output).decode("utf-8", errors="replace"))
```

With `reset=True` (default), pass the full prompt so the model can reuse a
matching cached prefix when available. Use `reset=False` only to append new
tokens to the current context. For greedy decoding with the settings above,
set `temp=0.0`. See [sampling parameters](#sampling-parameters-and-precedence)
for the candidate filters and repetition penalties.

Decode the [collected IDs](#tokenization-and-special-tokens) together.
If the limit cuts through a UTF-8 character, `errors="replace"` displays
a replacement character at the end.

### Sampling parameters and precedence

Pass sampling options per request. `create_completion()`, `__call__()`, and
`create_chat_completion()` use `temperature`; `generate()` and `sample()` use
`temp`. Custom chat handlers decide which options to forward. Both HTTP
completion endpoints accept `penalty_last_n`. See [server request options](../features/multi-model.md#request-options-and-upgrades)
for token biases, penalty aliases and request limits.

In 0.4.12, the built-in text and MTMD chat handlers forward `penalty_last_n`,
`dynatemp_range`, `dynatemp_exponent`, `min_keep`, and `grammar_lazy` to the
sampler. For lazy grammar activation, supply a grammar with triggers.

Both handlers also apply `active_loras` and `control_vector` during prefill
and generation, including media evaluation. Requests with adapters rebuild
the prompt because a token-only cache key cannot identify the active weights.
Switching back to the base model also requires a fresh prefill.

| Request parameter | Default | Meaning |
|---|---|---|
| `temperature` / `temp` | `0.8`; chat `0.2` | Plain logit temperature; with ordinary sampling and dynamic temperature disabled, non-positive values keep only the maximum remaining logit. |
| `top_k`, `top_p`, `min_p`, `typical_p` | `40`, `0.95`, `0.05`, `1.0` | Candidate filters; disable with `<= 0`, `1.0`, `0.0`, and `1.0`, respectively. |
| `min_keep` | `0` | Minimum candidate count for top-p, min-p, typical-p, and XTC. Zero adds no minimum; it does not disable those filters. |
| `dynatemp_range`, `dynatemp_exponent` | `0.0`, `1.0` | A positive range enables entropy-based temperature between `max(0, temp - range)` and `temp + range`. |
| `top_n_sigma` | `-1.0` | Filter logits by their distance from the maximum in standard deviations; negative disables it. |
| `xtc_probability`, `xtc_threshold` | `0.0`, `0.1` | Probability and threshold for excluding high-probability choices; zero probability disables XTC. |
| `repeat_penalty`, `frequency_penalty`, `present_penalty` | `1.0`, `0.0`, `0.0` | Repetition multiplier, frequency-scaled subtraction, and presence subtraction. History includes prompt and accepted generated tokens. |
| `penalty_last_n`, `dry_penalty_last_n` | `64`, `64` | Separate history lengths. `0` disables the respective history; `-1` uses the initialized `n_ctx_seq()` capacity. |
| `dry_multiplier`, `dry_base`, `dry_allowed_length` | `0.0`, `1.75`, `2` | DRY repetition penalty; enabled only with nonzero multiplier, base at least `1.0`, and positive history. |
| `dry_seq_breakers` | `["\n", ":", "\"", "*"]` | Text sequences that interrupt DRY repetition matching; native limits are described below. |
| `adaptive_target`, `adaptive_decay` | `-1.0`, `0.9` | A target from `0.0` to `1.0` enables Adaptive-P as the final selector. Negative disables it; decay is in `0.0`–`0.99`. |
| `mirostat_mode`, `mirostat_tau`, `mirostat_eta` | `0`, `5.0`, `0.1` | Disabled, Mirostat 1, or Mirostat 2 (`0`, `1`, `2`); target surprisal and learning rate. Other mode values raise `ValueError` during sampler construction. |

Ordinary sampling applies user biases/model suppression, standard penalties,
DRY, optional reasoning-budget control and Python callbacks, then top-n-sigma,
top-k, typical-p, top-p, min-p, XTC, and temperature. Adaptive-P replaces the
final greedy/distribution selector when enabled; mild filtering such as min-p
alone is recommended before it. For that setup, disable top-k/top-p with
`top_k=0, top_p=1.0` and use `temperature=1.0`.

Mirostat follows the native common sampler's separate path: plain temperature
followed by Mirostat. It bypasses standard/DRY penalties and all the ordinary
filters, dynamic temperature, and Adaptive-P. User logit biases, model
suppression, Python logits processors, grammar, and reasoning-budget constraints
remain active. Sampling controls alter selection after model evaluation; they
do not themselves reduce prefill computation.

Native DRY ignores empty breakers, truncates each to 40 UTF-8 bytes, deduplicates
the resulting strings, and processes at most 64 distinct breakers. Initialization
scans the vocabulary for each distinct breaker, so avoid unnecessarily large
lists. Direct C constructors take non-negative history counts; their negative
values disable history instead of selecting context size.

The internal `LlamaSamplingParams` uses different names for several fields:
`temp`, `mirostat`, `penalty_repeat`, `penalty_freq`, `penalty_present`, and
`dry_sequence_breakers`. Applications normally use the request parameters above.
`sample()` reuses an active generation sampler when one exists; its arguments
only construct a temporary sampler when none is active. A standalone `sample()`
call does not populate prompt history automatically.

In the current source, `generate()` uses `llama_sampler_sample()` for live
target outputs during ordinary generation and speculative verification.
The native chain reuses its candidate buffer and accepts each token once.
Python records the token in its history. Grammar constraints, custom samplers
(including Python logits processors), reasoning budgets, restored logits
and contexts with backend samplers use separate sampling and acceptance
steps. Calling `Llama.sample()` alone still selects a token without accepting it.

XTC can skip leading candidates by moving the start of the array. The
selected index refers to the remaining candidates. When Python manages
the buffer, it restores the full vocabulary before the next draw or grammar
retry. Applications using `generate()` need no extra reset.

For text completions, `ignore_eos=True` skips the EOG stop check and leaves
EOG logits unchanged. Use `logit_bias` to suppress specific token IDs when
needed. With [`generate()`](#generate), check `llama_vocab_is_eog()` in the
loop. Continuing past EOG can [change draft acceptance and measured throughput](../modules/LlamaSpeculative.md#stopping-at-eog).

### `n_ctx()` and `n_ctx_seq()`

`n_ctx()` returns the resolved total capacity, matching native `llama_n_ctx()`.
`n_ctx_seq()` returns the single-sequence limit, matching `llama_n_ctx_seq()`.
Generation budgets, context shifting, and multimodal capacity checks use
`n_ctx_seq()`.

With `kv_unified=False`, capacity is partitioned among `n_seq_max` slots. For
example, `n_ctx=512, n_seq_max=2` resolves to 512 total and 256 per sequence;
a 300-token completion prompt is rejected before decoding. With
`kv_unified=True`, each sequence can use the total window, shared with other
active sequences. Native padding can adjust both sizes, so query the initialized
instance rather than assuming `n_ctx / n_seq_max` is the final limit.

`n_seq_max` reserves sequence-state capacity, including distinct states for
recurrent models. Ordinary `create_completion()` and `create_chat_completion()`
use sequence 0: user/assistant turns in one conversation do not each require
another sequence slot. Increasing this setting does not enable concurrent
requests on the same instance. Keep `n_seq_max=1` for ordinary single-conversation
generation unless another feature needs additional sequences.

For an aligned `n_ctx=4096`, the KV modes resolve as follows:

| `n_seq_max` | `kv_unified` | `n_ctx()` total | `n_ctx_seq()` per sequence |
|---|---|---|---|
| 1 | `False` | 4096 | 4096 |
| 2 | `False` | 4096 | 2048 |
| 4 | `False` | 4096 | 1024 |
| 4 | `True` | 4096 | 4096, shared among active sequences |

Unused slots do not enlarge sequence 0's window with non-unified KV. With unified
KV, four sequences share 4096 token slots; they do not receive 4096 exclusive
slots each. In this checkout, `kv_unified=None` keeps the native default of
`False`; `LlamaEmbedding` forces `True`. Raising `n_seq_max` can increase sequence
state and output-buffer costs, and does not by itself guarantee faster inference.

### `eval`

Low-level method to ingest and evaluate a sequence of tokens. Used internally
to update context memory and logits. When the token count exceeds `n_ctx_seq()`, it
attempts **Context Shifting** by discarding older tokens while preserving up to
`n_keep` leading tokens. It raises `RuntimeError` if the backend memory cannot
be shifted or the incoming chunk cannot fit.

```python
# Evaluates a chunk of tokens and updates internal state
model.eval(tokens=[1, 453, 234, 987], active_loras=[{"name": "coding_adapter", "scale": 1.0}])
```

If the native abort callback interrupts an in-flight `llama_decode()` call,
`eval()` fully resets the context and raises the internal
`LlamaDecodeAbort` exception. Direct low-level callers should treat that
exception as the end of the current request. The full reset is necessary
because llama.cpp may already have committed an unknown number of physical
micro-batches while the Python token ledger still represents the pre-call
state.

Fatal decode exceptions also reset the high-level model before propagating.
The reported error position refers to the cursor before cleanup.

### `reset`

Clears the evaluated sequence state owned by the active context. This includes
native KV/recurrent memory, the Python token cursor, cached output boundaries,
hybrid checkpoints, and speculative-engine state. It does not unload model
weights, reset sampling configuration, or clear a separately configured
prompt-cache object.

Reset synchronizes target work, clears the speculative engine (which waits for
draft work before clearing its memory and resetting its sampler), then clears
target memory. This prevents clearing shared KV while a draft still reads it.

### `save_state()` and `load_state(state)`

`save_state()` returns a `LlamaState` containing owned native state bytes, the
committed token prefix, copied score arrays, seed, optional last valid logits,
and model/context compatibility metadata. `LlamaState.nbytes` counts its owned
payload, excluding Python object and allocator overhead. The snapshot remains
usable after the source context changes or closes, subject to compatibility at
restore time; it can be pickled and holds no live native handle.

The snapshot does not contain sampler history, sampler RNG progression, or the
draft engine's context and hidden/features state. Restoring the seed does not
make this an exact stochastic continuation. With `logits_all=False`, the score
payload normally contains only the last valid output row. A snapshot without
valid last logits cannot be sampled immediately; evaluate new tokens first.

`load_state()` validates token counts, buffer sizes, array shapes, and any stored
compatibility metadata before native mutation. Metadata includes the model path,
file size and modification time, context capacity, vocabulary size, and selected
context parameters; it is not a portable model fingerprint. Do not rely on
snapshots as an interchange format across model files or native library builds.
Legacy snapshots without compatibility metadata still receive structural checks.

Restoration clears draft state and the previous sampler, invalidates registered
hybrid checkpoints, and restores the token cursor and owned output. Validation
errors leave the live state untouched; ordinary exceptions during restoration reset
the context because the native read may already have changed it. Both save and
load reject calls during speculative verification.
The direct `load_state()` cleanup catches `Exception`, not `KeyboardInterrupt`.

After loading into a model with a speculative engine, start a new request with
`reset=True` and the full text prompt. `generate(reset=False)` is rejected because
target-only snapshots cannot restore the matching draft state. For ordinary text
models, see the [snapshot example](../features/caching.md#saving-a-text-prefix).

### `abort`

Requests cancellation of active generation. `abort()` sets both the Python
generation event and the native callback flag:

- The Python event is checked at generation boundaries on every backend.
- The native callback can interrupt an in-flight `llama_decode()` graph, but
  llama.cpp currently documents this path as CPU-only.
- A new high-level completion clears the previous abort flags before starting.

For `create_completion()` and chat handlers that delegate to the standard text
completion path, both streaming and non-streaming responses finish with
`"finish_reason": "abort"`. A native mid-decode abort also performs a full
context reset, because completed micro-batches cannot be inferred reliably.
After a native mid-decode abort, the interrupted request loses its reusable
KV/checkpoint state. Aborted requests are not written to the configured prompt
cache. Text already emitted by a stream remains valid output; after a full
reset, a later request must evaluate its prompt again.

For a native mid-decode abort, `generate()` ends iteration normally after the
reset. If cancellation is observed only at a Python generation boundary, it can
stop without forcing that full reset. Direct `eval()` and
`LlamaContext.decode()` callers instead receive `LlamaDecodeAbort`; the latter
is an advanced internal API and does not perform the high-level reset itself.

A `KeyboardInterrupt` raised inside the `generate()` loop also clears partial
state and ends generation normally. Completion responses report `"abort"`;
`verbose=True` prints a cancellation diagnostic to stderr. This catch does not
cover arbitrary caller code, model construction, or direct `eval()` calls.
After a reset leaves no evaluated tokens, generation cleanup does not allocate
an empty hybrid checkpoint.

Call `abort()` from another thread, such as a timeout timer or UI cancellation
handler. Do not use one `Llama` instance for concurrent generation requests;
the abort flags and context state belong to the instance.

### CPU MoE on hybrid processors

`n_threads=8` requests eight threads. The OS can schedule them on performance
cores (P-cores) or efficiency cores (E-cores) unless you set CPU affinity.

**Tune `n_cpu_moe` for your model and hardware.** It places expert weights
in the first N model layers on the CPU. Other tensors can stay on the GPU.
The best split depends on the model architecture, quantization, available
VRAM, CPU speed and memory bandwidth.

1. Leave `cpu_moe=False` so the layer count takes effect. Try the default
   `n_cpu_moe=0` if the target, draft and KV cache fit at your intended context size.
2. Increase N in steps to free VRAM, then test nearby values. Reload the
   model each time and keep the prompt, GPU offload and draft settings fixed.
3. Compare time to first token and sustained tokens/s after warm-up. Choose
   the fastest split for your workload that leaves enough VRAM headroom.

**Native sampling latency.** On an i7-12700KF, each measurement averages
2,048 draws from the same logits row per model. Only the calling thread
was pinned. These timings exclude expert computation and draft generation.

| Model | P-core (µs/draw) | E-core (µs/draw) | E-core / P-core |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | 194.58 | 423.32 | 2.18× |
| Gemma 4 E4B | 240.16 | 459.41 | 1.91× |

**Qwen4 MTP example.** We held `n_cpu_moe=16` fixed to compare samplers
on an RTX 5090 and i7-12700KF. This test did not determine the optimal
layer count. Across six pairs of 2,048-token runs, native sampling cut
sampling time from 0.786 to 0.598 s. Total time barely changed
(23.59 → 23.57 s). Target decode alone took about 18 s.

Compare default scheduling with a P-core set at the same thread count
and expert placement. Then test adding E-cores and vary `n_threads_batch`
for prefill and multi-token verification. Memory bandwidth and waits for
slower workers can limit gains. [Benchmark details](../modules/LlamaSpeculative.md#hybrid-cpus-and-speculative-decoding)

### Qwen4-35B-A3B MoE cache tuning

For a **10,240-token prompt**, the 3 GiB cache gave the fastest first
response. The 24 GiB cache was fastest on follow-ups that reused the prompt.
The 4.5 GiB setting is a starting point for mixed workloads.

The results below are for CUDA. With pinned host experts, Vulkan can also
look up cached experts on the GPU for batches of up to eight tokens.
Setting `moe_cache_cpu_share` above zero keeps Vulkan lookups on the host.
See the [native MoE cache guide](../../../vendor/llama.cpp/docs/moe-cache.md)
for backend requirements.

| Workload | `n_cpu_moe` | `moe_cache_size` | `moe_cache_cpu_share` | First turn | Follow-up |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 11 | 0 | 0.0 | 45.50 s | 2.36 s |
| Long prompts | 14 | 3 GiB | 0.5 | **38.35 s** | 1.86 s |
| Mixed use | 16 | 4.5 GiB | 0.8 | 41.62 s | 1.63 s |
| Multi-turn chat | 40 | 24 GiB | 0.0 | 42.42 s | **1.50 s** |

Set `cpu_moe=False` so `n_cpu_moe` takes effect. Pass `moe_cache_size` in
bytes, e.g. `4608 * 1024**2` for 4.5 GiB. The CPU share applies to cache misses.

**Retune for your model, quantization, hardware and context length.** Reserve
VRAM for the KV cache, draft model and any media inputs first. The 24 GiB
configuration left as little as 636 MiB free on this RTX 5090. Compare a
fresh prompt and a follow-up at the lengths you actually use.

<details>
<summary>Qwen4 timings and throughput at 512, 2,048 and 10,240 input tokens</summary>

Qwen4-35B-A3B Q8_0 with external PLE Q8_0, RTX 5090 (32 GiB) and i7-12700KF.
We used `n_ctx=20480`, `n_batch=n_ubatch=128`, `n_threads=10`,
`n_threads_batch=20`, `n_gpu_layers=-1`, MMAP and `moe_cache_host_size=0`.
Speculative decoding was off.

Each turn generated 128 tokens with greedy sampling. The follow-up reused
the live context and added 128 new tokens. Times exclude loading and warm-up.
Prefill and decode rates below are for the first turn.

| Input tokens | GPU cache | Prefill (tok/s) | Decode (tok/s) | First turn (s) | Follow-up (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | Off | 189.67 | 84.89 | 4.26 | 2.07 |
| 512 | 3 GiB | 202.98 | 88.26 | 4.04 | 1.86 |
| 512 | 4.5 GiB | 196.40 | 93.78 | 4.04 | 1.55 |
| 512 | 24 GiB | 189.90 | 91.55 | 4.15 | 1.44 |
| 2,048 | Off | 219.47 | 77.80 | 11.04 | 2.33 |
| 2,048 | 3 GiB | 244.17 | 82.68 | 10.00 | 1.78 |
| 2,048 | 4.5 GiB | 228.78 | 85.04 | 10.53 | 1.74 |
| 2,048 | 24 GiB | 239.61 | 89.38 | 10.04 | 1.41 |
| 10,240 | Off | 234.56 | 73.57 | 45.50 | 2.36 |
| 10,240 | 3 GiB | 278.52 | 84.10 | 38.35 | 1.86 |
| 10,240 | 4.5 GiB | 255.33 | 88.85 | 41.62 | 1.63 |
| 10,240 | 24 GiB | 250.79 | 83.99 | 42.42 | 1.50 |

Each row uses the matching layer count and CPU share above. At 10,240
tokens, the baseline, 3 GiB and 24 GiB rows show medians of two runs.
Other rows are single runs. Background CPU load and generated text varied,
so treat small differences as inconclusive.

</details>

### External Threadpool Management

`attach_threadpool(threadpool, threadpool_batch=None)` attaches externally
created `ggml_threadpool` handles to the native context. The first pool is used
for single-token generation. When `threadpool_batch` is omitted, llama.cpp uses
the first pool for batch/prompt processing too.

`detach_threadpool()` waits for pending context work and removes both handles.
Attaching also synchronizes first, so a pool cannot be replaced while work is
still pending. The Python wrapper keeps strong references to the supplied
objects while attached, but ownership stays with the caller: it neither creates
nor frees the native pools.

The package currently exposes the opaque `ggml_threadpool_p` handle and the
attach/detach calls, but not `ggml_threadpool_new()` or
`ggml_threadpool_free()`. Obtain and release pools through the native extension
or integration that created them. Detach before freeing an external pool, and
keep the `Llama` context alive while the pool is attached. Applications that do
not need shared or specially configured pools should rely on llama.cpp's
automatic threadpool creation and the `n_threads` / `n_threads_batch`
constructor parameters.

### Runtime Logging Control

The `Llama` class exposes lightweight runtime helpers for adjusting native llama.cpp / ggml logging after initialization.

> **Note:** Native backend logging is process-global because llama.cpp / ggml use a global log callback. Changing verbosity or log filters affects all `Llama` instances in the current Python process.

* `set_verbosity(verbosity: Union[int, str, bool, None])`: Set native runtime log verbosity.
* `get_verbosity() -> int`: Return the current native runtime log verbosity.
* `set_log_filters(filters: Sequence[str], case_sensitive: bool = True)`: Replace substring filters for native runtime logs.
* `add_log_filters(filters: Sequence[str])`: Append substring filters.
* `get_log_filters() -> List[str]`: Return the current substring filters.
* `clear_log_filters()`: Clear all substring filters, including default filters.
* `reset_log_filters()`: Restore default substring filters.

```python
from llama_cpp import Llama

llm = Llama(
    model_path="models/qwen3.gguf",
    verbosity=3,  # llama.cpp-style info logs
)

# Temporarily enable debug-level native logs.
llm.set_verbosity(5)

# Suppress noisy backend messages by substring.
llm.add_log_filters([
    "CUDA Graph",
    "CUDA graph",
    "clip_model_loader: tensor",
])

# Return to quiet error-only logging.
llm.set_verbosity(1)
```

### Dynamic LoRA Management

The `Llama` class allows you to load multiple LoRAs into VRAM and apply them dynamically per-generation or per-eval.

* `load_lora(name: str, path: str)`: Loads an adapter into VRAM (does not apply it yet).
* `unload_lora(name: str)`: Releases the specific LoRA from VRAM.
* `list_loras() -> List[str]`: Returns names of all registered LoRAs.
* `unload_all_loras()`: Forces VRAM release for all loaded adapters.

---

## Best Practices & Common Patterns

1. **Context Shifting & Prompt Caching**:

   By default, `generate(reset=True)` and `create_completion()` check for the
   longest matching prefix in existing context memory when speculation is disabled.
   If the live context ends exactly at the matching prefix, only the new suffix
   is evaluated. If old context extends beyond the match, generation first
   truncates or restores the appropriate prefix. Fresh speculative requests
   reset target and engine together instead. To maximize reuse, keep
   system prompts static and only append new dialogue to avoid re-evaluating the
   entire history. If the context limit is reached during `eval`, the model
   attempts a Context Shift, discarding older tokens while preserving up to
   `n_keep` leading tokens. Backends whose memory cannot shift raise an error
   instead.

2. **Structured Output**:
   Use `response_format` for JSON or JSON Schema constrained output. See
   [Structured JSON Output](#structured-json-output) for the current API.

3. **Speculative Decoding**:

    Pass a `SpecConfig` or a custom [`LlamaSpecEngine`](../modules/LlamaSpeculative.md#llamaspecengine)
    through `speculative`. With a configuration, `Llama` creates the engine
    and sizes the target output buffers automatically.

    Current engines use sequence ID `0`. Qwen3.5 image chat supports MTP with
    compatible MTP heads and a matching vision projector. `NGRAM_MAP_K` and
    `NGRAM_MAP_K4V` can consume a completed MTMD prompt handoff; negative media
    IDs remain in history, but proposals stop before the first negative ID.
    DFlash-family engines use target-layer captures and skip multi-row media
    batches pinned to one position.
    Inkling 2 Mini image chat supports both DFlash2 and DSpark with the matching
    projector. See the [configuration and benchmarks](../examples/vision/vision-inkling2.md)
    and [media support boundaries](../modules/LlamaSpeculative.md#native-draft-positions-and-image-batches).

    **Built-in MTP heads**

    ```python
    from llama_cpp import Llama
    from llama_cpp.llama_speculative import SpecConfig, SpeculativeType

    llm = Llama(
        model_path="path/to/model-with-mtp.gguf",
        n_ctx=4096,
        n_batch=512,
        n_gpu_layers=-1,
        speculative=SpecConfig(
            spec_type=SpeculativeType.DRAFT_MTP,
            draft_n_max=2,
            draft_p_min=0.0,
        ),
    )
    ```

    Omitting `draft_model_path` makes `Llama` enable target MTP tensor loading automatically. MTP has been tested with built-in and external MTP models from the Qwen3.5, Qwen3.6, and Qwen3.8 families. See [Qwen3.5 MTP image chat](../examples/vision/vision-qwen.md#mtp-image-chat) for the supported multimodal workflow. A `gemma4` target paired with a compatible external `gemma4-assistant` GGUF uses shared target KV memory; matching MTMD projectors also permit media prefill. The engine handles its target-context and shared-KV workflow automatically.

    For Qwen3.8 27B, `draft_n_max=2` is a starting point. Tune it with `examples.benchmark.benchmark_speculative` for your backend, GPU, quantization, prompt, and sampling settings.

    **External MTP model**

    ```python
    llm = Llama(
        model_path="path/to/target.gguf",
        n_batch=512,
        n_gpu_layers=-1,
        speculative=SpecConfig(
            spec_type=SpeculativeType.DRAFT_MTP,
            draft_model_path="path/to/mtp.gguf",
            draft_n_max=2,
            draft_n_gpu_layers="all",
        ),
    )
    ```

    **External DFlash, DFlash2, or DSpark model**

    ```python
    llm = Llama(
        model_path="path/to/target.gguf",
        n_ctx=8192,
        n_batch=512,
        n_gpu_layers="all",
        speculative=SpecConfig(
            # Generic mode selects the head reported by the native model loader.
            spec_type=SpeculativeType.DRAFT_DFLASH,  # or DRAFT_DFLASH2 / DRAFT_DSPARK
            draft_model_path="path/to/dflash-dflash2-or-dspark.gguf",
            draft_n_max=7,
            draft_p_min=0.0,
            draft_n_gpu_layers="all",
            # Used by DFlash v1/DSpark; remains inactive for DFlash2.
            draft_backend_sampling=True,
        ),
    )
    ```

    Generic `DRAFT_DFLASH` detects the variant from the draft GGUF. Explicit
    types reject mismatched drafts. Most variants reserve one block position
    for the anchor. DSpark can use the full block when sampling from the anchor.
    See [variant limits and thresholds](../modules/LlamaSpeculative.md#variant-detection-and-execution)
    for DFlash, DFlash2, DSpark and LiliCorr.

    **N-gram lookup**

    ```python
    llm = Llama(
        model_path="path/to/model.gguf",
        n_batch=512,
        speculative=SpecConfig(
            spec_type=SpeculativeType.NGRAM_MAP_K,
            ngram_size_n=8,
            ngram_size_m=16,
        ),
    )
    ```

    Model-backed engines use `draft_n_max`. K and K4V use `ngram_size_m`.
    Both limits are capped at `n_batch - 1` to fit the anchor and proposal
    in one verification batch. On hybrid or recurrent targets, K and K4V
    require `ctx_checkpoints > 0`. Model-backed engines can use zero checkpoints
    when the target has native rollback slots and the draft can follow rollback.

    After generation, inspect `llm.last_speculative_stats`. See [engine configuration](../modules/LlamaSpeculative.md) and [runtime statistics](../modules/LlamaSpeculative.md#runtime-statistics).

4. **Dynamic LoRA Routing**:

   You can load multiple LoRAs using `load_lora()` at startup. Then, pass the `active_loras` parameter to `.generate()`, `.create_completion()`, or `.create_chat_completion()` to dynamically apply them to specific queries without reloading the base model.

   Multi-LoRA Dynamic Switching Example:<br>

    Load multiple adapters and apply them selectively without reloading the base model.
    ```python
    llm = Llama(model_path="base_model.gguf")
    llm.load_lora("coding", "codellama_adapter.gguf")
    llm.load_lora("story", "storywriter_adapter.gguf")
    llm.load_lora("sql_expert", "adapters/sql_lora.gguf")

    # Use coding adapter
    llm.create_completion("def sort:", active_loras=[{"name": "coding", "scale": 1.0}])

    # Use story adapter
    llm.create_completion("Once upon a time", active_loras=[{"name": "story", "scale": 0.9}])

    # Use sql adapter
    llm.create_completion("SELECT *", active_loras=[{"name": "sql_expert", "scale": 0.8}])
    ```

5. **Hybrid & Recurrent Architectures**:

   The class natively detects Hybrid/Recurrent models (for example LFM2VL/LFM2.5VL, Qwen3.5/3.6, Mamba, RWKV, or specialized SWA models such as Gemma3/4) and automatically enables the `HybridCheckpointCache`.

   Unlike regular Transformer KV caches, Hybrid/Recurrent model memory cannot always be safely truncated token-by-token. The wrapper therefore saves periodic sequence-state checkpoints during long context prefill, allowing rollback to a verified prefix without corrupting recurrent state.

   `HybridCheckpointCache` supports two checkpoint storage modes:

   - **Host checkpoint mode** (`checkpoint_on_device=False`, default): checkpoint payloads are serialized into Python-owned bytes. Multiple historical checkpoints per `seq_id` may coexist, but their attention prefixes must remain valid in the live context; these are partial snapshots, not independent full-context copies.
   - **Device checkpoint mode** (`checkpoint_on_device=True`): checkpoint tensor payloads are stored in `llama_context`-owned device buffers via `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`. Python only keeps the host-visible serialized portion. This reduces device-to-host tensor copy overhead, but only one active checkpoint per `seq_id` is safe because device payloads are keyed by `seq_id`.

   These prompt-cache checkpoints are distinct from the native recurrent snapshots used by MTP speculative decoding. MTP reserves recurrent snapshot slots from `draft_n_max`. N-gram engines do not own a native draft context, so rejection on a Hybrid/Recurrent target depends on `HybridCheckpointCache`; keep `ctx_checkpoints` greater than zero for that combination, preferably with on-device storage.

   Set `ctx_checkpoints=0` to avoid Python prompt checkpoint exports. Ordinary text requests can still reuse an exact prompt with valid final output or append to the live prefix; branching and shorter prompts require a full prefill. MTP can use this setting when the target has native recurrent rollback slots and the engine can follow target rollback; draft-side fallback may still capture device checkpoints. See [caching and state reuse](../features/caching.md#hybrid-checkpoints-and-cache-misses).

   This text example requires a compatible Qwen3.5 GGUF:

   ```python
   from contextlib import closing

   from llama_cpp import Llama

   with closing(Llama(
       model_path="./Qwen3.5-9B.gguf",
       n_ctx=4096,
       ctx_checkpoints=0,
   )) as llm:
       response = llm("The capital of France is", max_tokens=16, temperature=0)
       print(response["choices"][0]["text"])
   ```

    For long prompts on GPU-backed Hybrid/Recurrent models, you can enable device-backed checkpoints to reduce device-to-host copy overhead:

    ```python
    llm = Llama(
        model_path="./Qwen3.6-27B.gguf",
        n_ctx=32768,
        n_gpu_layers=-1,
        ctx_checkpoints=16,
        checkpoint_interval=4096,
        checkpoint_on_device=True
    )
    ```

    Use `checkpoint_on_device=False` if you need multiple historical checkpoints for the same `seq_id`. Use `checkpoint_on_device=True` when fast rollback/checkpointing is more important than keeping many historical checkpoint payloads. Do not disable checkpoints when combining n-gram speculation with a Hybrid/Recurrent target.

6.  **Assistant Prefill**:

    Set `assistant_prefill=True` in `create_chat_completion()` to continue
    the final assistant message. The default text and MTMD handlers render
    the preceding history, append the unfinished assistant text, then tokenize
    the prompt. The original message list stays unchanged. The final message
    must contain text. If the final role is not `assistant`, the handlers
    ignore the flag.

    Leave `add_generation_prompt=True` to let the template insert the assistant
    header. Set it to `False` if your template supports omitting the header
    and your prompt already includes it.

    ```python
    from llama_cpp import Llama

    llm = Llama(model_path="path/to/model.gguf")

    # An interrupted/partial conversation
    messages = [
        {"role": "user", "content": "What are the first 5 planets in the solar system?"},
        {"role": "assistant", "content": "The first 5 planets in our solar system are:\n1. Mercury\n2."}
    ]

    # Seamlessly continue the generation
    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=50,
        assistant_prefill=True # <--- Enables seamless continuation
    )

    prefilled_text = messages[-1]["content"]
    # The generated text continues after the supplied "2." prefix.
    generated_text = response["choices"][0]["message"]["content"]

    print(prefilled_text + generated_text)
    ```

7. **Interrupting Reasoning & Assistant Prefill (Time-boxing)**:

    Use `abort()` alongside `assistant_prefill=True` to request cancellation
    when a reasoning model (such as Qwen or DeepSeek) exceeds a time limit, then
    inject bridge text and request continuation as a final answer.

    A native mid-decode abort resets the context, so the continuation request
    below re-evaluates the reconstructed message history rather than reusing the
    interrupted request's KV state. The partial text collected by the caller is
    preserved in the assistant-prefill message.
    ```python
    import threading
    from llama_cpp import Llama

    llm = Llama(model_path="Qwen3.6-27B.gguf", n_ctx=4096, n_gpu_layers=-1)

    def run_controlled_generation(prompt: str, timeout_seconds: int = 10):
        messages = [{"role": "user", "content": prompt}]

        # 1. Set a time bomb to interrupt long <think> phases
        def timeout_handler():
            llm.abort()

        timer = threading.Timer(timeout_seconds, timeout_handler)
        timer.start()

        stream = llm.create_chat_completion(
            messages=messages, max_tokens=2048, stream=True
        )

        partial_response = ""
        finish_reason = None

        for chunk in stream:
            finish_reason = chunk["choices"][0].get("finish_reason")

            if finish_reason is not None and finish_reason != "abort":
                timer.cancel()
                break

            if finish_reason == "abort":
                break

            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta:
                partial_response += delta
                print(delta, end="", flush=True)

        # 2. Forced Intervention and Prefill Continuation
        if finish_reason == "abort":
            # Inject bridge text to forcefully close the reasoning tag
            bridge_text = "\n...Wait, I have thought long enough, let's start answering the user.\n</think>\n\n"
            print(bridge_text, end="", flush=True)

            prefilled_content = partial_response + bridge_text
            messages.append({"role": "assistant", "content": prefilled_content})

            # Use assistant_prefill=True to seamlessly continue the text block
            stream_part2 = llm.create_chat_completion(
                messages=messages,
                max_tokens=2048,
                stream=True,
                assistant_prefill=True
            )

            for chunk in stream_part2:
                delta = chunk["choices"][0]["delta"].get("content", "")
                if delta:
                    print(delta, end="", flush=True)

    run_controlled_generation("Explain quantum mechanics in a way that relates to bugs in code.", timeout_seconds=8)
    ```
8. **Runtime Logging & Backend Noise Filtering**:

   `Llama` supports fine-grained native llama.cpp / ggml logging through `verbosity`. This is more precise than the legacy `verbose` boolean flag.

   ```python
   from llama_cpp import Llama

   # Legacy behavior:
   # verbose=False -> error-only logs
   llm_quiet = Llama(
       model_path="models/qwen3.gguf",
       verbose=False,
   )

   # Recommended precise logging:
   # 0 = output, 1 = error, 2 = warning, 3 = info, 4 = trace, 5 = debug
   llm = Llama(
       model_path="models/qwen3.gguf",
       verbosity=3,  # llama.cpp-style default info logs
   )
    ```

    For low-level debugging, use `verbosity=5`. By default, the logger may suppress known noisy backend messages such as CUDA Graph reuse logs. Pass `log_filters=[]` to disable all substring filtering.

    ```python
    llm = Llama(
        model_path="models/qwen3.gguf",
        verbosity=5,
        log_filters=[],  # show all debug logs, including normally filtered ones
    )
    ```

    To suppress additional noisy messages, pass substring filters:

    ```python
    llm = Llama(
        model_path="models/qwen3.gguf",
        verbosity=5,
        log_filters=[
            "CUDA Graph id",
            "clip_model_loader: tensor",
            "ggml_cuda_graph_update_required",
        ],
    )
    ```

    You can also adjust logging at runtime:

    ```python
    llm.set_verbosity(5)
    llm.add_log_filters(["llama_perf_context_print"])

    # Later, return to warning-level logs.
    llm.set_verbosity(2)
    ```

    **Important:** native backend logging is process-global. Runtime changes affect all `Llama` instances in the same Python process.

    **verbose=False** vs. **verbosity=0**: These have distinct behaviors.
    - `verbose=False` suppresses wrapper prints and sets native logging to ERROR, unless `verbosity` overrides it.
    - `verbosity=0` hides severity-based native messages, including errors. Output-level messages remain visible unless `show_output=False` is set through `configure_logging()`.

---

## Embeddings

The `Llama` embedding methods are maintained and use streaming batches. Create
the model with `embeddings=True` before calling them.

```python
from llama_cpp import Llama, LLAMA_POOLING_TYPE_UNSPECIFIED

llm = Llama(
    model_path="path/to/embedding-model.gguf",
    embeddings=True,
    pooling_type=LLAMA_POOLING_TYPE_UNSPECIFIED,
    n_batch=512,
    n_ubatch=512,
    n_seq_max=8,
    kv_unified=True,
)

try:
    # Raw sequence embeddings with explicit L2 normalization.
    vectors = llm.embed(["query", "document"], normalize=2)

    # OpenAI-compatible response.
    response = llm.create_embedding(
        ["query", "document"],
        normalize=True,
    )
finally:
    llm.close()
```

### `embed(input, normalize=False, truncate=True, separator=None, return_count=False)`

Generate raw embedding values for strings or pre-tokenized inputs.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `input` | `Union[str, List[str], List[List[int]]]` | Required | A single string, a list of strings, or a list containing pre-tokenized token-ID lists. |
| `normalize` | `Union[bool, int]` | `False` | `False` returns raw values, while `True` applies L2 normalization. Integer modes are listed below. Rank outputs are not normalized. |
| `truncate` | `bool` | `True` | Truncate each input to `min(n_ctx_seq(), n_ctx(), n_batch)`, also bounded by `n_ubatch` for non-causal attention. If disabled, exceeding any applicable limit raises `ValueError` before decoding that input. |
| `separator` | `Optional[str]` | `None` | Split a single string into multiple independent inputs. When set, the result uses the batch return shape. |
| `return_count` | `bool` | `False` | Return `(result, total_token_count)` instead of only the embedding result. |

Normalization modes follow the llama.cpp embedding example:

| Value | Behavior |
|---|---|
| `False` or `-1` | No normalization |
| `True` or `2` | Euclidean/L2 normalization |
| `0` | Scale by the maximum absolute value to a maximum magnitude of `32760` |
| `1` | Taxicab/L1 normalization |
| Integer greater than `2` | Corresponding p-norm normalization |

Unlike `LlamaEmbedding.embed()`, the standard `Llama.embed()` method defaults to
raw, unnormalized output for backward compatibility.

The return shape depends on the input and pooling type:

| Input / pooling mode | Return shape |
|---|---|
| Single string with sequence pooling | `List[float]` |
| String list or separator-split string with sequence pooling | `List[List[float]]` |
| `LLAMA_POOLING_TYPE_NONE` | One token embedding matrix per input: `List[List[float]]` for a single string or `List[List[List[float]]]` for a batch |
| `LLAMA_POOLING_TYPE_RANK` with one classifier output | A scalar for a single string or a list of scalars for a batch |
| `LLAMA_POOLING_TYPE_RANK` with multiple classifier outputs | A classifier vector for each input |
| Any mode with `return_count=True` | `(result, total_token_count)` |

Use `LLAMA_POOLING_TYPE_UNSPECIFIED` for ordinary sentence embeddings unless
the model documentation requires a specific sequence pooling strategy.
`LLAMA_POOLING_TYPE_NONE` is token-level output and should not be used when one
vector per input document is expected.

Embedding requests reset existing generation, output, checkpoint, and draft
state before decoding. Cleanup runs on success and on exceptions after execution
begins. Outputs are copied before native memory is cleared; callers may retain
the returned vectors. Do not interleave embedding requests with an active
stream on the same instance.

### `create_embedding(input, model=None, normalize=False, truncate=True)`

Wrap sequence or token-level embedding output in an OpenAI-compatible response:

```python
{
    "object": "list",
    "data": [
        {
            "object": "embedding",
            "embedding": [...],
            "index": 0,
        }
    ],
    "model": "path/to/embedding-model.gguf",
    "usage": {
        "prompt_tokens": 12,
        "total_tokens": 12,
    },
}
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `input` | `Union[str, List[str]]` | Required | One string or a list of strings. |
| `model` | `Optional[str]` | `None` | Model name placed in the response. Defaults to `model_path`. |
| `normalize` | `Union[bool, int]` | `False` | Passed directly to `embed()`. |
| `truncate` | `bool` | `True` | Passed directly to `embed()`. |

For parallel batches, `n_seq_max` must cover every sequence ID active in a
single decode batch. The default `n_seq_max=1` is valid and processes multiple
inputs sequentially. Increasing it allows more inputs to be decoded in
parallel; for example, `n_seq_max=8` permits IDs `0` through `7` in one batch.
`n_batch` limits logical input tokens, `n_ubatch` controls the physical token
batch, and `n_seq_max` limits independent sequences.
The batcher also limits combined input tokens to `n_ctx()` and each individual
input to `n_ctx_seq()`; unified KV shares total capacity across inputs.

`LlamaEmbedding` remains available as the specialized convenience class. It
automatically enables embedding-oriented context options, defaults to L2
normalization, provides additional output formats, and adds the `rank()` helper
for formatting query/document pairs. Its
[multimodal embedding API](../modules/LlamaEmbedding.md) accepts text/image/audio
inputs with a matching MTMD projector and MEAN, CLS, or LAST pooling. Causal
models are supported when their media does not require chunk-local
bidirectional attention.

> **OpenAI compatibility:** use sequence pooling when calling
> `create_embedding()` through an OpenAI-compatible client. Token-level pooling
> (`LLAMA_POOLING_TYPE_NONE`) produces nested token vectors rather than the
> single flat vector normally expected for each input.

---

## Related Links

* [Wiki index](../index.md)
* [Llama Cache](../modules/LlamaCache.md) - RAM, disk, trie, and Hybrid checkpoint APIs.
* [Llama Embedding](../modules/LlamaEmbedding.md) - Dedicated class for text embeddings and reranking.
* [Llama Speculative Decoding](../modules/LlamaSpeculative.md) - Configuring stateful MTP, DFlash, DFlash2, DSpark, and n-gram speculative engines, rollback, statistics, and benchmarks.
* [llama.cpp ctypes Bindings](../modules/LlamaCppBindings.md) - Source pointers for the low-level llama.cpp and ggml bindings.
* [DFlash2 Speculative Decoding](../examples/dflash2-speculative-decoding.md) - Runnable Qwen3.8 DFlash2 configuration, validation, benchmark, and tuning workflow.
* [Qwen3.5 Image Chat](../examples/vision/vision-qwen.md) - Model/projector setup, chat handler configuration, and media recovery.
