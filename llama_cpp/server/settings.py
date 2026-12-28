from __future__ import annotations

import multiprocessing

from typing import Optional, List, Literal, Union

from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings

import llama_cpp
from llama_cpp._logger import _normalize_verbosity, get_log_filters
from llama_cpp.llama import Llama, _validate_moe_cache_sizes, _validate_type_act

# Disable warning for model and model_alias settings
BaseSettings.model_config["protected_namespaces"] = ()

# Look up only known modes. The native string parser aborts on unknown input.
_MODEL_MODES = {
    "load_mode": {llama_cpp.llama_load_mode_name(m).decode(): int(m) for m in llama_cpp.llama_load_mode},
    "lazy_mode": {m.name.rsplit("_", 1)[-1].lower(): int(m) for m in llama_cpp.llama_lazy_mode},
}

# Match the cache formats accepted by common_parse_kv_cache_type in llama.cpp.
_KV_TYPES = {
    name: int(llama_cpp.GGMLType["GGML_TYPE_" + name.upper()])
    for name in ("f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")
}


class ModelSettings(BaseSettings):
    """Model settings used to load a Llama model."""

    model: str = Field(
        description="Local GGUF path or filename pattern within hf_model_repo_id."
    )
    model_alias: Optional[str] = Field(
        default=None,
        description="The alias of the model to use for generating completions.",
    )
    # Model Params
    model_shards: Optional[List[str]] = Field(
        default=None, description="Additional local GGUF paths, such as an external PLE table."
    )
    n_gpu_layers: int = Field(
        default=0,
        ge=-2,
        description="GPU layers to offload. Use 0 for CPU, auto (-1) or all (-2).",
    )
    cpu_moe: bool = Field(
        default=False, description="Keep all MoE expert weights on CPU. Overrides n_cpu_moe."
    )
    n_cpu_moe: int = Field(
        default=0, ge=0, description="Keep MoE expert weights of the first N layers on CPU."
    )
    split_mode: int = Field(
        default=llama_cpp.llama_split_mode.LLAMA_SPLIT_MODE_LAYER,
        description="Multi-GPU split mode (0 none, 1 layer, 2 row, 3 tensor).",
    )
    load_mode: int = Field(
        default=llama_cpp.llama_load_mode.LLAMA_LOAD_MODE_AUTO,
        ge=-1, le=4,
        description="GGUF loading mode (-1 auto, 0 none, 1 mmap, 2 mlock, 3 mmap+mlock, 4 dio).",
    )
    lazy_mode: int = Field(
        default=llama_cpp.llama_lazy_mode.LLAMA_LAZY_MODE_AUTO,
        ge=0, le=2,
        description="Read eligible mmap tensor rows on demand (0 off, 1 auto above 4 GiB, 2 on).",
    )
    main_gpu: int = Field(
        default=0,
        ge=0,
        description="Main GPU to use.",
    )
    tensor_split: Optional[List[float]] = Field(
        default=None,
        description="Split layers across multiple GPUs in proportion.",
    )
    vocab_only: bool = Field(
        default=False, description="Load only the vocabulary, without inference weights."
    )
    load_mtp: bool = Field(
        default=False, description="Load built-in MTP weights. This alone does not enable speculative decoding."
    )
    check_tensors: bool = Field(
        default=False,
        description="Validate model tensor data.",
    )
    use_extra_bufts: bool = Field(
        default=True,
        description="Use extra buffer types (used for weight repacking).",
    )
    no_host: bool = Field(
        default=False,
        description="Bypass host buffer allowing extra buffers to be used.",
    )
    kv_overrides: Optional[List[str]] = Field(
        default=None,
        description="Model metadata overrides in key=type:value format (bool, int, float or str).",
    )
    rpc_servers: Optional[str] = Field(
        default=None,
        description="Comma-separated RPC endpoints for model offloading.",
    )
    rpc_local_devices: Optional[List[str]] = Field(
        default=None,
        description="Local GPU device names to include with RPC; an empty list uses only RPC devices.",
    )
    # Context Params
    seed: int = Field(
        default=llama_cpp.LLAMA_DEFAULT_SEED, description="Random seed. -1 for random."
    )
    n_ctx: int = Field(default=2048, ge=0, description="Total context capacity in tokens. Use 0 for the training length.")
    n_keep: int = Field(
        default=256, ge=0, description="Leading tokens to retain during context shifts. Zero selects 256."
    )
    n_batch: int = Field(
        default=512, ge=1, description="The batch size to use per eval."
    )
    n_ubatch: int = Field(
        default=512, ge=1, description="The physical batch size used by llama.cpp"
    )
    n_seq_max: int = Field(
        default=1, ge=1, le=llama_cpp.LLAMA_MAX_SEQ,
        description="Sequence slots. With kv_unified disabled, slots divide the context capacity.",
    )
    n_rs_seq: int = Field(
        default=0, ge=0, le=0xFFFFFFFF,
        description="Recurrent rollback slots per sequence. When enabled, n_ubatch must exceed n_rs_seq + 1.",
    )
    n_outputs_max: int = Field(
        default=0, ge=0, le=0xFFFFFFFF,
        description="Output rows per batch. Zero uses the effective batch size.",
    )
    n_outputs_max_per_seq: int = Field(
        default=1, ge=0, le=0xFFFFFFFF,
        description="Backend sampler output rows per sequence. Zero uses n_outputs_max.",
    )
    n_threads: int = Field(
        default=max(multiprocessing.cpu_count() // 2, 1),
        ge=1,
        description="Generation threads. Use -1 for all logical CPUs.",
    )
    n_threads_batch: int = Field(
        default=max(multiprocessing.cpu_count(), 1),
        ge=0,
        description="Batch processing threads. Use -1 or 0 for all logical CPUs.",
    )
    rope_scaling_type: int = Field(
        default=llama_cpp.llama_rope_scaling_type.LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        description="RoPE scaling strategy from llama_rope_scaling_type.",
    )
    pooling_type: int = Field(
        default=llama_cpp.LLAMA_POOLING_TYPE_UNSPECIFIED,
        description="Embedding pooling mode (-1 model default, 0 none, 1 mean, 2 CLS, 3 last, 4 rank).",
    )
    attention_type: int = Field(
        default=llama_cpp.llama_attention_type.LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        description="Attention mode (-1 model default, 0 causal, 1 non-causal).",
    )
    flash_attn_type: int = Field(
        default=llama_cpp.llama_flash_attn_type.LLAMA_FLASH_ATTN_TYPE_AUTO,
        description="Flash Attention mode (-1 auto, 0 disabled, 1 enabled).",
    )
    rope_freq_base: float = Field(default=0.0, description="RoPE base frequency")
    rope_freq_scale: float = Field(
        default=0.0, description="RoPE frequency scaling factor"
    )
    yarn_ext_factor: float = Field(default=-1.0, description="YaRN extrapolation mix. Negative uses the model value.")
    yarn_attn_factor: float = Field(default=1.0, description="YaRN attention magnitude scale.")
    yarn_beta_fast: float = Field(default=32.0, description="YaRN low correction dimension.")
    yarn_beta_slow: float = Field(default=1.0, description="YaRN high correction dimension.")
    yarn_orig_ctx: int = Field(default=0, description="Original context length for YaRN.")
    logits_all: bool = Field(
        default=True, description="Keep logits for every token for logprobs. Memory scales with context and vocabulary size."
    )
    embeddings: bool = Field(default=False, description="Whether to use embeddings.")
    offload_kqv: bool = Field(
        default=True, description="Whether to offload kqv to the GPU."
    )
    no_perf: bool = Field(
        default=False,
        description=(
            "Disable native prefill, decode, and sampler timing. Token counts remain "
            "available. Use verbose to control logging separately."
        ),
    )
    op_offload: bool = Field(
        default=True, description="Whether to offload host tensor operations to device"
    )
    swa_full: bool = Field(
        default=True, description="Whether to use full-size SWA cache"
    )
    kv_unified: bool = Field(
        default=True, description="Share one KV buffer across all sequence slots."
    )
    kv_offload_dir: Optional[str] = Field(
        default=None,
        description="Temporary file-backed KV directory for supported sparse attention models on Linux or macOS. Empty disables it.",
    )
    # Hybrid and recurrent prompt checkpoints
    ctx_checkpoints: int = Field(
        default=16, ge=0, description="Maximum hybrid or recurrent prompt checkpoints. Zero disables them."
    )
    checkpoint_interval: int = Field(
        default=4096, ge=1, description="Minimum token interval for periodic prompt checkpoints."
    )
    checkpoint_on_device: bool = Field(
        default=False, description="Store checkpoint tensors on device with one live slot per sequence."
    )
    # Backend Params
    numa: Union[bool, int] = Field(
        default=False,
        description="NUMA strategy. Use false to disable, true to distribute or a strategy ID (0-4).",
    )
    # Chat Format Params
    chat_format: Optional[str] = Field(
        default=None,
        description="Chat format to use.",
    )
    spm_infill: bool = Field(
        default=False, description="Use suffix-prefix-middle token order for infill prompts."
    )
    clip_model_path: Optional[str] = Field(
        default=None,
        description="Projector GGUF for a supported model-specific multimodal chat format.",
    )
    # Cache Params
    cache: bool = Field(
        default=False,
        description="Use a cache to reduce processing times for evaluated prompts.",
    )
    cache_type: Literal["ram", "trie", "disk"] = Field(
        default="ram",
        description="The type of cache to use. Only used if cache is True.",
    )
    cache_size: int = Field(
        default=2 << 30,
        description="The size of the cache in bytes. Only used if cache is True.",
    )
    # Tokenizer Options
    hf_tokenizer_config_path: Optional[str] = Field(
        default=None,
        description="The path to a HuggingFace tokenizer_config.json file.",
    )
    hf_pretrained_model_name_or_path: Optional[str] = Field(
        default=None,
        description="The model name or path to a pretrained HuggingFace tokenizer model. Same as you would pass to AutoTokenizer.from_pretrained().",
    )
    # Loading from HuggingFace Model Hub
    hf_model_repo_id: Optional[str] = Field(
        default=None,
        description="Hugging Face repository for the model and any model-specific projector.",
    )
    # Speculative Decoding
    draft_model: Optional[Literal["ngram-map-k"]] = Field(
        default=None,
        description="Use ngram-map-k for stateful lookup with a fixed three-token key.",
    )
    draft_model_num_pred_tokens: int = Field(
        default=10,
        ge=1,
        description="Maximum number of tokens proposed by ngram-map-k.",
    )
    # MoE Expert Cache
    moe_cache_size: int = Field(
        default=0,
        ge=0,
        description="Device cache size in bytes for host-memory MoE experts; 0 disables it. Experimental.",
    )
    moe_cache_cpu_share: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Fraction of MoE cache misses computed on CPU when caching is enabled. Zero uploads all misses.",
    )
    moe_cache_host_size: int = Field(
        default=0, ge=0,
        description="Host RAM cache for file-backed MoE experts in bytes. Requires moe_cache_size > 0. Zero disables it.",
    )
    # KV cache and activation types
    type_k: Optional[int] = Field(
        default=None,
        description="Key cache GGML type ID or name (" + ", ".join(_KV_TYPES) + ").",
    )
    type_v: Optional[int] = Field(
        default=None,
        description="Value cache GGML type ID or name. Quantized values require Flash Attention.",
    )
    type_act: Optional[int] = Field(
        default=None,
        description="Activation type: f32 (0, default) or bf16 (30). Unsupported contexts fall back to f32.",
    )
    # Logging
    verbose: bool = Field(
        default=True, description="Print Python diagnostics and select native debug logging unless verbosity is set."
    )
    verbosity: Optional[int] = Field(
        default=None, description="Native log level by name or number (0 output, 1 error, 2 warn, 3 info, 4 trace, 5 debug)."
    )
    # Snapshot process-wide filters before the first model changes them.
    log_filters: List[str] = Field(
        default_factory=get_log_filters,
        description="Suppress native log messages containing these substrings. An empty list clears filters.",
    )
    log_filters_case_sensitive: bool = Field(
        default=True, description="Match native log filter substrings case-sensitively."
    )

    @field_validator("load_mode", "lazy_mode", mode="before")
    @classmethod
    def parse_model_mode(cls, value, info: ValidationInfo):
        """Accept llama.cpp mode names alongside numeric enum values."""
        if isinstance(value, str):
            return _MODEL_MODES[info.field_name].get(value.lower(), value)
        return value

    @field_validator("verbosity", mode="before")
    @classmethod
    def parse_verbosity(cls, value):
        """Resolve native logging aliases consistently across configuration sources."""
        if isinstance(value, str) and value.lower() in ("true", "false"):
            value = value.lower() == "true"
        if value is not None and not isinstance(value, (str, int)):
            raise ValueError("Expected a log level name, integer or boolean")
        return None if value is None else _normalize_verbosity(value)

    @field_validator("type_k", "type_v", mode="before")
    @classmethod
    def parse_cache_type(cls, value):
        """Resolve GGML cache formats before passing enum IDs to ctypes."""
        if value is None:
            return None
        if isinstance(value, str):
            value = int(value) if value.isdecimal() else _KV_TYPES.get(value.lower())
        if isinstance(value, bool) or not isinstance(value, int) or value not in _KV_TYPES.values():
            raise ValueError("Expected a supported KV cache type ID or name")
        return value

    @model_validator(mode="after")
    def validate_context_options(self):
        """Catch incompatible context settings before model allocation."""
        _validate_moe_cache_sizes(self.moe_cache_size, self.moe_cache_host_size)
        batch = min(self.n_ctx or self.n_batch, self.n_batch)
        if self.n_rs_seq and min(batch, self.n_ubatch) <= self.n_rs_seq + 1:
            raise ValueError("Recurrent rollback requires effective n_ubatch > n_rs_seq + 1")
        # Native output_reserve needs one row per slot, even during single-token decoding.
        required = max(self.n_seq_max, batch if self.logits_all or self.embeddings else 1)
        if (self.n_outputs_max or batch) < required:
            raise ValueError(f"n_outputs_max must allow at least {required} output rows")
        if self.flash_attn_type == llama_cpp.llama_flash_attn_type.LLAMA_FLASH_ATTN_TYPE_DISABLED:
            if self.type_v in (_KV_TYPES[k] for k in _KV_TYPES if k.startswith(("q", "iq"))):
                raise ValueError("Quantized type_v requires Flash Attention (auto or enabled)")
        return self

    @field_validator("type_act", mode="before")
    @classmethod
    def validate_type_act(cls, value) -> Optional[int]:
        """Accept native CLI names and numeric GGML types before Pydantic coercion."""
        if isinstance(value, str):
            names = {"f32": llama_cpp.GGMLType.GGML_TYPE_F32, "bf16": llama_cpp.GGMLType.GGML_TYPE_BF16}
            value = int(value) if value.isdecimal() else names.get(value.lower(), value)
        return _validate_type_act(value)

    @field_validator("n_gpu_layers", mode="before")
    @classmethod
    def parse_gpu_layers(cls, value):
        """Use the same offload names and numeric IDs as Llama."""
        return Llama._parse_n_gpu_layers(value) if isinstance(value, str) else value

    @field_validator("n_threads", "n_threads_batch", mode="before")
    @classmethod
    def resolve_threads(cls, value):
        """Resolve -1 before range validation, including environment strings."""
        return multiprocessing.cpu_count() if value in (-1, "-1") else value

    @field_validator("numa")
    @classmethod
    def validate_numa(cls, value):
        """Keep boolean shortcuts and reject unknown native strategy IDs."""
        if not 0 <= value < llama_cpp.GGML_NUMA_STRATEGY_COUNT:
            raise ValueError("Invalid NUMA strategy")
        return value


class ServerSettings(BaseSettings):
    """Server settings used to configure the FastAPI and Uvicorn server."""

    # Uvicorn Settings
    host: str = Field(default="localhost", description="Listen address")
    port: int = Field(default=8000, description="Listen port")
    ssl_keyfile: Optional[str] = Field(
        default=None, description="SSL key file for HTTPS"
    )
    ssl_certfile: Optional[str] = Field(
        default=None, description="SSL certificate file for HTTPS"
    )
    # FastAPI Settings
    api_key: Optional[str] = Field(
        default=None,
        description="API key for authentication. If set all requests need to be authenticated.",
    )
    interrupt_requests: bool = Field(
        default=True,
        description="Whether to interrupt requests when a new request is received.",
    )
    disable_ping_events: bool = Field(
        default=False,
        description="Disable EventSource pings (may be needed for some clients).",
    )
    root_path: str = Field(
        default="",
        description="The root path for the server. Useful when running behind a reverse proxy.",
    )


class Settings(ServerSettings, ModelSettings):
    pass


class ConfigFileSettings(ServerSettings):
    """Configuration file format settings."""

    models: List[ModelSettings] = Field(default=[], description="Model configs")
