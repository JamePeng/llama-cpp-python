from __future__ import annotations

import multiprocessing

from typing import Optional, List, Literal, Union

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

import llama_cpp
from llama_cpp.llama import Llama, _validate_type_act

# Disable warning for model and model_alias settings
BaseSettings.model_config["protected_namespaces"] = ()


class ModelSettings(BaseSettings):
    """Model settings used to load a Llama model."""

    model: str = Field(
        description="The path to the model to use for generating completions."
    )
    model_alias: Optional[str] = Field(
        default=None,
        description="The alias of the model to use for generating completions.",
    )
    # Model Params
    n_gpu_layers: int = Field(
        default=0,
        ge=-2,
        description="GPU layers to offload. Use 0 for CPU, auto (-1) or all (-2).",
    )
    split_mode: int = Field(
        default=llama_cpp.llama_split_mode.LLAMA_SPLIT_MODE_LAYER,
        description="how to split the model across multiple GPUs",
    )
    load_mode: int = Field(
            default=llama_cpp.llama_load_mode.LLAMA_LOAD_MODE_AUTO,
            description="how to load the model",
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
        default=False, description="Whether to only return the vocabulary."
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
        description="comma seperated list of rpc servers for offloading",
    )
    rpc_local_devices: Optional[List[str]] = Field(
        default=None,
        description="Local GPU device names to include with RPC; an empty list uses only RPC devices.",
    )
    # Context Params
    seed: int = Field(
        default=llama_cpp.LLAMA_DEFAULT_SEED, description="Random seed. -1 for random."
    )
    n_ctx: int = Field(default=2048, ge=0, description="The context size.")
    n_batch: int = Field(
        default=512, ge=1, description="The batch size to use per eval."
    )
    n_ubatch: int = Field(
        default=512, ge=1, description="The physical batch size used by llama.cpp"
    )
    n_seq_max: int = Field(
        default=1, ge=1, description="max number of sequences (i.e. distinct states for recurrent models)"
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
        description="RoPE scaling type, from `enum llama_rope_scaling_type",
    )
    pooling_type: int = Field(
        default=llama_cpp.LLAMA_POOLING_TYPE_UNSPECIFIED,
        description="whether to pool (sum) embedding results by sequence id",
    )
    attention_type: int = Field(
        default=llama_cpp.llama_attention_type.LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        description="attention type to use for embeddings",
    )
    flash_attn_type: int = Field(
        default=llama_cpp.llama_flash_attn_type.LLAMA_FLASH_ATTN_TYPE_AUTO,
        description="when to enable Flash Attention",
    )
    rope_freq_base: float = Field(default=0.0, description="RoPE base frequency")
    rope_freq_scale: float = Field(
        default=0.0, description="RoPE frequency scaling factor"
    )
    yarn_ext_factor: float = Field(default=-1.0)
    yarn_attn_factor: float = Field(default=1.0)
    yarn_beta_fast: float = Field(default=32.0)
    yarn_beta_slow: float = Field(default=1.0)
    yarn_orig_ctx: int = Field(default=0)
    logits_all: bool = Field(default=True, description="Whether to return logits.")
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
        default=True, description="enable single unified KV buffer for the KV cache of all sequences"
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
    clip_model_path: Optional[str] = Field(
        default=None,
        description="Path to a CLIP model to use for multi-modal chat completion.",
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
        description="The model repo id to use for the HuggingFace tokenizer model.",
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
    # KV cache and activation types
    type_k: Optional[int] = Field(
        default=None,
        description="Type of the key cache quantization.",
    )
    type_v: Optional[int] = Field(
        default=None,
        description="Type of the value cache quantization.",
    )
    type_act: Optional[int] = Field(
        default=None,
        description="Activation type: f32 (0, default) or bf16 (30). Unsupported contexts fall back to f32.",
    )
    # Misc
    verbose: bool = Field(
        default=True, description="Whether to print debug information."
    )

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
