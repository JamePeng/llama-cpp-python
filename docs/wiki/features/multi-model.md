---
title: Serving Multiple Models with the Python Server
feature_name: Python Server and Model Switching
source_files:
  - llama_cpp/server/__main__.py
  - llama_cpp/server/settings.py
  - llama_cpp/server/model.py
  - llama_cpp/server/types.py
  - llama_cpp/server/app.py
last_updated: 2027-01-01
version_target: "latest"
---

# Serving Multiple Models with the Python Server

Use `python -m llama_cpp.server` to serve local GGUF models through one
OpenAI-compatible endpoint. Give each model an alias and select it in the
request body. The server keeps **one model loaded at a time**.

**Starting with 0.4.13**, the [Python server](../../../README.md#openai-compatible-web-server)
resumes active maintenance. Check `python -m llama_cpp.server --help` for
the loading, cache and logging options available in your build.

## Start a server

From the repository root, follow the [installation guide](../install.md)
for your backend and include the server dependencies with
`python -m pip install -e ".[server]"`. Replace the path with a chat GGUF
that includes a chat template. Run this command in a terminal.

```sh
python -m llama_cpp.server --model /path/to/model/chat.gguf --model_alias chat --logits_all false
```

In a second terminal, list the aliases and send a request. This Python
example uses only the standard library.

```python
import json
from urllib.request import Request, urlopen

base = "http://localhost:8000/v1"
with urlopen(f"{base}/models") as response:
    print([model["id"] for model in json.load(response)["data"]])

body = {
    "model": "chat",
    "messages": [{"role": "user", "content": "Name two cities in Japan."}],
    "max_tokens": 128,
}
request = Request(
    f"{base}/chat/completions",
    data=json.dumps(body).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urlopen(request) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

The first line should include `chat`. The second print displays the reply.
Stop the server with Ctrl+C before starting another configuration on the same port.

## Switch models by alias

Save this example as `models.json`. The second entry assumes a GPU backend
and a compatible MoE model with a separate PLE table, such as Qwen4-35B-A3B.
Replace both paths for that entry with matching GGUF files. For a regular
single-file model, omit `model_shards` and the MoE options.

```json
{
  "models": [
    {
      "model": "/path/to/model/chat.gguf",
      "model_alias": "chat",
      "n_ctx": 4096,
      "logits_all": false
    },
    {
      "model": "/path/to/model/qwen4-main-Q8_0.gguf",
      "model_shards": ["/path/to/model/ple-Q8_0.gguf"],
      "model_alias": "moe",
      "n_gpu_layers": "all",
      "load_mode": "mmap",
      "lazy_mode": "auto",
      "n_cpu_moe": 16,
      "moe_cache_size": 1073741824,
      "moe_cache_cpu_share": 0.5,
      "logits_all": false,
      "verbosity": "info"
    }
  ]
}
```

```sh
python -m llama_cpp.server --config_file models.json
```

Run the client again with `"model": "moe"`. The first request for another
alias includes the time to close the active model and load the next one.
Group related requests under the same alias to reuse its live context.
Send the conversation history with each chat request.

- `ConfigFileSettings` accepts JSON or YAML. Put `ServerSettings` such as
  `host` and `port` at the top level and one `ModelSettings` object per entry
  in `models`. When using a file, put model options in the file. Separate
  model CLI flags do not override its entries.
- `LlamaProxy` loads the first model at startup. Each alias defaults to the
  configured model path. If a request omits `model` or uses an unknown alias,
  the first model handles it. Check `GET /v1/models` for all configured aliases.
- Environment variables use uppercase field names. For example, set
  `N_CPU_MOE=16`. List values use JSON arrays such as
  `LOG_FILTERS='["CUDA Graph"]'` in a POSIX shell.

## Per-model settings

These are **server defaults**. Set them at startup. For a single model,
prefix a field name with `--` on the command line. For example,
`--type_k q8_0 --type_v q8_0` selects an 8-bit KV cache on a compatible backend.

### Loading and CPU placement

| Setting | Default | When to change it |
| --- | --- | --- |
| `model_shards` | None | Add [local GGUF paths](../core/Llama.md#loading-additional-gguf-shards) after the main file. These paths stay local even when `hf_model_repo_id` supplies the main model. |
| `n_gpu_layers` | `0` | Use CPU by default, `auto` (-1), `all` (-2), or a layer count. |
| `load_mode`, `lazy_mode` | Both `auto` | Select [file loading](../../server.md#model-loading-mode). Lazy reads require mmap. Choose `off` (0), `auto` (1) for eligible tensors above 4 GiB, or `on` (2) for all eligible tensors. |
| `cpu_moe`, `n_cpu_moe` | `false`, `0` | Keep expert weights for all layers or the first N layers on CPU. `cpu_moe=true` takes precedence. |
| `moe_cache_size`, `moe_cache_cpu_share` | `0`, `0.0` | Set a GPU cache budget in bytes for host experts. Zero disables caching. The CPU share ranges from 0 to 1. The example requests 1 GiB and a 50% share of misses. |
| `moe_cache_host_size` | `0` | Optional host RAM budget in bytes for file-backed experts. Requires a positive `moe_cache_size`. The Python server CLI also takes bytes (`--moe_cache_host_size`), while llama.cpp's `--moe-cache-host-mib` takes MiB. |
| `n_threads`, `n_threads_batch` | Half, all logical CPUs | Set generation and batch threads. Use `-1` for all logical CPUs in either field. |
| `numa` | `false` | Use a boolean or a [NUMA strategy ID](../core/Llama.md#numa-strategies). |
| `kv_overrides` | None | Override GGUF metadata with `key=type:value` entries. Types are `bool`, `int`, `float` and `str`. Strings can contain `:` and `=`. |
| `load_mtp` | `false` | Load built-in MTP weights. [Server speculation](../modules/LlamaSpeculative.md#server-configuration) still uses n-gram lookup. |
| `spm_infill` | `false` | Use suffix-prefix-middle order for a model trained with that infill format. |

### Context and output capacity

| Setting | Default | When to change it |
| --- | --- | --- |
| `n_ctx`, `n_keep` | `2048`, `256` | Set total context length and leading tokens to retain during context shifts. `n_ctx=0` uses the training length. `n_keep=0` selects 256. |
| `n_batch`, `n_ubatch`, `n_rs_seq` | `512`, `512`, `0` | Set logical batch size, physical micro-batch size and recurrent rollback slots per sequence. When rollback is enabled, the effective micro-batch must exceed `n_rs_seq + 1`. |
| `logits_all` | `true` | Keep enabled for completion log probabilities. Disable to reduce memory use for long contexts when you only need text. |
| `n_outputs_max` | `0` | Zero uses the effective batch size. Reserve at least one output row per sequence and a full batch for `logits_all` or `embeddings`. |
| `n_outputs_max_per_seq` | `1` | Limit backend sampler outputs per sequence. Zero uses the total output limit. |
| `kv_unified`, `n_seq_max` | `true`, `1` | Disabling unified KV partitions capacity across sequence slots. Adding slots does not make the server handle requests in parallel. |

### Caches and logging

| Setting | Default | When to change it |
| --- | --- | --- |
| `type_k`, `type_v` | Native defaults | Use [GGML IDs](../core/Llama.md#kv-cache-data-types) or names from the list below. Quantized V requires Flash Attention on auto or enabled. |
| `kv_offload_dir` | None | Use a temporary file-backed KV cache on supported sparse attention models on Linux or macOS. An empty string disables it. |
| `ctx_checkpoints`, `checkpoint_interval` | `16`, `4096` | Set the [hybrid checkpoint](caching.md#hybrid-checkpoints-and-cache-misses) limit and minimum periodic interval in tokens. Use `ctx_checkpoints=0` to disable prompt checkpoints. |
| `checkpoint_on_device` | `false` | Store checkpoint tensors on the device with one live slot per sequence. |
| `verbosity` | Follows `verbose` | Select a [native log level](../core/Llama.md#runtime-logging-parameters) by name or number, such as `warn` or `2`. |
| `log_filters`, `log_filters_case_sensitive` | Current filters, `true` | Suppress messages containing matching substrings. Use an empty list to clear filters. |

Supported KV names are `f32`, `f16`, `bf16`, `f8_e4m3`, `q8_0`, `q4_0`,
`q4_1`, `iq4_nl`, `q5_0` and `q5_1`. Model and backend restrictions still
apply. [Activation precision](../../server.md#activation-precision) is configured separately.

## Request options and upgrades

**Changed in 0.4.13** — Malformed token IDs in `logit_bias`, unsupported
output counts and multiple prompts now return HTTP 422 before streaming begins. Check
`http://localhost:8000/docs` for the fields accepted by each endpoint.
Some [Python sampling options](../core/Llama.md#sampling-parameters-and-precedence)
are absent from the HTTP schema and can be silently ignored.

| Request | Current behavior |
| --- | --- |
| `/v1/chat/completions` | Set `"add_generation_prompt": false` at the top level to omit the assistant prefix in templates that honor the flag. The default is `true`. |
| [Jinja variables](../core/Llama.md#per-request-template-variables) | Send `"chat_template_kwargs": {"enable_thinking": true}`. Reserved inputs such as `messages`, `tools` and `add_generation_prompt` inside this object return HTTP 422. |
| [Reasoning output](../core/Llama.md#reasoning-output) | Set `"reasoning_format": "deepseek"` at the top level to separate the first reasoning block. Set `"reasoning_start_in_prompt": true` only for an open prompt block. Override the tags with `reasoning_start` and `reasoning_end`. |
| `/v1/completions` | Send one prompt as a string or a single-item list. Remove `best_of`. Multiple prompts or any `best_of` field return HTTP 422. |
| Both completion endpoints | Omit `n` or use `1`. For multiple replies, send separate requests. |
| Token bias | Use `"logit_bias": {"123": -2.5}` for a decimal token ID. With `"logit_bias_type": "tokens"`, keys are text and the bias applies to every token that text produces. |
| Penalties | A null `present_penalty` or `frequency_penalty` uses zero. The `presence_penalty` alias applies when `present_penalty` is zero. See [repetition history](../../server.md#repetition-history). |

If the server returns HTTP 422, inspect `error.message` and `error.param`
before retrying. Check the request body even when streaming is enabled.
