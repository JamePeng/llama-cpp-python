# OpenAI Compatible Server

Starting with **0.4.13**, the [Python server](../README.md#openai-compatible-web-server)
resumes active maintenance alongside the `Llama` API. See the
[Wiki guide](wiki/features/multi-model.md) for a working client, model switching
and per-model settings.

## Setup

### Installation

From the repository root, install this checkout with the server dependencies.

```bash
python -m pip install -e ".[server]"
```

### Running the server

Start the server with a local GGUF.

```bash
python -m llama_cpp.server --model /path/to/model/chat.gguf --model_alias chat
```

### Server options

For a full list of options, run:

```bash
python3 -m llama_cpp.server --help
```

Use CLI flags or uppercase environment variables such as `MODEL` for a
single model. See [per-model settings](wiki/features/multi-model.md#per-model-settings)
for server defaults, cache types, MoE placement, checkpoints and log filters.
For multiple models, use a [configuration file](#configuration-and-multi-model-support).

#### Model loading mode

Use `load_mode` to select how the server loads model data. The corresponding
CLI option is `--load_mode`, the environment variable is `LOAD_MODE`, and a
multi-model JSON configuration can set `"load_mode"` for each model.
Use the numeric ID or the corresponding name (`auto`, `none`, `mmap`,
`mlock`, `mmap+mlock` or `dio`). For eligible memory-mapped tensors,
`lazy_mode` controls on-demand reads.
`use_mmap`, `use_direct_io`, and `use_mlock` are no longer server settings.

> **Upgrading to 0.4.12** — Remove `--mul_mat_q` and `--last_n_tokens_size`
> from launch commands and the corresponding keys from model configuration
> files. Neither option affected inference. The backend selects matrix
> multiplication kernels automatically.

| Value | Mode | Description |
|---:|---|---|
| `-1` | `LLAMA_LOAD_MODE_AUTO` | Default. Let llama.cpp choose from device capabilities: mmap where supported, ordinary loading otherwise. |
| `0` | `LLAMA_LOAD_MODE_NONE` | Use no special model-loading mode. |
| `1` | `LLAMA_LOAD_MODE_MMAP` | Memory-map the model. |
| `2` | `LLAMA_LOAD_MODE_MLOCK` | Keep the loaded model in RAM rather than allowing it to be swapped or compressed. |
| `3` | `LLAMA_LOAD_MODE_MMAP_MLOCK` | Memory-map the model and keep its mapped pages in RAM. |
| `4` | `LLAMA_LOAD_MODE_DIRECT_IO` | Use direct I/O when it is available. |

For example, enable memory mapping and automatic lazy reads.

```bash
python -m llama_cpp.server --model /path/to/model/chat.gguf --load_mode mmap --lazy_mode auto
```

#### Activation precision

Use `--act-type bf16` or `--type_act 30` to request BF16 activations.
The per-model JSON setting is `"type_act": "bf16"` and the environment
variable is `TYPE_ACT`. F32 (`f32` or `0`) is the default and the fallback
for unsupported contexts. See [activation precision](wiki/core/Llama.md#activation-precision).

## Repetition history

Starting in 0.4.12, both `/v1/completions` and `/v1/chat/completions` accept
`penalty_last_n` in the JSON request body. It controls how many recent tokens
count toward repetition, frequency, and presence penalties. The default is
`64`. Use `0` to disable these penalties or `-1` to use the full per-sequence
context. Values below `-1` return HTTP 422. Set the penalty strength separately
with `repeat_penalty`, `frequency_penalty`, or `presence_penalty`.

See [request options and upgrades](wiki/features/multi-model.md#request-options-and-upgrades)
for null penalties, `logit_bias`, single-output requests and removal of `best_of`.

## Guides

### Code Completion

`llama-cpp-python` supports code completion via GitHub Copilot.

*NOTE*: Without GPU acceleration this is unlikely to be fast enough to be usable.

You'll first need to download one of the available code completion models in GGUF format:

- [replit-code-v1_5-GGUF](https://huggingface.co/abetlen/replit-code-v1_5-3b-GGUF)

Then you'll need to run the OpenAI compatible web server with a increased context size substantially for GitHub Copilot requests:

```bash
python3 -m llama_cpp.server --model <model_path> --n_ctx 16192
```

Then just update your settings in `.vscode/settings.json` to point to your code completion server:

```json
{
    "github.copilot.advanced": {
        "debug.testOverrideProxyUrl": "http://<host>:<port>",
        "debug.overrideProxyUrl": "http://<host>:<port>"
    }
}
```

### Function Calling

`llama-cpp-python` supports structured function calling based on a JSON schema.
Function calling is completely compatible with the OpenAI function calling API and can be used by connecting with the official OpenAI Python client.

You'll first need to download one of the available function calling models in GGUF format:

- [functionary](https://huggingface.co/meetkai)

Then when you run the server you'll need to also specify either `functionary-v1` or `functionary-v2` chat_format.

Note that since functionary requires a HF Tokenizer due to discrepancies between llama.cpp and HuggingFace's tokenizers as mentioned [here](https://github.com/abetlen/llama-cpp-python/blob/main?tab=readme-ov-file#function-calling), you will need to pass in the path to the tokenizer too. The tokenizer files are already included in the respective HF repositories hosting the gguf files.

```bash
python3 -m llama_cpp.server --model <model_path_to_functionary_v2_model> --chat_format functionary-v2 --hf_pretrained_model_name_or_path <model_path_to_functionary_v2_tokenizer>
```

Check out this [example notebook](https://github.com/abetlen/llama-cpp-python/blob/main/examples/notebooks/Functions.ipynb) for a walkthrough of some interesting use cases for function calling.

### Multimodal Models

The server supports image input through model-specific chat handlers.
Use a matching GGUF model, projector, and `chat_format`.

You'll first need to download one of the available multi-modal models in GGUF format:

- [llava-v1.5-7b](https://huggingface.co/mys/ggml_llava-v1.5-7b)
- [llava-v1.5-13b](https://huggingface.co/mys/ggml_llava-v1.5-13b)
- [bakllava-1-7b](https://huggingface.co/mys/ggml_bakllava-1)
- [llava-v1.6-34b](https://huggingface.co/cjpais/llava-v1.6-34B-gguf)
- [moondream2](https://huggingface.co/vikhyatk/moondream2)

Pass the projector path as `--clip_model_path`. For LLaVA 1.5 and BakLLaVA,
use `--chat_format llava-1-5`; LLaVA 1.6 uses `llava-1-6`, and Moondream2 uses
`moondream`. For example, with a LLaVA 1.5 model:

```bash
python3 -m llama_cpp.server --model <model_path> --clip_model_path <clip_model_path> --chat_format llava-1-5
```

Then you can just use the OpenAI API as normal

```python3
from openai import OpenAI

client = OpenAI(base_url="http://<host>:<port>/v1", api_key="sk-xxx")
response = client.chat.completions.create(
    model="gpt-4-vision-preview",
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "<image_url>"
                    },
                },
                {"type": "text", "text": "What does the image say"},
            ],
        }
    ],
)
print(response)
```

## Configuration and Multi-Model Support

Pass a JSON or YAML file with `--config_file` or set `CONFIG_FILE`.

```bash
python -m llama_cpp.server --config_file models.json
```

The server loads the first entry in `models` at startup. Use its `model_alias`
or another configured alias in the request's `model` field. Switching aliases
unloads the current model. See the [two-model example](wiki/features/multi-model.md#switch-models-by-alias)
for a configuration with a separate PLE table and an MoE expert cache.

```json
{
    "host": "0.0.0.0",
    "port": 8080,
    "models": [
        {
            "model": "models/OpenHermes-2.5-Mistral-7B-GGUF/openhermes-2.5-mistral-7b.Q4_K_M.gguf",
            "model_alias": "gpt-3.5-turbo",
            "chat_format": "chatml",
            "n_gpu_layers": -1,
            "offload_kqv": true,
            "n_threads": 12,
            "n_batch": 512,
            "n_ctx": 2048
        },
        {
            "model": "models/OpenHermes-2.5-Mistral-7B-GGUF/openhermes-2.5-mistral-7b.Q4_K_M.gguf",
            "model_alias": "gpt-4",
            "chat_format": "chatml",
            "n_gpu_layers": -1,
            "offload_kqv": true,
            "n_threads": 12,
            "n_batch": 512,
            "n_ctx": 2048
        },
        {
            "model": "models/ggml_llava-v1.5-7b/ggml-model-q4_k.gguf",
            "model_alias": "gpt-4-vision-preview",
            "chat_format": "llava-1-5",
            "clip_model_path": "models/ggml_llava-v1.5-7b/mmproj-model-f16.gguf",
            "n_gpu_layers": -1,
            "offload_kqv": true,
            "n_threads": 12,
            "n_batch": 512,
            "n_ctx": 2048
        },
        {
            "model": "models/mistral-7b-v0.1-GGUF/ggml-model-Q4_K.gguf",
            "model_alias": "text-davinci-003",
            "n_gpu_layers": -1,
            "offload_kqv": true,
            "n_threads": 12,
            "n_batch": 512,
            "n_ctx": 2048
        },
        {
            "model": "models/replit-code-v1_5-3b-GGUF/replit-code-v1_5-3b.Q4_0.gguf",
            "model_alias": "copilot-codex",
            "n_gpu_layers": -1,
            "offload_kqv": true,
            "n_threads": 12,
            "n_batch": 1024,
            "n_ctx": 9216
        }
    ]
}
```

The [settings reference](#server-options-reference) covers the file format
and options for each model.

## Server Options Reference

::: llama_cpp.server.settings.ConfigFileSettings
    options:
        show_if_no_docstring: true

::: llama_cpp.server.settings.ServerSettings
    options:
        show_if_no_docstring: true

::: llama_cpp.server.settings.ModelSettings
    options:
        show_if_no_docstring: true
