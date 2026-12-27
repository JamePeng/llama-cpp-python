# llama-cpp-python Wiki

Welcome to the `llama-cpp-python` wiki :)

First [install the library](install.md) and [verify the installation](install.md#verify-installation).
Then use [`Llama`](core/Llama.md) to load a GGUF model and
[send your first message](core/Llama.md#create_chat_completion).

[Quick Navigation](#quick-navigation) · [Start with a task](#start-with-a-task) ·
[Recommended reading order](#recommended-reading-order) · [Completed pages](#completed-pages)

**What's changed?** Check the [changelog](../../CHANGELOG.md) for new
features and upgrade notes. This Wiki follows the source in this checkout.
Run `python -m pip show llama-cpp-python` in your project environment to
check your installed version. Features under **Unreleased** may be missing
from your installation.

## Quick Navigation

### Getting Started

| Page | Description |
|---|---|
| [Installation](install.md) | Build and source-installation guide covering Python setup, CMake options, native backends, hardware acceleration, rebuilds, and verification. |

### Core API

| Page | Description |
|---|---|
| [Llama](core/Llama.md) | Load and [inspect a model](core/Llama.md#model-inspection), [start a chat](core/Llama.md#create_chat_completion), generate text, configure sampling and caching, or use embeddings and [decisions](core/Llama.md#create_decision). |

### Modules

| Page | Description |
|---|---|
| [Llama Multimodal](modules/LlamaMultimodal.md) | Review [shared handler settings](modules/LlamaMultimodal.md#mtmdbasehandler), then [set up a chat handler](modules/LlamaMultimodal.md#genericmtmdchathandler) for images, audio and video. |
| [Llama Cache](modules/LlamaCache.md) | Cache interfaces and implementations for reusing model state across repeated prompts. |
| [Llama Embedding](modules/LlamaEmbedding.md) | Text and multimodal embedding APIs, projector configuration, output formats, and batching behavior. |
| [Llama Batch](modules/LlamaBatch.md) | Internal batch builders, per-entry inputs, range submission, output indices, and resource ownership. |
| [Llama Grammar](modules/LlamaGrammar.md) | Grammar definitions, built-in rules, custom roots, lazy triggers, Schema intersections, depth limits, and sampler ownership. |
| [Speculative decoding](modules/LlamaSpeculative.md) | Configure MTP, DFlash, DFlash2, DSpark, LiliCorr or n-grams, manage state and measure throughput. |
| [Logger](modules/Logger.md) | Python and native logging configuration, callbacks, levels, filtering, and output routing. |
| [llama.cpp ctypes Bindings](modules/LlamaCppBindings.md) | Source-oriented reference for the low-level llama.cpp and ggml ctypes bindings. |
| [MTMD ctypes Bindings](modules/MTMDCppBindings.md) | Native setup, decoding options, media metadata, resource ownership and ABI requirements. |

### Feature Guides

| Page | Description |
|---|---|
| [Caching and State Reuse](features/caching.md) | Live prefixes, full snapshots, partial checkpoints, ownership, and cache misses. |
| [Embeddings and Reranking](features/embeddings-rerank.md) | Sentence and text/image/audio embeddings, token-level vectors, normalization, streaming batches, similarity output, and cross-encoder reranking. |
| [Grammar and Constrained Generation](features/grammar.md) | GBNF and JSON Schema usage, numeric intersections, depth limits, reusable definitions, lazy sampling, and conversion limitations. |
| [Python Server and Model Switching](features/multi-model.md) | Start the Python server, route requests by alias, configure loading, MoE, KV caches and logging, and diagnose rejected requests. |
| [RPC Model Offloading](features/rpc.md) | Build and start an RPC backend, select remote and local devices, handle registration failures, and use multimodal models. |

### Examples

| Page | Description |
|---|---|
| [Qwen3.5 Image Chat](examples/vision/vision-qwen.md) | Matching model/projector setup, image requests, n-gram speculation, and prefill recovery. |
| [Inkling 2 Mini Image Chat](examples/vision/vision-inkling2.md) | Run image chat with speculation off, DFlash2, or DSpark. Compare end-to-end latency and output throughput on the same requests. |
| [Stateful Speculative Decoding](examples/speculative-decoding.md) | Choose a draft source, run a DSpark sidecar, compare host/device feature transfer, and understand state reuse. |
| [DFlash2 Speculative Decoding](examples/dflash2-speculative-decoding.md) | Configure a DFlash2 sidecar, validate selector execution, compare ordinary and speculative output, and tune draft length. |
| [MTMD Speech Synthesis](examples/audio/audio-tts.md) | Generate speech or YuE2 stereo songs; learn model options and explore CLI and Streamlit examples. |

### Troubleshooting

| Page | Description |
|---|---|
| [Runtime Troubleshooting](troubleshooting.md) | Cache misses, stale snapshots, cancellation, media failures, and embedding state changes. |

### Development

| Page | Description |
|---|---|
| [Git Commit Generation Agent](development/git-commit-generation-agent.md) | Maintainer workflow for producing clear, structured, and source-aware Git commit messages. |

### Wiki Maintenance

| Page | Description |
|---|---|
| [Wiki Schema](SCHEMA.md) | Page coverage, metadata, evidence and writing conventions. |
| [Contributing to the Wiki](contributing-to-wiki.md) | Choose where to document a change, maintain links and review examples. |

---

## Start with a task

| I want to… | Start here | What I get |
| --- | --- | --- |
| Set up the library | [Install](install.md) and [verify the package](install.md#verify-installation) | An import check and the installed version |
| Chat with a local model | [Send a message](core/Llama.md#create_chat_completion) | The assistant's reply as text |
| Describe a picture | [Load a vision model and an image](modules/LlamaMultimodal.md#image-chat) | A text description |
| Ask another question about the same image | [Keep the image and previous replies in the conversation](modules/LlamaMultimodal.md#follow-up-questions-about-the-same-media) | An answer that uses the earlier context |
| Summarize a video | [Read sampled frames](../../README.md#loading-a-local-video-with-generic-mtmd) or [include the soundtrack with Gemma4](../../README.md#send-a-video-with-its-soundtrack) | A summary of the action and, with audio, the dialogue |
| Transcribe a recording | [Run speech recognition](../../README.md#speech-recognition-with-qwen3-asr-speech-to-text) | A text transcript |
| Read text aloud | [Generate speech](examples/audio/audio-tts.md#usage) | A WAV file I can play |
| Extract fields from text | [Request structured JSON](core/Llama.md#structured-json-output) | A JSON string to parse in the next step |
| Find relevant documents | [Choose embeddings or reranking](features/embeddings-rerank.md#when-to-use) | Vectors for search or scores for sorting results |
| Serve several local models | [Switch models by alias](features/multi-model.md#switch-models-by-alias) | One HTTP endpoint with separate settings for each model |

### Build with a coding assistant

Share the relevant guide, your installed version and the files you have.
Describe a small input and how you'll check the result. Here's a request
you can use with the [image chat guide](modules/LlamaMultimodal.md#image-chat).

> Write a Python script that describes a local photo and saves the description
> to a UTF-8 text file. I have a vision model, its matching projector and a
> JPEG. Accept their paths as arguments. Follow the image chat example, check that
> my installed version supports the calls, and show me how to run it. If a
> required file is missing, tell me which one. Close the model and handler
> even if the request fails.

Try one photo first. Open the text file and check that it describes the
photo before asking the assistant to process a whole folder.

---

## Recommended Reading Order

### Start with the basics

1. [Install the library](install.md) and [verify the native runtime](install.md#verify-installation).
2. Learn how [`Llama`](core/Llama.md) loads a model, then [send a chat request](core/Llama.md#create_chat_completion) and read the reply.

### Image, audio and video chat

1. Review the [shared settings in `MTMDBaseHandler`](modules/LlamaMultimodal.md#mtmdbasehandler).
2. Use [`GenericMTMDChatHandler`](modules/LlamaMultimodal.md#genericmtmdchathandler) for a [first image request](modules/LlamaMultimodal.md#image-chat).
3. For the Gemma4 examples, [load the model and projector once](modules/LlamaMultimodal.md#load-once), then [try different attachments](modules/LlamaMultimodal.md#images-audio-video-and-mixed-attachments).
4. [Ask follow-up questions](modules/LlamaMultimodal.md#follow-up-questions-about-the-same-media) and [stream the reply](modules/LlamaMultimodal.md#stream-output-and-measure-response-time).

### Other workflows

For model configuration and reuse:

1. [Llama Cache](modules/LlamaCache.md)
2. [Caching and State Reuse](features/caching.md)
3. [Logger](modules/Logger.md)
4. [Python server settings and model switching](features/multi-model.md)

For embeddings and reranking:

1. [Llama Embedding](modules/LlamaEmbedding.md)
2. [Embeddings and Reranking](features/embeddings-rerank.md)

For grammar-constrained generation:

1. [Llama Grammar](modules/LlamaGrammar.md)
2. [Grammar and Constrained Generation](features/grammar.md)

For speculative decoding:

1. [Choose an engine and configure it](modules/LlamaSpeculative.md)
2. [Run DSpark](examples/speculative-decoding.md) or [configure DFlash2](examples/dflash2-speculative-decoding.md)
3. [Check media and state reuse](modules/LlamaSpeculative.md#limitations-and-lifecycle-notes)
4. [Measure and tune performance](modules/LlamaSpeculative.md#benchmarking-and-tuning)

For RPC model offloading:

1. [Installation](install.md#rpc-build-option)
2. [RPC Model Offloading](features/rpc.md)

For text-to-speech:

1. [MTMD Speech Synthesis](examples/audio/audio-tts.md) — supported speech models, YuE2 songs, reference audio, generation controls, and output formats.
2. [CLI TTS Example](../../examples/high_level_api/mtmd_tts.py) — single requests, multilingual scenarios, and batch synthesis.
3. [Streamlit TTS Playground](../../examples/streamlit_tts/README.md) — reference upload/recording, playback, and downloads.

For documentation contributors:

1. [Wiki Schema](SCHEMA.md)
2. [Contributing to the Wiki](contributing-to-wiki.md)
3. [Git Commit Generation Agent](development/git-commit-generation-agent.md)

---

## Documentation Status

### Completed pages

These links cover the reviewed Wiki pages available in this checkout.
Paths are relative to `docs/wiki/`. Empty placeholders and planned topics
are excluded.

- [`install.md`](install.md)
- [`core/Llama.md`](core/Llama.md)
- [`modules/LlamaMultimodal.md`](modules/LlamaMultimodal.md)
- [`modules/LlamaCache.md`](modules/LlamaCache.md)
- [`modules/LlamaEmbedding.md`](modules/LlamaEmbedding.md)
- [`modules/LlamaBatch.md`](modules/LlamaBatch.md)
- [`modules/LlamaGrammar.md`](modules/LlamaGrammar.md)
- [`modules/LlamaSpeculative.md`](modules/LlamaSpeculative.md)
- [`modules/Logger.md`](modules/Logger.md)
- [`modules/LlamaCppBindings.md`](modules/LlamaCppBindings.md)
- [`modules/MTMDCppBindings.md`](modules/MTMDCppBindings.md)
- [`features/caching.md`](features/caching.md)
- [`features/embeddings-rerank.md`](features/embeddings-rerank.md)
- [`features/grammar.md`](features/grammar.md)
- [`features/multi-model.md`](features/multi-model.md)
- [`features/rpc.md`](features/rpc.md)
- [`examples/vision/vision-qwen.md`](examples/vision/vision-qwen.md)
- [`examples/vision/vision-inkling2.md`](examples/vision/vision-inkling2.md)
- [`examples/speculative-decoding.md`](examples/speculative-decoding.md)
- [`examples/dflash2-speculative-decoding.md`](examples/dflash2-speculative-decoding.md)
- [`examples/audio/audio-tts.md`](examples/audio/audio-tts.md)
- [`troubleshooting.md`](troubleshooting.md)
- [`development/git-commit-generation-agent.md`](development/git-commit-generation-agent.md)
- [`SCHEMA.md`](SCHEMA.md)
- [`contributing-to-wiki.md`](contributing-to-wiki.md)

### Planned areas

- Basic and chat-completion examples
- Additional vision models and audio-input examples
- Tool-call feature guide
- Common and MCP type references
- Additional backend diagnostics

---

## Documentation Principles

- Treat source code as the source of truth.
- Keep parameters, defaults, version availability, and behavior aligned with
  the latest implementation.
- Prefer complete, runnable examples without local machine-specific paths.
- Clearly mark deprecated APIs, preview features, and current limitations.
- Distinguish stable public interfaces from private implementation helpers.
- Do not link empty placeholder pages as finished documentation.
- Keep pages concise, practical, and easy to navigate.

---

## Project Links

- [llama-cpp-python on GitHub](https://github.com/JamePeng/llama-cpp-python)
- [Installation guide](install.md)
- [Wiki schema](SCHEMA.md)
- [Contribution guide](contributing-to-wiki.md)
