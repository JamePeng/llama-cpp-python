# Qwen4-35B-A3B image chat

This command-line example sends one image and question with thinking disabled,
using the template embedded in the target GGUF. For multi-turn conversations
with text, images or video, use the [Streamlit chat](../qwen4_mtmd_chat/README.md).

## Prepare the weights

Place the target, PLE table and projector from the same checkpoint in one
directory. Add the MTP file to try speculative decoding. To create the files
from the original checkpoint, run
the vendored [converter](../../vendor/llama.cpp/convert_hf_to_gguf.py) once
per row, passing the checkpoint directory, the listed flags and
`--outfile <filename>`.

| Filename | Converter flags | Python loading argument |
| --- | --- | --- |
| `qwen4-main-Q8_0.gguf` | `--no-mtp --no-ple --outtype q8_0` | `model_path` |
| `ple-Q8_0.gguf` | `--ple-only --outtype q8_0` | `model_shards` (required n-gram table for this split target) |
| `mmproj-BF16.gguf` | `--mmproj --outtype bf16` | `mmproj_path` (vision encoder and projector) |
| `mtp-Q8_0.gguf` | `--mtp --outtype q8_0` | `SpecConfig.draft_model_path` (only for MTP) |

## Run the example

From the repository root, replace `./models/qwen4` with your GGUF directory.
This command uses the [newspaper clipping](../../vendor/llama.cpp/tools/mtmd/tests/test-1-positive.png)
included in the vendor checkout.

```shell
python -m examples.vision_qwen4 --model-dir ./models/qwen4 --image vendor/llama.cpp/tools/mtmd/tests/test-1-positive.png --prompt "Transcribe the headline, byline and first two paragraphs of this newspaper clipping."
```

The clipping's headline is **A Powdery Surface Is Closely Explored** and the
byline names **John Noble Wilford**. The example prints the answer, token
counts and elapsed request time. With MTP enabled, it also reports how many
draft tokens the target verified and accepted.

Use `--draft-tokens 0` for ordinary decoding. With the revised external MTP
weights, start with `--draft-tokens 3` and try `4` on your own prompts.
The draft inherits the target's physical micro-batch of 128.
`--n-cpu-moe N` keeps the expert weights of the first N target layers on CPU.
Larger values free GPU memory for the projector or other applications.

## RTX 5090 image benchmark

We ran the command above with `--max-tokens 72` on Windows, using a 32 GB
RTX 5090, an Intel Core i7-12700KF, driver 621.47 and vendor revision
`a274a3948`. Each trial started a fresh Python process and used the same
429 × 806 clipping, prompt and greedy sampler. The model reported 156 prompt
tokens and produced 72 output tokens. The output cap stops the transcription
partway through the second paragraph.

The table shows selected results from 13 configurations. The timer spans
`create_chat_completion`, including first-use projector
initialization, image encoding, prompt processing and generation. Target and
draft model loading finish before the timer starts. For each configuration,
the request time is the median of three trials. Request throughput is 72
divided by that median. The example also prints the model's sustained MTP
decode rate, which measures generation after the first token.

| Target CPU expert layers | Draft tokens per step | Median image request | Output tokens/s including prefill | MTP accepted / verified per request |
| ---: | ---: | ---: | ---: | ---: |
| 9 | 0 | 5.089 s | 14.15 | — |
| 9 | 1 | 5.616 s | 12.82 | 34 / 38 |
| 8 | 0 | 5.108 s | 14.10 | — |
| 10 | 0 | 7.171 s | 10.04 | — |
| 10 | 1 | 7.588 s | 9.49 | 34 / 38 |
| 11 | 0 | 7.803 s | 9.23 | — |
| 11 | 1 | 7.694 s | 9.36 | 34 / 38 |
| 11 | 2 | 7.605 s | 9.47 | 42 / 58 |
| 11 | 3 | 7.807 s | 9.22 | 44 / 84 |

The example uses full target GPU offload with the first nine layers' expert
weights on CPU, ordinary decoding and the GPU projector. The eight- and
nine-layer settings were within 0.02 s on this short image request. All
runs used a 1,024-token context, a 256-token batch, eight CPU threads and an
image budget of 384 tokens. With external MTP, the draft runs on GPU. At
11 CPU expert layers and two proposals per step, sustained MTP decode reached
74.49–78.22 tokens/s across the three trials.

With the example's default 128-token budget, a separate run finished both
paragraphs in 105 output tokens and 5.492 s.

### Choosing a draft window for the revised MTP

Qwen updated the MTP weights in checkpoint shards 31–33 of 33.
If you use external MTP, refresh those three shards and re-export
`mtp-Q8_0.gguf` with `--mtp --outtype q8_0`. You can reuse your target,
PLE and projector. [Qwen commit `e45bb95` — Update MTP weights (1207)](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d)

On the newspaper prompt above, acceptance at two proposals per step rose
from 72.4% (42/58) in the earlier benchmark to 81.5% (44/54). At three
proposals it rose from 52.4% (44/84) to 81.0% (51/63). The revised-head
runs used vendor checkout `aa16847d7`, 11 CPU expert layers and greedy decoding.
Each row is one fresh process producing the same 72 output tokens.

| Draft tokens per step | Accepted / verified | Acceptance | Sustained decode (tokens/s) |
| ---: | ---: | ---: | ---: |
| 2 | 44 / 54 | 81.5% | 75.37 |
| 3 | 51 / 63 | 81.0% | 80.16 |
| 4 | 53 / 72 | 73.6% | 82.42 |

In Python, pass `draft_n_max=3` or `draft_n_max=4` to `SpecConfig`.
Four proposals gave the highest decode throughput
on this prompt even though a smaller fraction was accepted.

## CPU MoE placement for short text generation

On the same RTX 5090, the fastest tested text configuration reached **86.68
tokens/s** with `n_gpu_layers="all"`, `n_cpu_moe=10`,
`draft_n_gpu_layers="all"` and `moe_cache_size=0`. This keeps the expert
weights of the first ten target layers on CPU while requesting full GPU
offload for the target and external MTP draft. The image benchmark above
favored nine CPU expert layers with ordinary decoding for its first request.

| Target GPU layers | Target CPU expert layers (`n_cpu_moe`) | Draft GPU layers | Decode tokens/s | Mean time to first token | VRAM increase |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 0 | 1 | 23.56 | 1.46 s | 16.54 GiB |
| 31 | 0 | all | 49.18 | 0.65 s | 28.11 GiB |
| all | 16 | all | 60.50 | 0.83 s | 24.00 GiB |
| all | 12 | all | 77.65 | 0.62 s | 27.13 GiB |
| all | 11 | all | 83.47 | 0.56 s | 28.00 GiB |
| all | **10** | all | **86.68** | 0.52 s | 28.65 GiB |
| all | 9 | all | 69.07 | 0.50 s | 28.73 GiB |

**Keep the draft experts on GPU for this checkpoint.** With `n_cpu_moe=16`
on the target, setting `draft_cpu_moe=True` reduced throughput from 60.50
to 56.71 tokens/s. The external draft stores its expert tensors in `blk.40`.
`draft_n_cpu_moe=1` selects only `blk.0` and leaves those experts on GPU.

**Cache performance depends on how misses are handled.** With the same
16-layer target placement and GPU draft, a 3 GiB target expert cache
(`moe_cache_size=3 * 1024**3`) yielded **41.54, 71.30 and 72.77 tokens/s**
with `moe_cache_cpu_share` set to `0.0`, `0.5` and `1.0`, respectively.
Once the cache is full, this setting controls the fraction of misses computed
on CPU. At zero, every miss uploads expert weights to the GPU. Across the
tested placements and cache settings, the ten-layer configuration with the
cache disabled gave the highest throughput.

The text benchmark used the Q8_0 target, PLE table and MTP draft, a
1,024-token context, a 256-token batch and a target physical micro-batch of
128, which the draft inherited. MTP proposed one token per step. Each
configuration reported here ran two rounds of counting, Python code generation
and a Chinese explanation with greedy sampling. Each prompt generated
72 tokens. Decode throughput pools the tokens and elapsed time after the first
token across all six requests. VRAM increase is device memory usage after
warm-up minus usage before model loading.
