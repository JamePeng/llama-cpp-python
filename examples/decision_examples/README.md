# SystemOne decision examples

Run these commands from the repository root with your local GGUF paths.
The example detects the decision head from the model metadata.

```sh
python -m examples.decision_examples --model Laya-BF16.gguf --state "My invoice has two identical charges."
python -m examples.decision_examples --model OpenJev-Q4_K_M.gguf --mmproj mmproj-OpenJev-BF16.gguf --image parcel.jpg
python -m examples.decision_examples --model d1-omni-600M-BF16.gguf --mmproj mmproj-d1-omni-600M-BF16.gguf --audio recording.wav
python -m examples.decision_examples --model clef-omni.gguf --mmproj mmproj-clef-omni.gguf --image parcel.jpg --audio recording.wav
```

The adapter is selected by the GGUF's `<architecture>.decision.type` field.

| GGUF decision type | Input and scoring |
| --- | --- |
| `laya`, `lev`, `kev`, `nimble` | Text. Each adapter uses its model's mask, label or pointer head. |
| `nvidia-nemotron-decision` | Text or JSON. Reads option logits at a single trailing mask. See [Nemotron Decision](#nemotron-decision). |
| `granite-switch` | Text. The decision template activates Granite's built-in adapter. Ordinary text generation is also available. |
| `vllm-decision2` | Text. Each question has its own option spans. A choice needs at least two options. |
| `openjev`, `pplx-decider`, `vllm-d3`, `h2o-lightning`, `lfm2-d1` | Text and images. Use a matching projector for images. |
| `clef` | Scores all questions together. Media support depends on the projector and decoder. |
| `cloudflare-clef-omni` | Text, images and audio. All questions share one prompt. Images precede audio clips, with input order preserved within each kind. Video is unsupported. |
| `lfm2-d1-omni` | Text, images or one audio clip per request. |
| `lfm3-d1`, `lfm3-d1-omni` | Text, images and video frames. Up to 16 written questions share a prompt. The Omni projector also accepts audio and spoken instructions. |
| `openbmb-minicpm-ocr-jev` | OCR text in `state` and exactly two images in order, the original and the OCR rendering. Use one question, such as `{"match": {"type": "noul"}}`. |

Repeat `--image` for multiple views. In Python, pass a video as a base64
`data:video/…` URL in `files` with an LFM3 D1 projector and a video-enabled MTMD build.

Use `--questions questions.json` to supply your own questions. For example,
this schema asks for a department and a separate probability of escalation.

```json
{
  "department": {
    "type": "choice",
    "instructions": "Which team should handle the ticket?",
    "criteria": {"billing": "Charges and refunds", "support": "Technical problems"}
  },
  "escalate": {"type": "noul", "instructions": "Does the customer threaten to cancel?"}
}
```

The response contains one entry per question under `answers`. A `choice`
returns the selected key and probabilities. A `noul` returns the probability
that its instructions are true. For a `score`, pass an ordered list of
criteria to receive a numeric rating and its distribution. In Python, call
`llama.create_decision(state, questions)` on the loaded model. Pass base64
media data URLs in `files`, `images`, or `audio`.

`usage.input_tokens` counts all evaluated prompt variants. For example, Lev
scores a multi-option choice in both orders and Clef scores all questions in
one pass. Decisions always return `usage.output_tokens` equal to zero.

For Laya, both Clef heads, LFM2 D1 Omni and vLLM D3, size the physical batch for the
whole prompt including media. For LFM3 D1, size it for each packed set of
questions. The example's `--n-batch` sets both `n_batch` and `n_ubatch`.
Kev and Decision 2.0 can split the state prefix across batches. Their option
and question outputs must fit together in the final physical batch. Bespoke
Nimble v3 accepts up to 8,192 tokens per field prompt.

## Nemotron Decision

Use an NVIDIA Nemotron 3.5 Decision 8B GGUF with the `systemone` template and
decision labels. The following command uses the example's built-in questions.

```sh
python -m examples.decision_examples --model /path/to/model/nemotron-decision-8b.gguf --n-ctx 4096 --n-batch 4096 --state "I was charged twice. Please refund the duplicate."
```

In Python, `llm.create_decision(state, questions)` accepts text, structured JSON
or `None` as the state. Omit `files`, `images` and `audio`. A `messages` field
inside the state stays JSON. Each request accepts up to 512 named questions.
Each question requires `type` and `instructions`. Supply `criteria` for
`choice` and `score`, and omit it for `noul` to use both default descriptions.

- `choice` requires at least two nonempty option names.
- `score` requires at least two ordered levels. Both `choice` and `score` are
  limited by the number of label tokens stored in the GGUF.
- `noul` returns the probability of `true`. Use only `false` and `true` for
  optional descriptions. Missing descriptions use the model's defaults.

Each question is evaluated independently with the entire state. Its formatted
prompt must fit the training context, the per-sequence context, `n_batch` and
`n_ubatch`. The CLI sets both batch sizes with `--n-batch`.
