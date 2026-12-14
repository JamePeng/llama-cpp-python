"""Typed decision inference using the GGUF systemone template.

Adapters share text, image and audio preparation, encoder scores, label logits and pointers.
Input layout and answer semantics follow native server-decision.cpp.
"""

from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from itertools import chain, groupby, product
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Literal, Optional, TYPE_CHECKING, Tuple, Type, Union

import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment

from . import llama_cpp as lib
from .llama_types import CreateDecisionResponse, DecisionChoice, DecisionNoul, DecisionScore

if TYPE_CHECKING:
    from .llama import Llama
    from ._decision_runtime import DecisionRuntime


DecisionOperation = Literal["generation", "embedding", "speculative", "logits"]
_DecisionAnswer = Union[DecisionChoice, DecisionScore, DecisionNoul]


@dataclass(frozen=True)
class DecisionCapabilities:
    """Operations supported by an adapter's native output and input paths."""

    generation: bool = True
    embedding: bool = True
    speculative: bool = True
    images: bool = False
    audio: bool = False
    logits: bool = True
    video: bool = False

    def supports(self, operation: DecisionOperation) -> bool:
        return {
            "generation": self.generation,
            "embedding": self.embedding,
            "speculative": self.speculative,
            "logits": self.logits,
        }[operation]


class DecisionAdapter(ABC):
    """Model-specific context setup and systemone inference contract."""

    capabilities = DecisionCapabilities()

    def __init__(self, llama: Llama):
        # The GGUF template, label IDs and special tokens refer to the native vocabulary.
        self.llama = llama

    @classmethod
    def configure_context(cls, llama: Llama) -> None:
        """Adjust context parameters before the native context is created."""

    @abstractmethod
    def predict(self, state: Any, questions: Dict[str, Any], model: str,
                images: Optional[List[str]] = None, files: Optional[List[str]] = None,
                audio: Optional[List[str]] = None) -> CreateDecisionResponse:
        """Return typed answers using this model's input and output layout."""


@dataclass(frozen=True)
class DecisionModel:
    """GGUF decision type resolved once to a registered adapter."""

    type: str
    adapter_type: Optional[Type[DecisionAdapter]]

    def require_operation(self, operation: DecisionOperation) -> None:
        # An unregistered type has no verified capabilities. Preserve its
        # existing native APIs, but reject create_decision explicitly below.
        if self.adapter_type is not None and not self.adapter_type.capabilities.supports(operation):
            raise ValueError(
                f"Decision model '{self.type}' does not support {operation}. Use create_decision()"
            )

    def configure_context(self, llama: Llama) -> None:
        if self.adapter_type is not None:
            self.adapter_type.configure_context(llama)

    def create_adapter(self, llama: Llama) -> DecisionAdapter:
        if self.adapter_type is None:
            raise NotImplementedError(f"No decision adapter registered for '{self.type}'")
        return self.adapter_type(llama)


@dataclass
class _Question:
    id: str
    type: str
    instructions: Any
    options: List[Dict[str, Any]]


@dataclass(frozen=True)
class _PreparedPrompt:
    """One independent evaluation, with positions in the complete prompt.

    ``tail_start`` begins the suffix that must stay in the final physical
    batch: the entire encoder input for Laya, or the pointer outputs for Kev.
    ``None`` allows unrestricted causal chunking, as used by Lev.
    """

    tokens: List[int]
    markers: Tuple[int, ...] = ()
    tail_start: Optional[int] = None
    pool_spans: Tuple[int, ...] = ()
    span_types: Tuple[lib.llama_pool_span_type, ...] = ()
    label_groups: Tuple[Tuple[int, ...], ...] = ()
    attn_scopes: Tuple[int, ...] = ()
    label_positions: Tuple[int, ...] = ()


def _json_text(value: Any, ensure_ascii=False, indent=None, separators=None, sort_keys=False) -> str:
    # Native Jinja uses Python float repr and keeps object insertion order by default.
    indent = indent if isinstance(indent, int) and indent >= 0 else None
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent,
                      separators=separators, sort_keys=sort_keys, allow_nan=False)


def _validate_json(value: Any, depth: int = 0) -> None:
    if depth >= 128:
        raise ValueError("Decision JSON exceeds the maximum nesting depth of 128")
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings")
        for item in value.values():
            _validate_json(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _validate_json(item, depth + 1)
    elif value is not None and not isinstance(value, (str, bool, int, float)):
        raise ValueError("Input must contain JSON-compatible values")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Input must not contain non-finite numbers")


def _parse_questions(questions: Dict[str, Any], max_options: int = 255, *,
                     optional_instructions=False, spoken=False, h2o=False, max_score_levels=10) -> List[_Question]:
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a non-empty object")
    _validate_json(questions)
    result = []
    # Native common_json preserves the request's object order.
    for id, question in questions.items():
        prefix = f"questions.{id}: "
        if not isinstance(question, dict):
            raise ValueError(prefix + "must be an object")
        instructions = question.get("instructions", "" if h2o else None)
        if instructions is None and not optional_instructions:
            raise ValueError(prefix + "instructions must be provided")
        if not spoken and isinstance(instructions, dict) and instructions.get("type") == "input_audio":
            raise ValueError(prefix + "spoken instructions require an lfm3-d1-omni model")
        kind = question.get("type", "choice" if h2o else None)
        criteria = question.get("criteria")
        if kind == "choice":
            if not isinstance(criteria, dict) or not criteria:
                raise ValueError(prefix + "criteria must be a non-empty object")
            options = [{"key": key, "description": desc}
                       for key, desc in criteria.items()]
        elif kind == "score":
            low, high = (1, max_options) if h2o else (2, max_score_levels)
            if not isinstance(criteria, list) or not low <= len(criteria) <= high:
                raise ValueError(prefix + f"criteria must contain {low} to {high} levels")
            options = [{"key": str(i), "description": desc}
                       for i, desc in enumerate(criteria)]
        elif kind == "noul":
            if criteria is not None and not isinstance(criteria, dict):
                raise ValueError(prefix + "criteria must be an object")
            options = [{"key": key, "description": (criteria or {}).get(key)}
                       for key in ("false", "true")]
        else:
            raise ValueError(prefix + "type must be choice, score or noul")
        if len(options) > max_options:
            raise ValueError(prefix + f"this model supports at most {max_options} options")
        result.append(_Question(id, kind, instructions, options))
    return result


def _sort_json(value: Any) -> Any:
    """Lev was trained with recursively sorted JSON object keys."""
    if isinstance(value, dict):
        return {key: _sort_json(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sort_json(item) for item in value]
    return value


class TemplateDecisionAdapter(DecisionAdapter):
    """Shared request preparation, batch execution and typed answer formatting.

    Adapters provide prepared variants and copy their scores from the final
    batch. They may override answer formatting when variants need combining.
    """

    capabilities = DecisionCapabilities(generation=False, speculative=False)
    max_options = 255
    output_embeddings = False
    allow_null_state = False
    noul_true_first = False
    choice_sorted = False
    optional_instructions = False
    spoken_instructions = False
    message_video_urls = False
    media_options: Optional[Dict[str, bool]] = None
    h2o_schema = False
    noul_aliases = False
    entropy_confidence = False
    median_score = False
    trim_template_blocks = False

    def __init__(self, llama: Llama):
        super().__init__(llama)
        metadata = llama.metadata
        self.prefix = metadata.get("general.architecture", "") + ".decision."
        self.model_type = metadata.get(self.prefix + "type", "decision model")
        source = metadata.get("tokenizer.chat_template.systemone")
        if not source:
            raise ValueError("Decision model has no systemone template")
        self.temperatures = {}
        temperature_prefix = self.prefix + "temperature."
        for key, value in metadata.items():
            if key.startswith(temperature_prefix):
                temperature = float(value)
                if not math.isfinite(temperature) or temperature <= 0:
                    raise ValueError(f"Invalid decision temperature: {key}")
                self.temperatures[key[len(temperature_prefix):]] = temperature
        self.score_bias: Dict[int, List[float]] = {}
        bias_prefix = self.prefix + "score_bias."
        for key, value in metadata.items():
            if not key.startswith(bias_prefix):
                continue
            levels, _, index = key[len(bias_prefix):].partition(".")
            if not levels.isdecimal() or not index.isdecimal():
                raise ValueError(f"Invalid decision score bias: {key}")
            count, level = int(levels), int(index)
            bias = float(value)
            if not 2 <= count <= 255 or not 0 <= level < count or not math.isfinite(bias):
                raise ValueError(f"Invalid decision score bias: {key}")
            self.score_bias.setdefault(count, [0.0] * count)[level] = bias
        environment = ImmutableSandboxedEnvironment(
            autoescape=False, keep_trailing_newline=True,
            trim_blocks=self.trim_template_blocks, lstrip_blocks=self.trim_template_blocks,
        )
        environment.filters["tojson"] = _json_text
        self.template = environment.from_string(source)
        self.runtime: Optional[DecisionRuntime] = None

    def parse_questions(self, questions: Dict[str, Any]) -> List[_Question]:
        parsed = _parse_questions(questions, max_options=self.max_options,
                                  optional_instructions=self.optional_instructions,
                                  spoken=self.spoken_instructions, h2o=self.h2o_schema)
        for question in parsed:
            if self.noul_aliases and question.type == "noul":
                criteria = questions[question.id].get("criteria") or {}
                for option in question.options:
                    if option["key"] not in criteria:
                        option["description"] = criteria.get("yes" if option["key"] == "true" else "no")
            if question.type == "noul" and self.noul_true_first:
                question.options.reverse()
            elif question.type == "choice" and self.choice_sorted:
                question.options.sort(key=lambda option: option["key"])
        return parsed

    def render(self, *, spoken=False, **inputs) -> str:
        inputs["images"] = []
        if self.runtime.media_count:
            inputs = _replace_text(inputs, self.runtime.marker, " ")
            inputs["images"] = [self.runtime.marker] * (self.runtime.media_count - int(spoken))
            if spoken:
                inputs["instructions"] = self.runtime.marker
        return self.template.render(**inputs)

    def tokenize(self, text: str) -> _PreparedPrompt:
        return _PreparedPrompt(self.runtime.tokenize(text))

    def prepare_request(self, state: Any, questions: List[_Question]):
        return self.prepare_independent(state, questions)

    def prepare_independent(self, state, questions):
        return [([q], self.prepare(state, q, questions)) for q in questions]

    def format_answers(self, questions: List[_Question], variants: List[List[float]]) -> Dict[str, _DecisionAnswer]:
        if len(questions) == 1:
            question, = questions
            return {question.id: self.format_answer(question, variants)}
        scores, = variants
        answers, offset = {}, 0
        for question in questions:
            end = offset + len(question.options)
            answers[question.id] = self.format_answer(question, [scores[offset:end]])
            offset = end
        return answers

    @abstractmethod
    def prepare(self, state: Any, question: _Question,
                questions: List[_Question]) -> List[_PreparedPrompt]:
        """Build variants for one question, with access to the full request schema."""

    @abstractmethod
    def read_scores(self, question: _Question, prompt: _PreparedPrompt) -> List[float]:
        """Copy scores before the next decode invalidates context outputs."""

    def batch_capacity(self) -> int:
        return self.llama._ctx.n_batch()

    def _validate_prompt(self, question: _Question, prompt: _PreparedPrompt, capacity: int) -> None:
        n = len(prompt.tokens)
        prefix = f"questions.{question.id}: "
        if not n:
            raise ValueError(prefix + "decision prompt must not be empty")
        if prompt.span_types:
            # Joint heads assign one span per question and per option.
            limit = self.llama.n_spans_max()
            if len(prompt.span_types) > limit:
                raise ValueError(prefix + f"{len(prompt.span_types)} decision spans exceed n_spans_max={limit}. "
                                 "Reduce the number of questions or options per prompt.")
        if prompt.tail_start is not None:
            if not 0 <= prompt.tail_start < n:
                raise ValueError(prefix + "invalid decision output boundary")
            if n - prompt.tail_start > capacity:
                raise ValueError(prefix + f"{self.model_type} requires its output suffix to fit "
                                 f"in one batch ({capacity} tokens)")
        context_size = self.llama.n_ctx_seq()
        if n > context_size:
            raise ValueError(prefix + f"prompt has {n} tokens and exceeds n_ctx_seq ({context_size})")

    def predict(self, state: Any, questions: Dict[str, Any], model: str,
                images: Optional[List[str]] = None, files: Optional[List[str]] = None,
                audio: Optional[List[str]] = None) -> CreateDecisionResponse:
        from ._decision_runtime import extract_media

        if state is None and not self.allow_null_state:
            raise ValueError("state must be provided")
        _validate_json(state)
        parsed = self.parse_questions(questions)
        state, media = extract_media(state, images, files, audio=audio, video_urls=self.message_video_urls)
        return self.predict_questions(state, parsed, media, model)

    def predict_questions(self, state, parsed, media, model, *, prepare=None):
        from ._decision_runtime import DecisionRuntime

        if media and not self.capabilities.images:
            raise NotImplementedError(f"{self.model_type} does not support images or audio")
        spoken = any(_is_spoken(q.instructions) for q in parsed)
        with DecisionRuntime(self.llama, media, self.output_embeddings, video=self.capabilities.video,
                             media_options=self.media_options, spoken=spoken) as runtime:
            self.runtime = runtime
            try:
                prepared = (prepare or self.prepare_request)(state, parsed)
                if not self.capabilities.audio and runtime.is_audio:
                    raise ValueError(f"{self.model_type} does not support audio input")
                return self._predict_prepared(prepared, model)
            finally:
                self.runtime = None

    def _predict_prepared(self, prepared, model: str) -> CreateDecisionResponse:
        capacity = self.batch_capacity()
        for questions, variants in prepared:
            if not variants:
                raise ValueError(f"questions.{questions[0].id}: no decision prompt variants")
            for prompt in variants:
                self._validate_prompt(questions[0], prompt, capacity)

        answers: Dict[str, _DecisionAnswer] = {}
        total_tokens = 0
        for questions, variants in prepared:
            scores = []
            for prompt in variants:
                self.runtime.evaluate(prompt.tokens, pool_spans=prompt.pool_spans, span_types=prompt.span_types,
                                      tail_start=prompt.tail_start,
                                      attn_scopes=prompt.attn_scopes, output_positions=prompt.label_positions)
                scores.append(self.read_scores(questions[0], prompt))
                total_tokens += len(prompt.tokens)
            answers.update(self.format_answers(questions, scores))
        return {"model": model, "answers": answers,
                "usage": {"input_tokens": total_tokens, "output_tokens": 0}}

    def format_answer(self, question: _Question, variants: List[List[float]]) -> _DecisionAnswer:
        if len(variants) != 1:
            raise RuntimeError("Expected one decision output variant")
        return self.format_probabilities(question, self.probabilities(question, variants[0]))

    def temperature_bucket(self, n: int) -> str:
        return "2" if n <= 2 else "3_5" if n <= 5 else "6_10" if n <= 10 else "11"

    def probabilities(self, question: _Question, scores: List[float]) -> List[float]:
        if not scores or any(math.isnan(s) or s == math.inf for s in scores) or max(scores) == -math.inf:
            raise RuntimeError("Invalid decision model scores")
        bias = self.score_bias.get(len(scores)) if question.type == "score" else None
        if bias:
            scores = [value + offset for value, offset in zip(scores, bias)]
        temperature = self.temperature(question)
        maximum = max(scores)
        weights = [math.exp((score - maximum) / temperature) for score in scores]
        total = sum(weights)
        return [weight / total for weight in weights]

    def temperature(self, question: _Question) -> float:
        # Native calibration counts the media belonging to the state. A spoken
        # question adds its own clip to the prompt after those files.
        if self.runtime.media_count > int(_is_spoken(question.instructions)) and "image" in self.temperatures:
            return self.temperatures["image"]
        bucket = self.temperature_bucket(len(question.options))
        return self.temperatures.get(question.type + "." + bucket,
                                     self.temperatures.get(question.type, 1.0))

    def format_probabilities(self, question: _Question, probs: List[float]) -> _DecisionAnswer:
        n = len(question.options)
        if len(probs) != n:
            raise RuntimeError("Decision output does not match the number of options")
        probabilities = {option["key"]: prob for option, prob in zip(question.options, probs)}
        if question.type == "noul":
            return {"type": "noul", "noul": probabilities["true"]}
        best = max(range(n), key=probs.__getitem__)
        if self.entropy_confidence:
            entropy = -sum(p * math.log(p) for p in probs if p > 0)
            confidence = max(0.0, min(1.0, 1 - entropy / math.log(n))) if n > 1 else 1.0
        elif self.median_score:
            confidence = probs[best]
        elif question.type == "choice":
            confidence = max(0.0, (probs[best] - 1 / n) / (1 - 1 / n)) if n > 1 else 1.0
        else:
            distance = sum(prob * abs(i - best) for i, prob in enumerate(probs))
            uniform_distance = sum(abs(i - (n - 1) / 2) / n for i in range(n))
            confidence = max(0.0, 1 - distance / uniform_distance) if n > 1 else 1.0
        if question.type == "choice":
            return {"type": "choice", "choice": question.options[best]["key"],
                    "probabilities": probabilities, "confidence": confidence}
        score = sum(i * prob for i, prob in enumerate(probs))
        if self.median_score:
            score = float(np.searchsorted(np.cumsum(probs), 0.5))
        legend = {option["key"]: option["description"] for option in question.options}
        if self.entropy_confidence:
            legend = {key: val if isinstance(val, str) else _json_text(val, sort_keys=True, separators=(",", ":"))
                      for key, val in legend.items()}
        return {
            "type": "score",
            "score": score,
            "probabilities": probabilities,
            "legend": legend,
            "confidence": confidence,
        }


class EmbeddingDecisionAdapter(TemplateDecisionAdapter):
    """Configure heads that expose token scores/projections as embeddings."""

    capabilities = DecisionCapabilities(generation=False, embedding=False, speculative=False, logits=False)
    output_embeddings = True

    def batch_capacity(self) -> int:
        return min(super().batch_capacity(), self.llama._ctx.n_ubatch())

    @classmethod
    def configure_context(cls, llama: Llama) -> None:
        # This head returns per-token scores through unpooled embeddings.
        llama.context_params.embeddings = True
        llama.context_params.pooling_type = lib.LLAMA_POOLING_TYPE_NONE
        llama.n_batch = min(llama.n_batch, llama.context_params.n_ubatch)
        llama.context_params.n_batch = llama.n_batch
        llama.n_outputs_max = llama.n_batch
        llama.n_outputs_max_per_seq = 1
        llama.context_params.n_outputs_max = llama.n_outputs_max
        llama.context_params.n_outputs_max_per_seq = llama.n_outputs_max_per_seq


class MaskDecisionAdapter(EmbeddingDecisionAdapter):
    """Read the question type's column at each option's mask token."""

    def __init__(self, llama: Llama):
        super().__init__(llama)
        self.marker = lib.llama_vocab_mask(llama._model.vocab)
        if self.marker == lib.LLAMA_TOKEN_NULL or llama.n_embd_out() != 3:
            raise ValueError(f"{self.model_type} requires a mask token and three score columns")

    def read_scores(self, question: _Question, prompt: _PreparedPrompt) -> List[float]:
        column = {"choice": 0, "score": 1, "noul": 2}[question.type]
        return [float(self.runtime.embedding(marker)[column]) for marker in prompt.markers]


class LayaDecisionAdapter(MaskDecisionAdapter):
    """Prepare independent Laya questions and read their encoder scores."""

    def __init__(self, llama: Llama):
        super().__init__(llama)
        self.max_head_tokens = int(llama.metadata.get(self.prefix + "max_head_tokens", "0"))
        if self.max_head_tokens <= 0:
            raise ValueError("Decision model has no valid max_head_tokens")
        self.sep = lib.llama_vocab_sep(llama._model.vocab)
        if self.sep == lib.LLAMA_TOKEN_NULL:
            raise ValueError("Laya requires a separator token")
        self.marker_text = llama._model.token_to_piece(self.marker, special=True).decode("utf-8")

    def prepare_request(self, state, questions):
        return self.prepare_independent(_replace_text(state, self.marker_text, " "), questions)

    def prepare(self, state: Any, question: _Question,
                questions: List[_Question]) -> List[_PreparedPrompt]:
        inp = _replace_text({"instructions": question.instructions,
                             "options": question.options, "id": question.id,
                             "type": question.type, "images": []}, self.marker_text, " ")
        prompt = self.template.render(state=state, **inp)
        tokens = self.llama._model.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
        markers = [i for i, token in enumerate(tokens) if token == self.marker]
        if (len(markers) != len(question.options) or markers[0] < 2
                or tokens[markers[0] - 1] != self.sep or tokens[-1] != self.sep):
            raise ValueError("Unexpected layout of the Laya decision prompt")
        head_end = markers[0] - 1
        try:
            opts_end = tokens.index(self.sep, markers[-1])
        except ValueError as exc:
            raise ValueError("Unexpected layout of the Laya options") from exc
        if opts_end + 1 >= len(tokens):
            raise ValueError("Unexpected layout of the Laya state")
        options = [tokens[start:(markers[i + 1] if i + 1 < len(markers) else opts_end)][:49]
                   for i, start in enumerate(markers)]
        n_options_tokens = sum(map(len, options))
        if n_options_tokens + 16 > self.max_head_tokens:
            maximum = max(4, (self.max_head_tokens - min(self.max_head_tokens, 16)) // len(options))
            options = [option[:maximum] for option in options]
            n_options_tokens = sum(map(len, options))
        n_question_max = max(8, self.max_head_tokens - min(self.max_head_tokens, n_options_tokens))
        out = [tokens[0]] + tokens[1:min(head_end, 1 + n_question_max)] + [self.sep]
        output_markers = []
        for option in options:
            output_markers.append(len(out))
            out.extend(option)
        out.extend(tokens[opts_end:])
        return [_PreparedPrompt(out, tuple(output_markers), tail_start=0)]

class LabelLogitDecisionAdapter(TemplateDecisionAdapter):
    """Read single-token A..Z/AA..ZZ candidate codes from final-token logits."""

    min_labels = 2

    def label_codes(self) -> List[str]:
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        return list(letters) + ["".join(pair) for pair in product(letters, repeat=2)]

    def __init__(self, llama: Llama):
        super().__init__(llama)
        self.labels = []
        self.label_texts = []
        self.load_labels(llama)
        self.max_options = len(self.labels)
        if len(self.labels) < self.min_labels:
            raise ValueError(f"{self.model_type} requires at least {self.min_labels} single-token label codes")

    def load_labels(self, llama):
        for code in self.label_codes():
            tokens = llama._model.tokenize(code.encode("utf-8"), add_bos=False, special=False)
            if len(tokens) == 1:
                self.labels.append(tokens[0])
                self.label_texts.append(code)
                if len(self.labels) == 255:
                    break

    def load_gguf_labels(self, llama):
        """Read the model's ordered, distinct single-token option codes."""
        while True:
            raw = lib.llama_model_decision_label(llama._model.model, len(self.labels))
            if raw is None:
                break
            ids = llama._model.tokenize(raw, add_bos=False, special=False)
            if len(ids) != 1 or ids[0] in self.labels:
                raise ValueError(f"Invalid or duplicate {self.model_type} decision label {raw!r}")
            self.labels.append(ids[0])
            self.label_texts.append(raw.decode("utf-8"))

    def labeled_options(self, options: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [dict(option, label=self.label_texts[i]) for i, option in enumerate(options)]

    def n_outputs(self, question: _Question) -> int:
        return len(question.options)

    def read_scores(self, question: _Question, prompt: _PreparedPrompt) -> List[float]:
        return self.runtime.logits(-1, self.labels[:self.n_outputs(question)])

    def prepare(self, state, question, questions):
        return [self.tokenize(self.render(state=state, id=question.id, type=question.type,
                                         instructions=question.instructions,
                                         options=self.labeled_options(question.options)))]


class OpenJevDecisionAdapter(LabelLogitDecisionAdapter):
    """One A..Z/a..z label per option, with yes preceding no."""

    capabilities = replace(TemplateDecisionAdapter.capabilities, images=True)
    noul_true_first = True
    min_labels = 52

    def label_codes(self) -> List[str]:
        return list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")

    def prepare(self, state: Any, question: _Question,
                questions: List[_Question]) -> List[_PreparedPrompt]:
        return [self.tokenize(self.render(state=state, id=question.id, type=question.type,
                                         instructions=question.instructions, options=question.options))]


class D1DecisionAdapter(TemplateDecisionAdapter):
    """LFM2 d1 takes the maximum synonymous-label logit before option softmax."""

    capabilities = replace(TemplateDecisionAdapter.capabilities, images=True)
    allow_null_state = True
    noul_true_first = True

    def __init__(self, llama: Llama):
        super().__init__(llama)
        self._label_tokens: Dict[str, Optional[int]] = {}

    def labels(self, question: _Question):
        def single(forms):
            result = []
            for form in forms:
                if form not in self._label_tokens:
                    tokens = self.llama._model.tokenize(form.encode("utf-8"), add_bos=False, special=False)
                    self._label_tokens[form] = tokens[0] if len(tokens) == 1 else None
                token = self._label_tokens[form]
                if token is not None and token not in result:
                    result.append(token)
            return result

        texts, groups = [], []
        if question.type != "choice":
            for option in question.options:
                key = option["key"]
                forms = [key] if question.type == "score" else (
                    ["yes", "Yes", "YES"] if key == "true" else ["no", "No", "NO"])
                group = single(forms)
                if not group:
                    raise ValueError(f"No single-token decision label for {key}")
                texts.append(key)
                groups.append(tuple(group))
            return texts, tuple(groups)

        keys = [option["key"] for option in question.options]
        is_letters = all(len(key) == 1 and key.isascii() and key.isalpha() for key in keys)
        codes = keys if is_letters else self.choice_codes(len(keys))
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        fallback = chain(letters, (f"{i:02d}" for i in range(100)), letters.lower(),
                         (f"#{i}" for i in range(200)), map("".join, product(letters, repeat=2)))
        used = set()
        for preferred in codes:
            for code in chain((preferred,), fallback):
                group = single([code])
                if group and group[0] not in used:
                    used.add(group[0])
                    texts.append(code)
                    groups.append(tuple(single([code, " " + code])))
                    break
            else:
                raise ValueError("No unused single-token decision labels remain")
        return texts, tuple(groups)

    def choice_codes(self, count):
        return [chr(65 + i) if count <= 26 else f"{i:02d}" for i in range(count)]

    def prepare(self, state: Any, question: _Question,
                questions: List[_Question]) -> List[_PreparedPrompt]:
        text, groups = self.question_prompt(state, question)
        return [replace(self.tokenize(text), label_groups=groups)]

    def question_prompt(self, state, question):
        texts, groups = self.labels(question)
        options = [dict(option, label=label) for option, label in zip(question.options, texts)]
        return self.render(state=state, id=question.id, type=question.type,
                           instructions=question.instructions, options=options), groups

    def read_scores(self, question: _Question, prompt: _PreparedPrompt) -> List[float]:
        return self.label_scores(-1, prompt.label_groups)

    def label_scores(self, position, groups):
        """Read one output row and take the strongest label for each option."""
        labels = [label for group in groups for label in group]
        logits = iter(self.runtime.logits(position, labels))
        return [max(next(logits) for _ in group) for group in groups]


class JointDecisionAdapter(EmbeddingDecisionAdapter):
    """Read one native option score per explicitly marked option span."""

    def prepare(self, state: Any, question: _Question,
                questions: List[_Question]) -> List[_PreparedPrompt]:
        prefix = "<<clef:"
        sep, mark_q, mark_o = (prefix + name + ">>" for name in ("sep", "question", "option"))
        inputs = _sort_json({"state": state, "questions": [
            {"id": q.id, "type": q.type, "instructions": q.instructions, "options": q.options}
            for q in questions]})
        inputs = _replace_text(inputs, prefix, "<<clef ")
        pieces = self.render(**inputs, sep=sep, mark_question=mark_q, mark_option=mark_o).split(sep)
        prompt_tokens = []
        if self.runtime.media_count:
            head = ""
            while pieces and self.runtime.marker not in head:
                head += pieces.pop(0)
            if self.runtime.marker not in head or prefix in head:
                raise ValueError("Unexpected joint decision image prefix")
            prompt_tokens = self.runtime.tokenize(head)
        pool_spans = [0] * len(prompt_tokens)
        span_types = []
        question_index = 0
        role = lib.llama_pool_span_type
        types = {
            "noul": role.LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL,
            "choice": role.LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE,
            "score": role.LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE,
        }
        for piece in pieces:
            span_type = role.LLAMA_POOL_SPAN_TYPE_DEFAULT
            if piece.startswith(mark_q):
                piece = piece[len(mark_q):]
                if question_index >= len(questions):
                    raise ValueError("Unexpected joint decision question layout")
                span_type = types[questions[question_index].type]
                question_index += 1
            elif piece.startswith(mark_o):
                piece = piece[len(mark_o):]
                span_type = role.LLAMA_POOL_SPAN_TYPE_DECISION_OPTION
            tokens = self.runtime.tokenize_piece(piece.encode("utf-8"))
            if span_type and not tokens:
                raise ValueError("Decision question instructions and options must not be empty")
            prompt_tokens.extend(tokens)
            span_id = 0
            if span_type:
                span_types.append(span_type)
                span_id = len(span_types)
            pool_spans.extend([span_id] * len(tokens))
        n_options = span_types.count(role.LLAMA_POOL_SPAN_TYPE_DECISION_OPTION)
        if question_index != len(questions) or n_options != sum(len(q.options) for q in questions):
            raise ValueError("Unexpected joint decision layout")
        return [_PreparedPrompt(prompt_tokens, pool_spans=tuple(pool_spans),
                                span_types=tuple(span_types), tail_start=0)]

    def read_scores(self, question: _Question, prompt: _PreparedPrompt) -> List[float]:
        option = lib.llama_pool_span_type.LLAMA_POOL_SPAN_TYPE_DECISION_OPTION
        return [self.runtime.option_score(span_id) for span_id, role in enumerate(prompt.span_types, 1)
                if role == option]


class ClefDecisionAdapter(JointDecisionAdapter):
    capabilities = replace(EmbeddingDecisionAdapter.capabilities, images=True, audio=True, video=True)
    noul_true_first = True
    choice_sorted = True

    def prepare_request(self, state, questions):
        self.runtime.order_joint_media()
        return [(questions, self.prepare(state, questions[0], questions))]


class ClefOmniDecisionAdapter(ClefDecisionAdapter):
    capabilities = replace(ClefDecisionAdapter.capabilities, video=False)


class Decision2Adapter(JointDecisionAdapter):
    """Decision 2.0 uses one endpoint head per question with a shared causal prefix."""

    entropy_confidence = True

    def parse_questions(self, questions):
        parsed = super().parse_questions(questions)
        payload = (str, list, dict)
        for q in parsed:
            if not isinstance(q.instructions, payload) or q.instructions == "":
                raise ValueError(f"questions.{q.id}: expected non-empty instructions")
            criteria = questions[q.id].get("criteria")
            if q.type == "choice":
                if len(criteria) < 2 or any(not k or (v is not None and not isinstance(v, payload))
                                            for k, v in criteria.items()):
                    raise ValueError(f"questions.{q.id}: expected at least two named options with valid descriptions")
            elif q.type == "score":
                if any(not isinstance(v, payload) for v in criteria):
                    raise ValueError(f"questions.{q.id}: invalid score level description")
            elif criteria is not None:
                if any(k not in ("true", "false") or not isinstance(v, payload) for k, v in criteria.items()):
                    raise ValueError(f"questions.{q.id}: invalid noul criteria")
                if len(criteria) == 2 and next(iter(criteria)) == "true":
                    q.options.reverse()
        return parsed

    def prepare_request(self, state, questions):
        if not isinstance(state, (str, list, dict)):
            raise ValueError("Decision 2.0 state must be text, an object or an array")
        return [([q], self.prepare(state, q, [q])) for q in questions]

    def prepare(self, state, question, questions):
        prompt, = super().prepare(state, question, questions)
        first = next(i for i, span in enumerate(prompt.pool_spans) if span)
        return [replace(prompt, tail_start=first)]


class GraniteSwitchAdapter(LabelLogitDecisionAdapter):
    """The GGUF template activates Granite's built-in decision adapter."""

    capabilities = DecisionCapabilities()
    noul_true_first = True


class PplxDeciderAdapter(LabelLogitDecisionAdapter):
    capabilities = replace(TemplateDecisionAdapter.capabilities, images=True)


class VllmD3Adapter(PplxDeciderAdapter):
    optional_instructions = True
    allow_null_state = True
    entropy_confidence = True


class MiniCPMOcrJevAdapter(EmbeddingDecisionAdapter):
    """Compare the original and OCR-rendered images using pooled binary class scores."""

    capabilities = replace(EmbeddingDecisionAdapter.capabilities, images=True)
    optional_instructions = True
    choice_sorted = True
    max_options = 2

    @classmethod
    def configure_context(cls, llama):
        super().configure_context(llama)
        llama.context_params.pooling_type = lib.LLAMA_POOLING_TYPE_UNSPECIFIED

    def __init__(self, llama):
        super().__init__(llama)
        if llama._model.n_cls_out() != 2 or llama.n_embd_out() != 2:
            raise ValueError("MiniCPM-OCR-Jev requires two classifier labels and two output scores")

    def parse_questions(self, questions):
        parsed = super().parse_questions(questions)
        if len(parsed) != 1:
            raise ValueError("MiniCPM-OCR-Jev answers exactly one question")
        q, = parsed
        criteria = questions[q.id].get("criteria")
        if q.instructions is not None or not (
                (q.type == "noul" and criteria is None) or
                (q.type == "choice" and criteria == {"0": None, "1": None})):
            raise ValueError('Expected a fixed OCR noul question or choice with {"0": null, "1": null}')
        return parsed

    def predict_questions(self, state, parsed, media, model):
        if not isinstance(state, str) or len(media) != 2:
            raise ValueError("MiniCPM-OCR-Jev requires OCR text and exactly two images, original then rendered")
        return super().predict_questions(state, parsed, media, model)

    def prepare(self, state, question, questions):
        return [self.tokenize(self.render(state=_escape_control_tokens(state), id=question.id,
                                         type=question.type, instructions=None, options=question.options))]

    def read_scores(self, question, prompt):
        return self.runtime.pooled_scores()


def _special_spellings(model, attrs, min_length):
    vocab = model._model
    spellings = [vocab.token_get_text(i) for i in range(model.n_vocab()) if vocab.token_get_attr(i) & attrs]
    spellings = [s for s in spellings if len(s) >= min_length]
    return re.compile("|".join(map(re.escape, sorted(spellings, key=len, reverse=True)))) if spellings else None


class H2OLightningAdapter(LabelLogitDecisionAdapter):
    """Score the GGUF's explicit labels after the answer prefill."""

    min_labels = 1
    capabilities = PplxDeciderAdapter.capabilities
    optional_instructions = True
    h2o_schema = True
    noul_aliases = True
    noul_true_first = True

    def load_labels(self, llama):
        self.load_gguf_labels(llama)
        self.specials = _special_spellings(llama, lib.LLAMA_TOKEN_ATTR_CONTROL | lib.LLAMA_TOKEN_ATTR_USER_DEFINED, 1)

    def quote(self, text):
        if self.specials is None:
            return text
        return self.specials.sub(lambda m: m[0].replace("<", r"\u003c").replace(">", r"\u003e"), text)

    def prepare_request(self, state, questions):
        text = state if isinstance(state, str) else _json_text(state, separators=(",", ":"))
        if len(text.encode("utf-8")) > 32000:
            vocab = self.llama._model
            tokens = vocab.tokenize(text.encode("utf-8"), add_bos=False, special=True)
            if len(tokens) > 32000:
                def decode(part):
                    return b"".join(vocab.token_to_piece(t, special=True) for t in part).decode("utf-8", "replace")
                text = decode(tokens[:16000]) + "\n...\n" + decode(tokens[-16000:])
        return super().prepare_request(self.quote(text), questions)

    def prepare(self, state, question, questions):
        instructions = question.instructions
        if not isinstance(instructions, str):
            instructions = _json_text(instructions, indent=1, ensure_ascii=True)
        options = self.labeled_options(question.options)
        for i, opt in enumerate(options):
            opt["key"] = self.quote(opt["key"])
            desc = opt["description"]
            if desc is not None or question.type == "score":
                opt["description"] = self.quote(desc if isinstance(desc, str) else _json_text(desc))
            if i == len(options) - 1:
                text = opt["description"]
                if text is None and question.type == "choice":
                    text = opt["key"]
                if text is not None and text.rstrip() != text:
                    opt["description"] = text.rstrip() or " "
        return [self.tokenize(self.render(type=question.type, state=state, options=options,
                                         instructions=self.quote(instructions.lstrip())))]


class NemotronDecisionAdapter(LabelLogitDecisionAdapter):
    """Score each JSON question at the final mask of a bidirectional prompt."""

    # Match the native Jinja lexer for multiline decision_part branches.
    trim_template_blocks = True

    @classmethod
    def configure_context(cls, llama):
        """Keep the complete question visible to the mask."""
        llama.context_params.attention_type = lib.llama_attention_type.LLAMA_ATTENTION_TYPE_NON_CAUSAL

    def load_labels(self, llama):
        """Resolve the GGUF labels, mask and optional state separator."""
        self.load_gguf_labels(llama)
        self.marker = llama._model.token_mask()
        if self.marker == lib.LLAMA_TOKEN_NULL:
            raise ValueError("Nemotron Decision requires a mask token")
        sep = llama.metadata.get(self.prefix + "state_end_token_id")
        self.state_end = None if sep in (None, "") else int(sep)
        if self.state_end is not None and (self.state_end == self.marker or
                                           not 0 <= self.state_end < llama._model.n_vocab()):
            raise ValueError("Invalid Nemotron decision state-end token")
        self.max_input_tokens = llama._model.n_ctx_train()

    def predict(self, state, questions, model, images=None, files=None, audio=None):
        """Keep arbitrary JSON state intact, including objects that resemble media parts."""
        if any(value is not None for value in (images, files, audio)):
            raise NotImplementedError("Nemotron Decision accepts text and JSON only")
        _validate_json(state)
        return self.predict_questions(state, self.parse_questions(questions), [], model)

    def parse_questions(self, questions):
        """Validate the Nemotron schema and fill omitted false/true descriptions."""
        if isinstance(questions, dict) and len(questions) > 512:
            raise ValueError("Nemotron Decision supports at most 512 questions")
        # An input_audio-shaped object is literal JSON here, never a spoken request.
        parsed = _parse_questions(questions, self.max_options, optional_instructions=True,
                                  spoken=True, max_score_levels=self.max_options)
        defaults = {"false": "No, the condition does not hold.", "true": "Yes, the condition holds."}
        for q in parsed:
            raw = questions[q.id]
            if not q.id or "instructions" not in raw:
                raise ValueError("A question name and instructions are required")
            if raw.keys() - {"type", "instructions", "criteria"}:
                raise ValueError(f"questions.{q.id}: unsupported question field")
            if q.type == "choice" and (len(q.options) < 2 or any(not opt["key"] for opt in q.options)):
                raise ValueError(f"questions.{q.id}: expected at least two named options")
            if q.type == "noul":
                criteria = raw.get("criteria") or {}
                if criteria.keys() - defaults.keys():
                    raise ValueError(f"questions.{q.id}: noul criteria may only describe false and true")
                for opt in q.options:
                    if opt["key"] not in criteria:
                        opt["description"] = defaults[opt["key"]]
        return parsed

    def _part_tokens(self, part, content):
        """Preserve template tokens while encoding user-supplied control spellings as text."""
        content = content.replace("\U000f0000", "").replace("\U000f0001", "")
        rendered = self.template.render(decision_part=part, decision_content=content,
                                        messages=[], bos_token="", eos_token="", enable_thinking=True)
        before, payload, after = rendered.partition(content)
        if not payload:
            raise ValueError(f"Nemotron systemone template omitted the {part} content")
        model = self.llama._model
        tokens = list(self.runtime.tokenize_piece(before.encode("utf-8"))) if before else []
        for token in self.runtime.tokenize_piece(payload.encode("utf-8")):
            if model.token_get_attr(token) & (lib.LLAMA_TOKEN_ATTR_CONTROL | lib.LLAMA_TOKEN_ATTR_UNKNOWN):
                spelling = model.token_get_text(token).encode("utf-8")
                tokens.extend(model.tokenize(spelling, add_bos=False, special=False))
            else:
                tokens.append(token)
        if after:
            tokens.extend(self.runtime.tokenize_piece(after.encode("utf-8")))
        return tokens

    def batch_capacity(self):
        """A non-causal prompt must fit in one physical batch."""
        return min(super().batch_capacity(), self.llama._ctx.n_ubatch())

    def prepare(self, state, question, questions):
        """Render the full JSON object or split it at the trained state boundary."""
        options = [{"code": code, "label": opt["key"], "meaning": opt["description"]}
                   for code, opt in zip(self.label_texts, question.options)]
        prefix = _json_text({"state": state})[:-1]
        suffix = ", " + _json_text({"question": question.instructions, "options": options})[1:]
        if self.state_end is None:
            tokens = self._part_tokens("full", prefix + suffix)
        else:
            tokens = self._part_tokens("state", prefix)
            tokens.append(self.state_end)
            tokens.extend(self._part_tokens("question", suffix))
            if tokens.count(self.state_end) != 1:
                raise ValueError("Nemotron decision prompt requires a single state-end token")
        if not tokens or tokens[-1] != self.marker or tokens.count(self.marker) != 1:
            raise ValueError("Nemotron decision prompt requires a single trailing mask token")
        if len(tokens) > self.max_input_tokens:
            raise ValueError(f"Nemotron prompt exceeds n_ctx_train ({self.max_input_tokens} tokens)")
        return [_PreparedPrompt(tokens, tail_start=0)]


class Lfm3D1Adapter(D1DecisionAdapter):
    """Share a state across up to 16 questions using native attention scopes."""

    capabilities = replace(D1DecisionAdapter.capabilities, video=True)
    message_video_urls = True
    # Match server-decision.cpp for both LFM3-D1 variants, including audio-only requests.
    media_options = dict(video_no_soundtrack=True, video_no_pixel_aspect=True, audio_resample_sinc=True)
    median_score = True
    set_size = 16

    def __init__(self, llama):
        super().__init__(llama)
        self.specials = _special_spellings(llama, lib.LLAMA_TOKEN_ATTR_CONTROL, 2)

    @classmethod
    def configure_context(cls, llama):
        if llama.context_params.n_outputs_max:
            llama.n_outputs_max = max(llama.context_params.n_outputs_max, cls.set_size)
            llama.context_params.n_outputs_max = llama.n_outputs_max

    def choice_codes(self, count):
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        return list(letters[:count]) + [letters[i // 26] + letters[i % 26] for i in range(count - 26)]

    def render(self, **inputs):
        spoken = _is_spoken(inputs["instructions"])
        if spoken:
            inputs["instructions"] = ""

        def escape(text):
            if self.specials is not None:
                while self.specials.search(text):
                    text = self.specials.sub(lambda m: m[0][0] + "\u200b" + m[0][1:], text)
            return text

        return super().render(spoken=spoken, **_map_strings(inputs, escape))

    def prepare_request(self, state, questions):
        prepared = []
        for i in range(0, len(questions), self.set_size):
            group = questions[i:i + self.set_size]
            prepared.append((group, [self.pack(state, group)]))
        return prepared

    def pack(self, state, questions):
        first, = self.prepare(state, questions[0], questions)
        tokens = first.tokens
        labels = list(first.label_groups)
        positions = [len(tokens) - 1] * len(labels)
        head = "<|startoftext|><|im_start|>user\n" + self.runtime.marker * self.runtime.media_count
        groups = []
        for idx, question in enumerate(questions):
            lone, question_labels = self.question_prompt(None, question)
            if not lone.startswith(head):
                raise ValueError("Unexpected LFM3 decision prompt header")
            suffix = lone[len(head):]
            if idx and state is not None:
                suffix = "QUESTION:\n" + suffix
            part = self.llama._model.tokenize(suffix.encode("utf-8"), add_bos=False, special=True)
            if idx == 0:
                if not 0 < len(part) < len(tokens):
                    raise ValueError("Unexpected LFM3 decision question boundary")
                groups.extend([0] * (len(tokens) - len(part)))
            else:
                tokens.extend(part)
                positions.extend([len(tokens) - 1] * len(question_labels))
                labels.extend(question_labels)
            groups.extend([idx + 1] * len(part))
        return _PreparedPrompt(tokens, attn_scopes=tuple(groups), label_groups=tuple(labels),
                               label_positions=tuple(positions), tail_start=0)

    def read_scores(self, question, prompt):
        if not prompt.attn_scopes:
            return super().read_scores(question, prompt)
        scores = []
        rows = zip(prompt.label_positions, prompt.label_groups)
        for pos, entries in groupby(rows, key=lambda item: item[0]):
            scores.extend(self.label_scores(pos, [group for _, group in entries]))
        return scores


def _is_spoken(instructions):
    return isinstance(instructions, dict) and instructions.get("type") == "input_audio"


class Lfm3D1OmniAdapter(Lfm3D1Adapter):
    capabilities = replace(Lfm3D1Adapter.capabilities, audio=True)
    spoken_instructions = True

    def predict_questions(self, state, parsed, media, model):
        if not any(_is_spoken(q.instructions) for q in parsed):
            return super().predict_questions(state, parsed, media, model)
        from ._decision_runtime import decode_media

        requests = []
        for q in parsed:
            files = media
            if _is_spoken(q.instructions):
                if len(media) >= 8:
                    raise ValueError("At most 8 decision media files are supported")
                audio = q.instructions.get("input_audio")
                if not isinstance(audio, dict) or not isinstance(audio.get("data"), str):
                    raise ValueError(f"questions.{q.id}: spoken instructions require base64 input_audio.data")
                files = [*media, decode_media(audio["data"], audio=True)]
            requests.append((q, files))
        answers, tokens = {}, 0
        for q, files in requests:
            result = super().predict_questions(state, [q], files, model, prepare=self.prepare_independent)
            answers.update(result["answers"])
            tokens += result["usage"]["input_tokens"]
        return {"model": model, "answers": answers, "usage": {"input_tokens": tokens, "output_tokens": 0}}


def _replace_text(value: Any, old: str, new: str) -> Any:
    return _map_strings(value, lambda text: text.replace(old, new), keys=False)


def _map_strings(value: Any, transform, *, keys=True) -> Any:
    if isinstance(value, str):
        return transform(value)
    if isinstance(value, list):
        return [_map_strings(item, transform, keys=keys) for item in value]
    if isinstance(value, dict):
        return {(transform(key) if keys else key): _map_strings(item, transform, keys=keys)
                for key, item in value.items()}
    return value


def _escape_control_tokens(value: Any) -> Any:
    return _map_strings(value, lambda s: re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", s))


class D1OmniDecisionAdapter(MaskDecisionAdapter):
    """Noncausal encoder with three mask-score columns and trained text budgets."""

    def temperature(self, question: _Question) -> float:
        if self.runtime.media_count:
            return self.temperatures.get("image", 1.0)
        return super().temperature(question)

    capabilities = replace(EmbeddingDecisionAdapter.capabilities, images=True, audio=True)
    allow_null_state = True

    noul_aliases = True

    def prepare_request(self, state, questions):
        state = _replace_text(_escape_control_tokens(state), "<<d1omni:", "<<d1omni ")
        return self.prepare_independent(state, questions)

    def prepare(self, state: Any, question: _Question,
                questions: List[_Question]) -> List[_PreparedPrompt]:
        prefix = "<<d1omni:"
        sep, mark_s, mark_q, mark_o = (prefix + name + ">>" for name in ("sep", "state", "question", "option"))
        inputs = _replace_text(_escape_control_tokens({"id": question.id,
            "type": question.type, "instructions": question.instructions, "options": question.options}), prefix, "<<d1omni ")
        media_text = self.runtime.marker * self.runtime.media_count if self.runtime.media_count else ""
        if self.runtime.is_audio and self.runtime.media_count != 1:
            raise ValueError("Send one audio clip per decision request")
        prompt = self.tokenize(media_text) if media_text else _PreparedPrompt([])
        text = self.render(state=state, **inputs, sep=sep, mark_state=mark_s, mark_question=mark_q,
                           mark_option=mark_o, audio=self.runtime.is_audio)
        pieces = text.split(sep)
        if pieces.pop(0) != media_text:
            raise ValueError("Unexpected d1-omni media prefix")
        maximum = 16384
        if media_text:
            maximum = min(15360 if self.runtime.is_audio else 896, maximum - len(prompt.tokens))
        if maximum < 64:
            raise ValueError("Too many media positions for d1-omni")
        n = len(question.options)
        budget = max(96, min(24 * n + 32, maximum // 2))
        option_max = max(2, (budget - 3 * n) // n)
        question_max = max(16, budget)
        head, body, tail = [], None, []
        for piece in pieces:
            limit = None
            is_state = piece.startswith(mark_s)
            if is_state:
                piece = piece[len(mark_s):]
            elif piece.startswith(mark_q):
                piece, limit = piece[len(mark_q):], question_max
            elif piece.startswith(mark_o):
                piece, limit = piece[len(mark_o):], option_max
            tokens = self.runtime.tokenize_piece(piece.encode("utf-8"))
            if is_state:
                if body is not None:
                    raise ValueError("Unexpected d1-omni state layout")
                body = tokens
            else:
                (head if body is None else tail).extend(tokens if limit is None else tokens[:limit])
        if body is None:
            raise ValueError("Missing d1-omni state span")
        tokens = (head + body[:max(0, maximum - len(head) - len(tail))] + tail)[:maximum]
        markers = tuple(len(prompt.tokens) + i for i, t in enumerate(tokens) if t == self.marker)
        if len(markers) != n:
            raise ValueError("The d1-omni options do not fit in the context")
        return [_PreparedPrompt(prompt.tokens + tokens, markers=markers, tail_start=0)]

class LevDecisionAdapter(LabelLogitDecisionAdapter):
    """Lev's GGUF label-logit path, matching native systemone serving.

    Choice uses two option orders. Noul reads nine label logits and returns
    the expected rating divided by eight. The separate candidate-path head
    from the HF release is not part of this GGUF execution path.
    """

    min_labels = 9

    def n_outputs(self, question: _Question) -> int:
        return 9 if question.type == "noul" else super().n_outputs(question)

    def temperature_bucket(self, n: int) -> str:
        return "small" if n <= 8 else "mid" if n <= 26 else "large"

    def prepare_request(self, state, questions):
        return self.prepare_independent(_sort_json(state), questions)

    def prepare(self, state: Any, question: _Question,
                questions: List[_Question]) -> List[_PreparedPrompt]:
        orders = [question.options]
        if question.type == "choice" and len(question.options) > 1:
            orders.append(list(reversed(question.options)))
        variants = []
        instructions = _sort_json(question.instructions)
        for options in orders:
            prompt = self.render(id=question.id, type=question.type, instructions=instructions,
                                 state=state, options=_sort_json(self.labeled_options(options)))
            variants.append(self.tokenize(prompt))
        return variants

    def format_answer(self, question: _Question, variants: List[List[float]]) -> _DecisionAnswer:
        n = self.n_outputs(question)
        n_variants = 2 if question.type == "choice" and n > 1 else 1
        if len(variants) != n_variants or any(len(scores) != n for scores in variants):
            raise RuntimeError("Lev output does not match the question's variants or labels")
        probs = [0.0] * n
        for variant, scores in enumerate(variants):
            distribution = self.probabilities(question, scores)
            if variant:
                distribution.reverse()
            for i, probability in enumerate(distribution):
                probs[i] += probability / n_variants
        if question.type == "noul":
            return {"type": "noul", "noul": sum(i * prob / (n - 1) for i, prob in enumerate(probs))}
        return self.format_probabilities(question, probs)


class NimbleDecisionAdapter(LabelLogitDecisionAdapter):
    """Score each requested field with the entire schema in its prompt.

    The current Nimble release uses T=1 and at most 8192 prompt tokens,
    despite the GGUF backbone advertising a larger architectural context.
    Boolean candidates are false/true; no reversed-choice pass is needed.
    """

    max_prompt_tokens = 8192

    def prepare_request(self, state, questions):
        schema = [{"id": q.id, "type": q.type, "instructions": q.instructions,
                   "options": self.labeled_options(q.options)} for q in questions]
        return [([q], [self.tokenize(self.render(**field, state=state, questions=schema))])
                for q, field in zip(questions, schema)]

    def _validate_prompt(self, question: _Question, prompt: _PreparedPrompt, capacity: int) -> None:
        if len(prompt.tokens) > self.max_prompt_tokens:
            raise ValueError(f"questions.{question.id}: Nimble supports at most "
                             f"{self.max_prompt_tokens} prompt tokens (n_ctx_seq={self.llama.n_ctx_seq()})")
        super()._validate_prompt(question, prompt, capacity)


def _kev_render(value: Any, indent: int = 0) -> str:
    """Flatten JSON as labelled text, matching native decision_kev_render."""
    pad = "  " * indent
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, list):
        return "\n".join(pad + "- " + _kev_render(item, indent + 1).lstrip(" \t\n\r")
                         for item in value)
    if isinstance(value, dict):
        return "\n".join(pad + key + (":\n" if isinstance(item, (dict, list)) else ": ")
                         + _kev_render(item, indent + 1 if isinstance(item, (dict, list)) else 0)
                         for key, item in value.items())
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _kev_text(value: Any) -> str:
    # Literal control tokens in user values must not introduce option markers
    # or alter the FIM prompt. The template's own tokens remain intact.
    return re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", _kev_render(value))


class KevDecisionAdapter(EmbeddingDecisionAdapter):
    """Score option-end pointer projections against the question-end vector."""

    def __init__(self, llama: Llama):
        super().__init__(llama)
        markers = llama._model.tokenize(b"<|box_end|>", add_bos=False, special=True)
        if len(markers) != 1:
            raise ValueError("Kev requires a single-token <|box_end|> marker")
        self.marker = markers[0]
        width = llama.n_embd_out()
        if width < 2 or width % 2:
            raise ValueError("Kev requires equal option and question projection widths")
        self.n_pointer = width // 2

    def prepare_request(self, state, questions):
        return super().prepare_request(_kev_text(state), questions)

    def prepare(self, state: Any, question: _Question,
                questions: List[_Question]) -> List[_PreparedPrompt]:
        options = [{"key": _kev_text(option["key"]),
                    "description": None if option["description"] is None
                    else _kev_text(option["description"])} for option in question.options]
        prompt = self.template.render(id=question.id, type=question.type,
                                      instructions=_kev_text(question.instructions),
                                      state=state, options=options, images=[])
        tokens = self.llama._model.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)
        markers = [i for i, token in enumerate(tokens) if token == self.marker]
        if len(markers) != len(question.options) or markers[-1] >= len(tokens) - 1:
            raise ValueError("Unexpected layout of the Kev decision prompt")
        return [_PreparedPrompt(tokens, tuple(markers), tail_start=markers[0])]

    def read_scores(self, question: _Question, prompt: _PreparedPrompt) -> List[float]:
        # The final question token supplies Q, and each option-end token supplies K.
        def row(position):
            return np.ctypeslib.as_array(self.runtime.embedding(position), shape=(2 * self.n_pointer,))

        query = row(-1)[:self.n_pointer]
        scale = np.float32(math.sqrt(self.n_pointer))
        scores = []
        for marker in prompt.markers:
            key = row(marker)[self.n_pointer:]
            # Match the native float32 accumulation order.
            dot = np.cumsum(key * query, dtype=np.float32)[-1]
            scores.append(float(dot / scale))
        return scores


# GGUF type names in the order of common.cpp's COMMON_DECISION_TYPE_NAMES.
DECISION_ADAPTERS: Dict[str, Type[DecisionAdapter]] = {
    "openjev": OpenJevDecisionAdapter,
    "lev": LevDecisionAdapter,
    "kev": KevDecisionAdapter,
    "nimble": NimbleDecisionAdapter,
    "laya": LayaDecisionAdapter,
    "clef": ClefDecisionAdapter,
    "pplx-decider": PplxDeciderAdapter,
    "vllm-decision2": Decision2Adapter,
    "vllm-d3": VllmD3Adapter,
    "lfm2-d1": D1DecisionAdapter,
    "lfm2-d1-omni": D1OmniDecisionAdapter,
    "granite-switch": GraniteSwitchAdapter,
    "h2o-lightning": H2OLightningAdapter,
    "nvidia-nemotron-decision": NemotronDecisionAdapter,
    "openbmb-minicpm-ocr-jev": MiniCPMOcrJevAdapter,
    "lfm3-d1": Lfm3D1Adapter,
    "lfm3-d1-omni": Lfm3D1OmniAdapter,
    "cloudflare-clef-omni": ClefOmniDecisionAdapter,
}


def resolve_decision_model(
    metadata: Union[Dict[str, str], Callable[[str], Optional[str]]],
) -> Optional[DecisionModel]:
    get_value = metadata.get if isinstance(metadata, dict) else metadata
    arch = get_value("general.architecture")
    kind = get_value(f"{arch}.decision.type") if arch else None
    if kind is None:
        return None
    return DecisionModel(kind, DECISION_ADAPTERS.get(kind))
