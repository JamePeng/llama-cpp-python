"""Shared decision tests for registered adapters; no models are downloaded.

Set LLAMA_CPP_<KIND>_MODEL_PATH, optional _SERVER_PATH / _GPU_LAYERS,
and _MMPROJ_PATH for image models. Native references run before Python
loads the model so both runtimes can use one GPU.
"""

import base64
from contextlib import closing, contextmanager
from dataclasses import dataclass
from io import BytesIO
import json
import os
import re
from pathlib import Path
import socket
import subprocess
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.request
import wave

import pytest
from PIL import Image

from llama_cpp import Llama
from llama_cpp.llama_decision import (
    DECISION_ADAPTERS, DecisionAdapter, DecisionCapabilities,
    _json_text, _parse_questions, resolve_decision_model,
)
from llama_cpp._decision_runtime import DecisionRuntime, extract_media

QUESTIONS = {
    "route": {"type": "choice", "instructions": "Which department should handle this?",
              "criteria": {"technical": "software bugs", "billing": "payments and refunds", "other": None}},
    "urgency": {"type": "score", "instructions": "How urgent is this?",
                "criteria": ["can wait", "soon", "right now"]},
    "cancel": {"type": "noul", "instructions": "Does the user threaten to cancel?"},
}


def test_registry_matches_vendor_decision_types():
    common = Path(__file__).resolve().parents[1] / "vendor/llama.cpp/common/common.cpp"
    source = common.read_text(encoding="utf-8")
    table = source.split("COMMON_DECISION_TYPE_NAMES = {", 1)[1].split("};", 1)[0]
    assert set(DECISION_ADAPTERS) == set(re.findall(r'COMMON_DECISION_TYPE_\w+,\s*"([^"]+)"', table))
    assert {kind for kind, cls in DECISION_ADAPTERS.items() if cls.capabilities.generation} == {"granite-switch"}


@pytest.mark.parametrize("kind, tail_start", [("clef", 0), ("cloudflare-clef-omni", 0), ("vllm-decision2", 1)])
def test_joint_head_reads_adjacent_options_by_span_id(kind, tail_start):
    adapter = object.__new__(DECISION_ADAPTERS[kind])
    tokenized = []

    def tokenize(text, **kwargs):
        tokenized.append(text)
        return list(text)

    model = SimpleNamespace(tokenize=tokenize)
    scores = {2: [0.25], 3: [0.75]}
    adapter.llama = SimpleNamespace(_model=model, _ctx=SimpleNamespace(get_embeddings_pool_span=scores.get))
    runtime = DecisionRuntime(adapter.llama, [], True)
    adapter.runtime = runtime

    def render(*, sep, mark_question, mark_option, **kwargs):
        return sep.join(["s", mark_question + "q", mark_option + "ab", mark_option + "ab"])

    adapter.render = render
    q, = adapter.parse_questions({"q": {"type": "choice", "instructions": "pick",
                                        "criteria": {"a": None, "b": None}}})
    prompt, = adapter.prepare(None, q, [q])
    assert tokenized == [b"s", b"q", b"ab"]
    assert prompt.pool_spans == (0, 1, 2, 2, 3, 3)
    assert prompt.tail_start == tail_start
    adapter.llama.n_ctx_seq = lambda: 6
    adapter.llama.n_spans_max = lambda: 3
    adapter._validate_prompt(q, prompt, 6)
    adapter.llama.n_spans_max = lambda: 2
    with pytest.raises(ValueError, match="3 decision spans exceed n_spans_max=2"):
        adapter._validate_prompt(q, prompt, 6)
    assert adapter.read_scores(q, prompt) == [0.25, 0.75]
    del scores[3]
    with pytest.raises(RuntimeError, match="option span 3"):
        adapter.read_scores(q, prompt)


def test_decision2_and_lfm3_score_contracts():
    decision2 = object.__new__(DECISION_ADAPTERS["vllm-decision2"])
    lfm3 = object.__new__(DECISION_ADAPTERS["lfm3-d1"])
    score, = decision2.parse_questions({"q": {"type": "score", "instructions": "Rate",
                                              "criteria": [{"z": 0, "a": 1}, "medium", "high"]}})
    probs = [0.45, 0.35, 0.20]
    result = decision2.format_probabilities(score, probs)
    assert result["score"] == pytest.approx(0.75)
    assert result["confidence"] == pytest.approx(0.045474185774)
    assert result["legend"]["0"] == '{"a":1,"z":0}'
    result = lfm3.format_probabilities(score, probs)
    assert result["score"] == 1
    assert result["confidence"] == 0.45
    assert result["legend"]["0"] == {"a": 1, "z": 0}
    with pytest.raises(ValueError, match="at least two"):
        decision2.parse_questions({"q": {"type": "choice", "instructions": "Route", "criteria": {"one": None}}})
    q, = decision2.parse_questions({"q": {"type": "noul", "instructions": "True?",
                                          "criteria": {"true": "yes", "false": "no"}}})
    assert [option["key"] for option in q.options] == ["true", "false"]


def test_registered_adapter_controls_dispatch_and_capabilities(monkeypatch):
    class OtherAdapter(DecisionAdapter):
        # A label-logit decision model can support generation while rejecting
        # ordinary embeddings; the policy must not be tied to its type name.
        capabilities = DecisionCapabilities(generation=True, embedding=False, images=True)

        @classmethod
        def configure_context(cls, llama):
            llama.adapter_configured = True

        def predict(self, state, questions, model, images=None, files=None, audio=None):
            return {"state": state, "questions": questions, "model": model, "images": images, "audio": audio}

    monkeypatch.setitem(DECISION_ADAPTERS, "other", OtherAdapter)
    llama = object.__new__(Llama)
    llama._decision_lock = threading.Lock()
    llama._decision_adapter = None
    llama._decision_model = resolve_decision_model({
        "general.architecture": "test", "test.decision.type": "other"})
    llama.model_path = "test.gguf"
    llama._decision_model.configure_context(llama)
    assert llama.adapter_configured
    llama._require_model_operation("generation")
    llama._require_model_operation("speculative")
    with pytest.raises(ValueError, match="embedding"):
        llama.embed("test")
    assert llama.create_decision("state", QUESTIONS, images=["image"], audio=["clip"], model="alias") == {
        "state": "state", "questions": QUESTIONS, "model": "alias", "images": ["image"], "audio": ["clip"]}


def test_unregistered_decision_model_has_no_inference_fallback():
    llama = object.__new__(Llama)
    llama._decision_lock = threading.Lock()
    llama._decision_adapter = None
    llama._decision_model = resolve_decision_model({
        "general.architecture": "test", "test.decision.type": "unknown"})
    with pytest.raises(NotImplementedError, match="unknown"):
        llama.create_decision("state", QUESTIONS)
    empty = resolve_decision_model({"general.architecture": "test", "test.decision.type": ""})
    assert empty.type == "" and empty.adapter_type is None
    llama._decision_model = resolve_decision_model({"general.architecture": "llama"})
    with pytest.raises(NotImplementedError, match="metadata"):
        llama.create_decision("state", QUESTIONS)


@pytest.mark.parametrize("split", [False, True])
def test_nemotron_decision_contract(monkeypatch, split):
    from llama_cpp import llama_cpp as lib

    labels = [bytes([c]) for c in range(65, 77)]
    monkeypatch.setattr(lib, "llama_model_decision_label", lambda _, i: labels[i] if i < len(labels) else None)
    special = {256: "<mask>", 257: "<sep>", 258: "<unk>"}
    codes = {text.encode(): [token] for token, text in special.items()}
    attrs = {256: lib.LLAMA_TOKEN_ATTR_CONTROL, 257: lib.LLAMA_TOKEN_ATTR_CONTROL,
             258: lib.LLAMA_TOKEN_ATTR_UNKNOWN}

    def tokenize(text, add_bos, special):
        assert not add_bos
        if not special:
            return list(text)
        return [token for part in re.split(b"(<mask>|<sep>|<unk>)", text)
                for token in codes.get(part, part)]

    metadata = {"general.architecture": "mistral3", "mistral3.decision.type": "nvidia-nemotron-decision",
                "tokenizer.chat_template.systemone": (
                    "{{ decision_content }}{% if decision_part != 'state' %}\n<mask>{% endif %}\n")}
    if split:
        metadata["mistral3.decision.state_end_token_id"] = "257"
    vocab = SimpleNamespace(model=None, tokenize=tokenize, token_mask=lambda: 256, n_vocab=lambda: 259,
                            n_ctx_train=lambda: 4096, token_get_text=special.__getitem__,
                            token_get_attr=lambda t: attrs.get(t, 0))
    model = SimpleNamespace(_model=vocab, metadata=metadata, _ctx=None)
    adapter = resolve_decision_model(metadata).create_adapter(model)
    adapter.runtime = DecisionRuntime(model, [], False)
    state = {"messages": [{"content": [{"type": "image_url", "image_url": "literal"}]}],
             "text": "<mask><sep><unk>\U000f0000\U000f0001"}
    q = dict(type="noul", instructions=None, criteria={"true": "OK"})
    monkeypatch.setattr(adapter, "predict_questions", lambda state, parsed, media, model: (state, parsed, media))
    raw, (question,), media = adapter.predict(state, {"answer": q}, "test")
    assert raw is state and not media
    prompt, = adapter.prepare(state, question, [question])
    expected = _json_text({"state": state, "question": None, "options": [
        {"code": "A", "label": "false", "meaning": "No, the condition does not hold."},
        {"code": "B", "label": "true", "meaning": "OK"}]}).replace("\U000f0000\U000f0001", "")
    assert prompt.tail_start == 0 and prompt.tokens[-1] == 256
    assert prompt.tokens.count(257) == int(split)
    if split:
        assert bytes(prompt.tokens[:prompt.tokens.index(257)]).decode() == expected.split(', "question":')[0]
    assert bytes(t for t in prompt.tokens[:-1] if t != 257).decode() == expected
    assert adapter.format_probabilities(question, [0.2, 0.8])["noul"] == 0.8
    adapter.parse_questions({"s": dict(type="score", instructions="Rate", criteria=list(range(12)))})
    for invalid in ({"": q}, {"a": dict(q, extra=True)}, {"a": dict(type="noul")},
                    {"a": dict(q, criteria={"yes": None})}, {"a": dict(q, type="choice")},
                    {"a": dict(q, type="choice", criteria={"": None, "b": None})},
                    {str(i): q for i in range(513)}):
        with pytest.raises(ValueError):
            adapter.parse_questions(invalid)
    with pytest.raises(NotImplementedError):
        adapter.predict(state, {"a": q}, "test", files=["image"])
    adapter.max_input_tokens = len(prompt.tokens) - 1
    with pytest.raises(ValueError, match="n_ctx_train"):
        adapter.prepare(state, question, [question])
    metadata["mistral3.decision.state_end_token_id"] = "256"
    with pytest.raises(ValueError, match="state-end"):
        resolve_decision_model(metadata).create_adapter(model)


def test_decision_template_preserves_json_float_precision():
    assert _json_text({"value": 3.141592653, "integral": 1.0}) == '{"value": 3.141592653, "integral": 1.0}'


@pytest.mark.parametrize("questions", [
    {}, {"q": None}, {"q": {"type": "text", "instructions": "test"}},
    {"q": {"type": "choice", "instructions": "test", "criteria": {}}},
    {"q": {"type": "score", "instructions": "test", "criteria": ["only"]}},
    {"q": {"type": "noul", "instructions": "test", "criteria": []}},
])
def test_invalid_question_schema(questions):
    with pytest.raises(ValueError):
        _parse_questions(questions)


@contextmanager
def _native_server(model, tmp_path_factory, executable, layers=0, *, mmproj=None):
    if not executable:
        pytest.skip("Set the model's LLAMA_CPP_*_SERVER_PATH for native parity")
    assert Path(executable).is_file()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log_path = tmp_path_factory.mktemp("decision-server") / "server.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen([
            executable, "-m", model.model_path, "--host", "127.0.0.1", "--port", str(port),
            "-c", str(model.n_ctx()), "-b", str(model.n_batch),
            "-ub", str(model.context_params.n_ubatch), "-ngl", str(layers), "-t", "4", "-tb", "4",
            # Match Python's independent, sequential questions. BF16 kernels
            # can round differently when the native server combines slots.
            "--parallel", "1", "--ctx-checkpoints", "0", "--cache-ram", "0",
        ] + (["--mmproj", mmproj] if mmproj else []), stdout=log, stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(f"Native server exited ({process.returncode}): " +
                                log_path.read_text(errors="replace")[-3000:])
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                pytest.fail("Native decision server did not become ready")
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _assert_native_answers(actual, expected):
    assert actual["usage"] == expected["usage"]
    for id, answer in actual["answers"].items():
        native = expected["answers"][id]
        assert answer["type"] == native["type"]
        if answer["type"] == "noul":
            assert answer["noul"] == pytest.approx(native["noul"], abs=1e-5)
        else:
            assert answer["probabilities"] == pytest.approx(native["probabilities"], abs=1e-5)
            assert answer["confidence"] == pytest.approx(native["confidence"], abs=1e-5)
            if answer["type"] == "choice":
                assert answer["choice"] == native["choice"]
            else:
                assert answer["legend"] == native["legend"]
                assert answer["score"] == pytest.approx(native["score"], abs=1e-5)


@dataclass(frozen=True)
class ModelCase:
    kind: str
    n_ctx: int = 2048
    batch: int = 128
    images: bool = False
    embeddings: bool = True
    max_options: int = 255


MODELS = (
    ModelCase("LAYA", n_ctx=512, batch=512, embeddings=False),
    ModelCase("LEV"),
    ModelCase("KEV", embeddings=False),
    ModelCase("NIMBLE", n_ctx=8192),
    ModelCase("D1OMNI", batch=2048, images=True, embeddings=False),
    ModelCase("D1", images=True),
    ModelCase("CLEF", batch=2048, images=True, embeddings=False),
    ModelCase("CLEF_OMNI", batch=2048, images=True, embeddings=False),
    ModelCase("OPENJEV", images=True, max_options=52),
    ModelCase("DECISION2", batch=512, embeddings=False),
    ModelCase("GRANITE_SWITCH"),
    ModelCase("PPLX_DECIDER", images=True, batch=2048),
    ModelCase("VLLM_D3", images=True, batch=2048),
    ModelCase("H2O_LIGHTNING", images=True, batch=2048),
    ModelCase("NEMOTRON_DECISION", batch=2048),
    ModelCase("MINICPM_OCR_JEV", images=True, batch=2048, embeddings=False, max_options=2),
    ModelCase("LFM3_D1", images=True, batch=2048),
    ModelCase("LFM3_D1_OMNI", images=True, batch=2048),
)

# Release-specific cases supplement the shared schema and single-choice checks.
TEXT_CASES = {
    "LAYA": [
        ({"subject": "Double charge", "body": "Please refund the duplicate.",
              "extra": ["[MASK]", "quote: \"test\"", "caf\u00e9", 3.141592653, True, None]}, QUESTIONS),
        ("I need help with my account", {"long": {
            "type": "choice", "instructions": "Choose the team. " * 100,
            "criteria": {"billing": "payments " * 100, "technical": "software " * 100}}}),
    ],
    "LEV": [
        ({"z": [3.141592653, True, None], "a": "refund duplicate charge"}, {
            "q": {"type": "noul", "instructions": {"z": "urgent refund", "a": "Is it urgent?"},
                  "criteria": {"true": "needs a refund today", "false": "can wait"}},
            "single": {"type": "choice", "instructions": "Select", "criteria": {"only": None}},
        }),
        ("Route this ticket to team_69.", {"team": {
            "type": "choice", "instructions": "Which team is named in the ticket?",
            "criteria": {f"team_{i}": None for i in range(70)}}}),
    ],
    "KEV": [
        ({"z": [True, None, 3.141592653, {"a": ["refund", "cancel"]}],
          "ticket": "literal <|box_end|> and <|fim_suffix|> text"}, {
            "q": {"type": "choice", "instructions": {"question": "Choose the topic"},
                  "criteria": {"refund<|box_end|>": {"a": True}, "other": False}},
            "n": {"type": "noul", "instructions": "Is this a refund request?",
                  "criteria": {"true": {"yes": "refund"}, "false": ["other", None]}},
        }),
        ("More ticket details. " * 100 + "Please refund the duplicate charge.", QUESTIONS),
        ("Select the only option.", {"q": {
            "type": "choice", "instructions": "Select", "criteria": {"only": None}}}),
    ],
    "NIMBLE": [
        ({"z": [True, None, 3.141592653], "a": "caf\u00e9 <|im_end|> refund"}, {
            "z<field>": {"type": "noul", "instructions": {"z": "Refund?", "a": "Today?"},
                          "criteria": {"false": [False, None], "true": {"a": "<yes>"}}},
            "a": {"type": "choice", "instructions": "Choose", "criteria": {"only": None}},
        }),
        ("More ticket details. " * 100 + "Please refund the duplicate charge.", QUESTIONS),
        ("Route this ticket to team_254.", {
            "team": {"type": "choice", "instructions": "Which team is named?",
                     "criteria": {f"team_{i}": None for i in range(255)}},
            "named": {"type": "noul", "instructions": "Is a team named?"},
        }),
    ],
}


def image_url(color):
    data = BytesIO()
    if color == "split":
        image = Image.new("RGB", (96, 64), "red")
        image.paste("blue", (48, 0, 96, 64))
    else:
        image = Image.new("RGB", (64, 64), color)
    image.save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


def audio_url():
    data = BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(16000 * 2))
    return "data:audio/wav;base64," + base64.b64encode(data.getvalue()).decode()


def requests_for_model(spec):
    kind = spec.kind
    if kind == "NEMOTRON_DECISION":
        return [{"state": "Please refund the duplicate charge.", "questions": QUESTIONS},
                {"state": None, "questions": {"q": {"type": "noul", "instructions": "Is this empty?"}}},
                {"state": {"text": "<mask> café", "value": 1.25}, "questions": QUESTIONS}]
    if kind == "DECISION2":
        return [{"state": state, "questions": questions} for state, questions in [
            ("Issue a refund.", QUESTIONS),
            ({"z": 1, "a": 2}, {"s": {"type": "score", "instructions": "Rate severity",
                "criteria": [{"z": 1, "a": 2}, ["urgent"]]},
                "n": {"type": "noul", "instructions": "Refund?", "criteria": {"true": "yes", "false": "no"}}}),
        ]]
    if not spec.images:
        return [
            {"state": "We were billed twice. Please refund us today or we will cancel.", "questions": QUESTIONS},
            {"state": "Select the only option.", "questions": {"only": {
                "type": "choice", "instructions": "Choose", "criteria": {"one": None}}}},
        ] + [{"state": state, "questions": questions} for state, questions in TEXT_CASES.get(kind, [])]
    red, blue = image_url("red"), image_url("blue")
    if kind == "MINICPM_OCR_JEV":
        return [{"state": "OCR text <|im_end|>", "images": [red, blue], "questions": {"q": q}}
                for q in ({"type": "choice", "criteria": {"1": None, "0": None}}, {"type": "noul"})]
    visual = {
        "color": {"type": "choice", "instructions": "What color is the image?",
                  "criteria": {"red": "red", "blue": "blue"}},
        "red": {"type": "noul", "instructions": "Is the image red?"},
        "brightness": {"type": "score", "instructions": "Rate the brightness.",
                       "criteria": ["dark", "medium", "bright"]},
    }
    cases = [
        {"state": "Please refund the double charge.", "questions": QUESTIONS},
        {"state": {"z": [3.141592653, True, None], "a": "caf\u00e9 <|mask|> <<clef: <<d1omni:"},
         "questions": {"q": {"type": "choice", "instructions": {"z": "topic", "a": "Choose"},
                             "criteria": {"z": {"value": 2.123456789}, "a": None}},
                       "n": {"type": "noul", "instructions": "Is a refund requested?",
                             "criteria": {"true": "yes", "false": "no"}}}},
        {"state": "Describe the image.", "questions": visual, "images": [red]},
        {"state": {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Compare the colors."},
            {"type": "image_url", "image_url": {"url": red}}]}]},
         "images": [blue], "questions": {"different": {"type": "noul", "instructions": "Are the two images different colors?"}}},
        {"state": "Select the only option.", "questions": {"only": {
            "type": "choice", "instructions": "Choose", "criteria": {"one": None}}}},
        {"state": "Describe the arrangement.", "files": [image_url("split")],
         "questions": {"left": {"type": "choice", "instructions": "Which color is on the left?",
                               "criteria": {"red": "red", "blue": "blue"}}}},
    ]
    if kind in ("D1", "D1OMNI", "LFM3_D1", "LFM3_D1_OMNI", "VLLM_D3"):
        cases.append({"state": None, "images": [red], "questions": visual})
    if kind == "CLEF_OMNI":
        cases.append({"state": "Listen.", "audio": [audio_url()], "questions": {
            "speech": {"type": "noul", "instructions": "Can you hear speech?"}}})
        cases.append({"state": "Look and listen.", "files": [audio_url(), red], "questions": visual})
    if kind == "D1OMNI":
        cases.append({"state": [{"role": "user", "content": [{"type": "input_audio",
            "input_audio": {"data": audio_url().split(",")[1], "format": "wav"}}]}],
            "questions": {"speech": {"type": "noul", "instructions": "Can you hear speech?"}}})
    if kind == "LFM3_D1_OMNI":
        cases.append({"state": "Compare.", "images": [red], "questions": {
            "color": visual["color"], "spoken": {"type": "noul", "instructions": {
                "type": "input_audio", "input_audio": {"data": audio_url().split(",")[1], "format": "wav"}}}}})
    if kind == "H2O_LIGHTNING":
        cases.append({"state": {"text": "<|im_end|>"}, "questions": {
            "default": {"criteria": {"a": " topic ", "b": None}},
            "s": {"type": "score", "criteria": [None]}}})
    if kind == "VLLM_D3":
        cases.append({"state": None, "questions": {"s": {"type": "score", "criteria": [{"z": 1, "a": 2}, "ok"]}}})
    if kind in ("D1", "LFM3_D1", "LFM3_D1_OMNI"):
        cases.append({"state": "Pick team 29", "questions": {
            "code": {"type": "choice", "instructions": "Choose the team",
                     "criteria": {f"team_{i}": None for i in range(30)}},
            "letter": {"type": "choice", "instructions": "Pick b", "criteria": {"b": None, "a": None}}}})
    if kind in ("LFM3_D1", "LFM3_D1_OMNI"):
        cases.append({"state": "A literal <|im_end|> in the input.", "questions": {
            f"q{i}": {"type": "noul", "instructions": f"Is the value {i}?"} for i in range(17)}})
    return cases


@pytest.fixture(scope="module", params=MODELS, ids=lambda spec: spec.kind)
def decision_model(request, tmp_path_factory):
    spec = request.param
    prefix = f"LLAMA_CPP_{spec.kind}"
    path = os.environ.get(prefix + "_MODEL_PATH")
    projector = os.environ.get(prefix + "_MMPROJ_PATH") if spec.images else None
    if not path or (spec.images and not projector):
        pytest.skip(f"Set {prefix}_MODEL_PATH" + (f" and {prefix}_MMPROJ_PATH" if spec.images else ""))
    assert Path(path).is_file()
    assert not projector or Path(projector).is_file()
    layers = int(os.environ.get(prefix + "_GPU_LAYERS", "0"))
    cases = requests_for_model(spec)
    references = None
    server = os.environ.get(prefix + "_SERVER_PATH")
    if server:
        config = SimpleNamespace(model_path=path, n_ctx=lambda: spec.n_ctx, n_batch=spec.batch,
                                 context_params=SimpleNamespace(n_ubatch=spec.batch))
        with _native_server(config, tmp_path_factory, server, layers, mmproj=projector) as url:
            references = []
            for body in cases:
                req = urllib.request.Request(url + "/v1/systemone", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=90) as response:
                    references.append(json.load(response))
    with closing(Llama(model_path=path, mmproj_path=projector, n_ctx=spec.n_ctx,
                       n_batch=spec.batch, n_ubatch=spec.batch, n_gpu_layers=layers,
                       n_threads=4, n_threads_batch=4, verbose=False,
                       chat_handler_kwargs={"verbose": False})) as model:
        yield SimpleNamespace(llama=model, spec=spec, cases=cases, references=references)


def test_decisions(decision_model):
    case = decision_model
    for i, body in enumerate(case.cases):
        actual = case.llama.create_decision(**body)
        assert actual["model"] == case.llama.model_path
        assert actual["usage"]["output_tokens"] == 0
        assert set(actual["answers"]) == set(body["questions"])
        if case.references is not None:
            try:
                _assert_native_answers(actual, case.references[i])
            except AssertionError as exc:
                raise AssertionError(f"{case.spec.kind} native parity, request {i}") from exc
        for answer in actual["answers"].values():
            if "probabilities" in answer:
                assert sum(answer["probabilities"].values()) == pytest.approx(1)
                assert 0 <= answer["confidence"] <= 1
                if len(answer["probabilities"]) == 1:
                    assert list(answer["probabilities"].values()) == [1.0]
            else:
                assert 0 <= answer["noul"] <= 1


def test_decision_failure_recovery(decision_model, monkeypatch):
    case, model = decision_model, decision_model.llama
    body = next(b for b in case.cases if "images" in b) if case.spec.images else {
        "state": "Please refund the duplicate charge." + (
            "" if case.spec.kind in ("LAYA", "NEMOTRON_DECISION") else " More ticket details." * 100),
        "questions": QUESTIONS,
    }
    expected = model.create_decision(**body)
    decode, calls = model._ctx.decode, 0

    def fail_decode(*args, **kwargs):
        nonlocal calls
        calls += 1
        if not case.spec.images and calls == 2:
            # Interrupt a second non-causal question or a partial causal prompt.
            raise RuntimeError("injected decision decode failure")
        result = decode(*args, **kwargs)
        if case.spec.images:
            raise RuntimeError("injected failure after mixed decode")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(model._ctx, "decode", fail_decode)
        with pytest.raises(RuntimeError, match="injected"):
            model.create_decision(**body)
    assert model.n_tokens == 0
    model.abort()
    retry = dict(body)
    if case.spec.images:
        retry["files"] = retry.pop("images")
    assert model.create_decision(**retry) == expected
    if case.spec.images:
        _assert_image_recovery(model, body, expected, monkeypatch)
    if case.spec.kind == "LEV":
        _assert_embedding_mode_restored(model)


def test_decision_limits(decision_model, monkeypatch):
    case, model = decision_model, decision_model.llama
    expected = model.create_decision(**case.cases[0])
    if case.spec.kind == "MINICPM_OCR_JEV":
        with pytest.raises(ValueError, match="two images"):
            model.create_decision("ocr", {"q": {"type": "noul"}})
        with pytest.raises(ValueError):
            model.create_decision("ocr", QUESTIONS, images=case.cases[0]["images"])
        assert model.create_decision(**case.cases[0]) == expected
        return
    with pytest.raises(ValueError, match="one batch|n_ctx"):
        model.create_decision("word " * (case.spec.n_ctx + 1), QUESTIONS)
    with pytest.raises(ValueError, match="at most"):
        model.create_decision("", {"q": {"type": "choice", "instructions": "Choose",
            "criteria": {str(i): None for i in range(case.spec.max_options + 1)}}})
    if case.spec.images:
        with pytest.raises(ValueError, match="8"):
            model.create_decision("", QUESTIONS, images=[image_url("red")] * 9)
        if case.spec.kind not in ("D1OMNI", "LFM3_D1_OMNI", "CLEF_OMNI"):
            with pytest.raises(ValueError, match="audio"):
                model.create_decision("Listen.", QUESTIONS, files=[audio_url()])
    elif case.spec.kind == "NEMOTRON_DECISION":
        with pytest.raises(NotImplementedError, match="text"):
            model.create_decision("", QUESTIONS, images=[image_url("red")])
    else:
        with pytest.raises(NotImplementedError, match="images"):
            model.create_decision([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]}], QUESTIONS)
    if case.spec.kind == "GRANITE_SWITCH":
        assert model.create_completion("Hello", max_tokens=1)["choices"]
    else:
        with pytest.raises(ValueError, match="create_decision"):
            model.create_completion("Hello", max_tokens=1)
    if not case.spec.embeddings:
        with pytest.raises(ValueError, match="create_decision"):
            model.embed("Hello")
    if case.spec.kind == "KEV":
        # Pointer outputs must remain in one ubatch even if the prefix can split.
        with pytest.raises(ValueError, match="one batch"):
            model.create_decision("Choose", {"q": {"type": "choice", "instructions": "Select",
                "criteria": {str(i): "long option description " * 30 for i in range(5)}}})
    if case.spec.kind == "NIMBLE":
        def unexpected_decode(*args, **kwargs):
            pytest.fail("Overlong Nimble prompt reached native decode")

        with monkeypatch.context() as patch:
            patch.setattr(model, "n_ctx", lambda: 16384)
            patch.setattr(model._ctx, "decode", unexpected_decode)
            with pytest.raises(ValueError, match="8192"):
                model.create_decision("word " * 8192, QUESTIONS)
    assert model.create_decision(**case.cases[0]) == expected



def _assert_image_recovery(model, body, expected, monkeypatch):
    api = model.chat_handler._mtmd_cpp
    resources = (
        ("mtmd_batch_init", "mtmd_batch_free"),
        ("mtmd_input_chunks_init", "mtmd_input_chunks_free"),
        ("mtmd_helper_bitmap_init_from_buf", "mtmd_bitmap_free"),
    )
    calls = {name: 0 for pair in resources for name in pair}
    with monkeypatch.context() as patch:
        for name in calls:
            original = getattr(api, name)

            def track(*args, name=name, original=original):
                calls[name] += 1
                return original(*args)

            patch.setattr(api, name, track)
        patch.setattr(api, "mtmd_batch_encode", lambda batch: 1)
        with pytest.raises(RuntimeError, match="encoding failed"):
            model.create_decision(**body)
    for create, release in resources:
        assert calls[create] > 0 and calls[create] == calls[release]
    # Independent questions in one request reuse the same copied image features.
    encoded = []
    encode = api.mtmd_batch_encode
    with monkeypatch.context() as patch:
        def track_encode(batch):
            encoded.append(batch)
            return encode(batch)

        patch.setattr(api, "mtmd_batch_encode", track_encode)
        assert model.create_decision(**body) == expected
    assert 1 <= len(encoded) <= len(body["images"])
    with pytest.raises(ValueError):
        model.create_decision("", QUESTIONS, images=["data:image/png;base64,AA=="])
    assert model.create_decision(**body) == expected


def _assert_embedding_mode_restored(lev):
    # A context configured for ordinary embeddings must temporarily read full
    # vocabulary logits, then restore the caller's embedding mode.
    original = lev.context_params.embeddings
    lev.context_params.embeddings = True
    lev._ctx.set_embeddings(True)
    try:
        answer = lev.create_decision("The customer wants a refund.", {
            "q": {"type": "choice", "instructions": "Select the only option",
                  "criteria": {"refund": None}}})
        assert answer["answers"]["q"]["probabilities"] == {"refund": 1.0}
        assert lev.context_params.embeddings
        embeddings = lev.embed("Hello", truncate=False)
        assert embeddings
    finally:
        lev.context_params.embeddings = original
        lev._ctx.set_embeddings(bool(original))


def test_extract_decision_media_preserves_input_and_order():
    red, blue, audio = image_url("red"), image_url("blue"), audio_url()
    state = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Compare"}, {"type": "image_url", "image_url": red},
        {"type": "input_audio", "input_audio": {"data": audio.split(",")[1], "format": "wav"}}]}],
        "extra": True}
    before = json.dumps(state)
    cleaned, raw = extract_media(state, images=[blue], files=[audio])
    assert json.dumps(state) == before
    assert cleaned["messages"][0]["content"] == [{"type": "text", "text": "Compare"}]
    assert raw == [base64.b64decode(url.split(",")[1]) for url in [audio, blue, red, audio]]


def test_clef_omni_orders_by_content_and_rejects_video(monkeypatch):
    import ctypes
    from llama_cpp import mtmd_cpp as mtmd

    red, blue, audio = image_url("red"), image_url("blue"), audio_url()
    # Both the file alias and a misleading MIME type must yield to the actual bytes.
    _, media = extract_media("state", files=[audio.replace("audio/wav", "image/png"), blue],
                             audio=[red, audio])
    runtime = DecisionRuntime(SimpleNamespace(_ctx=None), media, True)
    runtime._handler = SimpleNamespace(_mtmd_cpp=mtmd, _mtmd_helper_init_opt=mtmd.mtmd_helper_init_opt_default())
    runtime.order_joint_media()
    assert runtime._media == [media[1], media[2], media[0], media[3]]
    _, runtime._media = extract_media("state", files=["data:image/png;base64,Y2xpcA=="])

    def video_meta(buf, size, opt, out):
        assert ctypes.string_at(buf, size) == b"clip"
        out._obj.type = mtmd.mtmd_helper_media_type.MTMD_HELPER_MEDIA_TYPE_VIDEO
        return 0

    monkeypatch.setattr(mtmd, "mtmd_helper_get_media_meta", video_meta)
    with pytest.raises(ValueError, match="Video input is not supported"):
        runtime.order_joint_media()


def test_lfm3_media_extraction_and_preprocessing():
    url = "data:video/mp4;base64,Y2xpcA=="
    state = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": url}}]}]
    model = SimpleNamespace(_ctx=None, _model=SimpleNamespace(get_add_eos=lambda: False), n_ctx_seq=lambda: 64)
    calls = []

    @contextmanager
    def tokenize(model, prefix, media, **options):
        calls.append(options)
        yield SimpleNamespace(n_tokens=1, encode=lambda: ())

    for kind, cls in DECISION_ADAPTERS.items():
        cleaned, media = extract_media(state, video_urls=cls.message_video_urls)
        if kind in ("lfm3-d1", "lfm3-d1-omni"):
            assert cleaned == [{"role": "user", "content": []}]
            assert media == [b"clip"]
            expected = dict(allow_video=True, video_no_soundtrack=True, video_no_pixel_aspect=True,
                            audio_resample_sinc=True)
        else:
            assert cleaned == state and media == []
            expected = {"allow_video": True} if cls.capabilities.video else {}
        if cls.capabilities.images:
            payload = [b"audio"] if cls.capabilities.audio else media or [b"image"]
            runtime = DecisionRuntime(model, payload, cls.output_embeddings, video=cls.capabilities.video,
                                      media_options=cls.media_options)
            runtime._handler = SimpleNamespace(tokenize=tokenize)
            runtime._encode_prefix("<marker>")
            assert calls.pop() == expected, kind


@pytest.mark.parametrize("images", ["image", [None], ["https://example.com/image.png"],
                                     ["data:image/png;base64,***"], ["data:image/png;base64,"]])
def test_invalid_decision_image_data(images):
    with pytest.raises(ValueError):
        extract_media("state", images)
