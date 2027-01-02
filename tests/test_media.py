import ctypes
import gc
import weakref
import importlib
import os
from types import SimpleNamespace
from unittest.mock import Mock
import threading
import struct
from contextlib import ExitStack, closing
from operator import attrgetter

import pytest
from jinja2.exceptions import TemplateError

from llama_cpp.mtmd_cpp import mtmd_gen_audio_type

MOSHI = mtmd_gen_audio_type.MTMD_GEN_AUDIO_TYPE_MOSHI
KOKORO = mtmd_gen_audio_type.MTMD_GEN_AUDIO_TYPE_KOKORO
TINY_VOCA = mtmd_gen_audio_type.MTMD_GEN_AUDIO_TYPE_TINY_VOCA
VOXCPM2 = mtmd_gen_audio_type.MTMD_GEN_AUDIO_TYPE_VOXCPM2


@pytest.fixture
def make_handler(tmp_path):
    multimodal = importlib.import_module("llama_cpp.llama_multimodal")
    with ExitStack() as cleanup:
        def create(name="MTMDChatHandler", **kwargs):
            options = {"mmproj_path": str(tmp_path), "verbose": False, **kwargs}
            handler = getattr(multimodal, name)(**options)
            return cleanup.enter_context(handler)
        yield create


@pytest.fixture
def chat_prefill(make_handler, monkeypatch):
    import numpy as np
    from llama_cpp import Llama
    from llama_cpp import llama_multimodal as multimodal

    handler = make_handler()
    monkeypatch.setattr(handler, "mtmd_ctx", object())
    monkeypatch.setattr(handler, "_init_mtmd_context", Mock())
    monkeypatch.setattr(handler, "_free_mtmd_resources", Mock())
    monkeypatch.setattr(handler, "_is_text_chunk", lambda kind: False)
    monkeypatch.setattr(handler, "_is_image_chunk", lambda kind: True)
    monkeypatch.setattr(multimodal, "_convert_completion_to_chat", lambda result, **kw: result)
    handler._process_mtmd_prompt = Mock(return_value=(
        [1, 2, -9, -9], [(2, 4, object(), 1, -9)], object(), []
    ))
    ctx = SimpleNamespace(
        ctx=object(), has_active_adapters=lambda: False, memory_seq_rm=Mock(return_value=True),
        memory_seq_add=Mock(), memory_can_shift=lambda: True,
        memory_clear=Mock(), synchronize=Mock(),
    )
    llm = SimpleNamespace(
        n_tokens=3, input_ids=np.array([1, 2, 3, 0, 0, 0]),
        _n_ctx=6, n_ctx=lambda: 12, n_ctx_seq=lambda: 6, n_batch=1, n_keep=0,
        _ctx=ctx, is_hybrid=False, _hybrid_cache_mgr=None,
        speculative=None, verbose=False,
        context_params=SimpleNamespace(no_perf=True),
        _prefilled_prompt=(1, 2, 3), _restored_logits=object(),
        _last_eval_output_start=2, _last_eval_output_count=1,
        longest_token_prefix=Llama.longest_token_prefix,
        create_completion=Mock(return_value="completed"),
    )
    llm.reset = Mock(side_effect=lambda: Llama.reset(llm))
    llm._memory_seq_rm_or_raise = lambda *args: Llama._memory_seq_rm_or_raise(llm, *args)
    llm._mark_prefilled_prompt = Mock()

    def evaluate(mtmd, ctx, chunk, pos, seq, batch, logits, output):
        output._obj.value = pos.value + 2
        return 0

    def tokens(chunk, count):
        count._obj.value = len(chunk)
        return chunk

    backend = SimpleNamespace(
        mtmd_input_chunk_get_tokens_text=tokens,
        mtmd_input_chunk_get_n_tokens=lambda chunk: 2,
        mtmd_input_chunk_get_n_pos=lambda chunk: 2,
        mtmd_helper_eval_chunk_single=Mock(side_effect=evaluate),
    )
    monkeypatch.setattr(handler, "_mtmd_cpp", backend)
    yield handler, llm, backend


@pytest.fixture
def chat_tokenizer(chat_prefill):
    from llama_cpp import mtmd_cpp

    handler, llm, backend = chat_prefill
    handler.media_marker = "<__media__>"
    handler.mtmd_bos_token, handler.mtmd_eos_token = "<bos>", "<eos>"
    llm._model = SimpleNamespace(get_add_bos=lambda: True, get_add_eos=lambda: True)
    backend.mtmd_input_text = mtmd_cpp.mtmd_input_text
    backend.mtmd_bitmap_p_ctypes = mtmd_cpp.mtmd_bitmap_p_ctypes
    observed = []

    def tokenize(ctx, output, input_ptr, bitmap_array, count):
        inp = ctypes.cast(input_ptr, ctypes.POINTER(mtmd_cpp.mtmd_input_text)).contents
        observed.append((ctypes.string_at(inp.text, inp.text_len), inp.add_special,
                         inp.parse_special, count))
        return 0

    backend.mtmd_tokenize = Mock(side_effect=tokenize)
    return handler, llm, observed


@pytest.mark.parametrize("with_media", [False, True])
def test_full_chat_tokenization_keeps_special_tokens_across_turns(chat_tokenizer, with_media):
    from llama_cpp import mtmd_cpp

    handler, llm, observed = chat_tokenizer
    bitmaps = [mtmd_cpp.mtmd_bitmap_p_ctypes(1)] if with_media else []
    text = "user: " + (handler.media_marker if with_media else "hello")
    chunks = object()
    for n_tokens, prompt in ((0, text), (3, text + "\nassistant: hello\nuser: again")):
        llm.n_tokens = n_tokens
        assert handler._mtmd_tokenize(llm, prompt, bitmaps, chunks) is chunks
        assert llm.n_tokens == n_tokens
    # Both calls describe a full chat, even when the decoder already holds history.
    assert observed == [(prompt.encode(), True, True, len(bitmaps)) for prompt in
                        (text, text + "\nassistant: hello\nuser: again")]
    handler._mtmd_cpp.mtmd_tokenize.side_effect = [1, 2]
    for hint in ("marker count mismatch", "audio is long enough"):
        with pytest.raises(ValueError, match=hint):
            handler._mtmd_tokenize(llm, text, bitmaps, chunks)


@pytest.mark.parametrize("add_bos, add_eos", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("whitespace", ["", " \n"])
def test_auto_special_tokens_preserve_inner_turn_boundaries(chat_tokenizer, add_bos, add_eos, whitespace):
    handler, llm, observed = chat_tokenizer
    llm._model.get_add_bos = lambda: add_bos
    llm._model.get_add_eos = lambda: add_eos
    middle = "user: hello<eos>assistant: answer<eos>user: <bos>quoted"
    text = whitespace + "<bos>" + middle + "<eos>" + whitespace
    handler._mtmd_tokenize(llm, text, chunks=object())
    expected = whitespace + ("" if add_bos else "<bos>") + middle + ("" if add_eos else "<eos>") + whitespace
    assert observed == [(expected.encode(), True, True, 0)]


@pytest.mark.parametrize("handler_name", [
    "MTMDChatHandler", "GenericMTMDChatHandler", "Llava15ChatHandler", "ObsidianChatHandler",
    "MoondreamChatHandler", "Llava16ChatHandler", "NanoLlavaChatHandler", "Llama3VisionAlphaChatHandler",
    "MiniCPMv26ChatHandler", "MiniCPMv45ChatHandler", "MiniCPMV46ChatHandler", "Gemma3ChatHandler",
    "Gemma4ChatHandler", "GLM41VChatHandler", "GLM46VChatHandler", "GraniteDoclingChatHandler",
    "LFM2VLChatHandler", "LFM25VLChatHandler", "PaddleOCRChatHandler", "Qwen25VLChatHandler",
    "Qwen3ASRChatHandler", "Qwen3VLChatHandler", "Qwen35ChatHandler", "Step3VLChatHandler",
])
@pytest.mark.parametrize("generation", [False, True])
def test_builtin_templates_do_not_duplicate_auto_boundaries(chat_tokenizer, handler_name, generation):
    from llama_cpp import llama_multimodal as multimodal

    handler, llm, observed = chat_tokenizer
    cls = getattr(multimodal, handler_name)
    handler._change_chat_template(cls.CHAT_FORMAT)
    handler.extra_template_arguments.update({name: value for name, value in vars(cls).items()
                                            if name.endswith("_TOKEN") and isinstance(value, str)})
    text = handler._render_mtmd_prompt(messages=[
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "answer"},
    ], add_generation_prompt=generation)
    handler._mtmd_tokenize(llm, text, chunks=object())
    normalized = observed[0][0].decode()
    assert not normalized.startswith("<bos>")
    assert not normalized.endswith("<eos>")
    # Removing an outer copy must leave all internal turn delimiters intact.
    assert normalized == text.removeprefix("<bos>").removesuffix("<eos>")


@pytest.mark.parametrize("template", ["dedicated", "embedded", "vendor"])
def test_qwen3_asr_preserves_transcript_history(make_handler, template):
    if template == "dedicated":
        handler = make_handler("Qwen3ASRChatHandler")
    else:
        legacy = template == "embedded"
        content = "message['content']" if legacy else "message.content"
        reasoning = "" if legacy else (
            "{% if message.reasoning_content %}{{ message.reasoning_content + '<asr_text>' }}{% endif %}"
        )
        chat_format = (
            "{% for message in messages %}{{ '<|im_start|>' + message.role + '\\n' }}"
            + reasoning + "{{ " + content + " + '<|im_end|>\\n' }}"
            "{% endfor %}{{ '<|im_start|>assistant\\n' }}"
        )
        handler = make_handler("GenericMTMDChatHandler", chat_format=chat_format)
        metadata = {"general.basename": "Qwen3-ASR"} if legacy else {}
        handler._ensure_chat_template(SimpleNamespace(metadata=metadata))
    assert handler._uses_qwen3_asr_output
    handler.mtmd_bos_token = handler.mtmd_eos_token = ""
    handler.media_marker = "<__media__>"
    handler.is_support_audio = True
    messages = [
        {"role": "system", "content": "Transcribe."},
        {"role": "user", "content": [{"type": "audio_url", "audio_url": "first.wav"}]},
        {"role": "assistant", "reasoning_content": "language English", "content": "Hello"},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"format": "wav", "data": "YQ=="}}]},
    ]
    handler._media_kind = Mock(wraps=handler._media_kind)
    prepared, media_items = handler._prepare_media_messages(messages)
    prompt = handler._render_and_replace_media(prepared, media_items)
    assert handler._media_kind.call_count == 2
    assert [item["url"] for item in media_items] == ["first.wav", "data:audio/wav;base64,YQ=="]
    assert isinstance(messages[1]["content"], list)
    assert prompt == (
        "<|im_start|>system\nTranscribe.<|im_end|>\n"
        "<|im_start|>user\n<__media__><|im_end|>\n"
        "<|im_start|>assistant\nlanguage English<asr_text>Hello<|im_end|>\n"
        "<|im_start|>user\n<__media__><|im_end|>\n"
        "<|im_start|>assistant\n"
    )


@pytest.mark.parametrize("part, error", [
    ({"image": "a", "type": "video_url"}, "multiple media types"),
    ({"input_audio": {"data": "YQ==", "format": "flac"}}, "input_audio.format"),
    ({"video_url": {}}, "missing video url/data"),
])
def test_media_part_validation(make_handler, part, error):
    handler = make_handler()
    handler.is_support_audio = handler.is_support_video = True
    with pytest.raises(ValueError, match=error):
        handler._prepare_media_messages([{"role": "user", "content": [part]}])


@pytest.mark.parametrize("asr, collector, operation", [
    (False, "super", "rewrite-all"), (False, "custom", "rewrite-all"),
    (True, "custom", "rewrite-all"), (True, "custom", "keep-last"),
    (True, "custom", "rewrite-last"), (True, "super", "keep-last"),
    (True, "super", "rewrite-last"), (True, "subset", "rewrite-last"),
])
def test_media_collector_preserves_source_and_parses_once(tmp_path, asr, collector, operation):
    from llama_cpp.llama_multimodal import GenericMTMDChatHandler

    class CustomHandler(GenericMTMDChatHandler):
        def _get_media_items(self, messages):
            """Collect standard or custom clips and optionally filter or rewrite them."""
            if collector == "custom":
                items = [{"type": "audio", "url": part["clip"]} for msg in messages
                         for part in msg["content"] if "clip" in part]
                if operation == "rewrite-last":
                    items[-1]["_mtmd_source"] = (1, 1)
            else:
                items = super()._get_media_items(messages[1:] if collector == "subset" else messages)
            if operation != "rewrite-all":
                items = items[-1:]
            if operation == "keep-last":
                return items
            return [{**item, "url": f"cache/{i}.wav"} for i, item in enumerate(items)]

    key = "clip" if collector == "custom" else "audio_url"
    first = "skip.wav" if collector == "custom" else "use.wav"
    messages = [{"role": "user", "content": [{key: first}, {"text": "first"}]},
                {"role": "user", "content": [{"text": "then"}, {key: "use.wav"}]}]
    template = "{% for message in messages %}{{ message.content + '|' }}{% endfor %}"
    with CustomHandler(template, str(tmp_path), verbose=False) as handler:
        handler._change_chat_template(template)
        handler.mtmd_bos_token = handler.mtmd_eos_token = ""
        handler.media_marker = "<__media__>"
        handler.is_support_audio, handler._uses_qwen3_asr_output = True, asr
        urls = {"rewrite-all": ["cache/0.wav", "cache/1.wav"], "keep-last": ["use.wav"],
                "rewrite-last": ["cache/0.wav"]}[operation]
        expected = [{"type": "audio", "url": url} for url in urls]
        if operation == "rewrite-all":
            assert handler._get_media_items(messages) == expected

        handler._get_media_items = Mock(wraps=handler._get_media_items)
        handler._media_kind = Mock(wraps=handler._media_kind)
        handler._media_item = Mock(wraps=handler._media_item)
        prepared, items = handler._prepare_media_messages(messages)
        handler._get_media_items.assert_called_once()
        assert handler._get_media_items.call_args.args[0] is messages
        parsed = {"super": 2, "subset": 1, "custom": 0}[collector]
        assert (handler._media_kind.call_count, handler._media_item.call_count) == (2 * parsed, parsed)
        assert items == expected
        if asr:
            prompt = handler._render_and_replace_media(prepared, items)
            assert prompt == ("<__media__>" if operation == "rewrite-all" else "") + "first|then<__media__>|"
        else:
            assert prepared is messages


def test_qwen3_asr_separates_language_from_transcript(chat_prefill, monkeypatch):
    from llama_cpp import llama_multimodal as multimodal
    from llama_cpp.llama_chat_format import _convert_completion_to_chat

    handler, llm, _ = chat_prefill
    handler._uses_qwen3_asr_output = True
    monkeypatch.setattr(multimodal, "_convert_completion_to_chat", _convert_completion_to_chat)
    fields = ("reasoning_content", "content")

    def completion(text, finish=None):
        return dict(id="test", created=0, model="qwen3-asr",
                    choices=[dict(text=text, finish_reason=finish, logprobs=None)])

    for parts, reasoning, content in [
        (["lan", "guage English<as", "r_text>Hello", " world"], "language English", "Hello world"),
        (["language None<asr_text>"], "language None", ""),
        (["language Eng", "lish<asr_"], "", "language English<asr_"),
        (["Hello", " world"], "", "Hello world"),
    ]:
        llm.create_completion.return_value = dict(completion("".join(parts), "stop"), usage={})
        message = handler(llama=llm, messages=[])["choices"][0]["message"]
        llm.create_completion.return_value = iter([*(completion(part) for part in parts), completion("", "stop")])
        chunks = [chunk["choices"][0] for chunk in handler(llama=llm, messages=[], stream=True)]
        assert chunks[0]["delta"]["role"] == "assistant" and chunks[-1]["finish_reason"] == "stop"
        streamed = tuple("".join(choice["delta"].get(key, "") for choice in chunks) for key in fields)
        assert streamed == (message.get("reasoning_content", ""), message["content"]) == (reasoning, content)


@pytest.mark.parametrize("failure", ["rollback", "shift", "helper", "position", "position-in-context", "interrupt", "slots", "video-slots"])
def test_chat_prefill_failure_resets_state_and_releases_media(chat_prefill, failure):
    handler, llm, backend = chat_prefill
    evaluate = backend.mtmd_helper_eval_chunk_single.side_effect
    if failure in ("rollback", "shift"):
        llm._ctx.memory_seq_rm.return_value = False
    if failure == "shift":
        llm.n_tokens = 6
        llm.input_ids[:] = [1, 2, 3, 4, 5, 6]
        handler._process_mtmd_prompt.return_value = (
            [1, 2, 3, 4, 5, 6, -9, -9], [(6, 8, object(), 1, -9)], object(), []
        )
    elif failure == "helper":
        backend.mtmd_helper_eval_chunk_single.side_effect = lambda *args: -1
    elif failure in ("slots", "video-slots"):
        backend.mtmd_helper_eval_chunk_single.side_effect = lambda *args: 1
    elif failure in ("position", "position-in-context"):
        def invalid_position(*args):
            args[-1]._obj.value = 7 if failure == "position" else 3
            return 0
        backend.mtmd_helper_eval_chunk_single.side_effect = invalid_position
    elif failure == "interrupt":
        backend.mtmd_helper_eval_chunk_single.side_effect = KeyboardInterrupt

    match = "expected 4" if failure == "position-in-context" else None
    handler.is_support_video = True
    video = failure == "video-slots"
    messages = [{"role": "user", "content": [{"type": "video", "video": "clip.mp4"}]}] if video else []
    with pytest.raises((RuntimeError, ValueError, KeyboardInterrupt), match=match) as exc_info:
        handler(llama=llm, messages=messages)
    if failure in ("slots", "video-slots"):
        error = str(exc_info.value)
        assert all(part in error for part in ("Media evaluation failed", "error code 1", "media_tokens=2", "n_ctx_seq=6"))
        assert ("video_fps_target" in error) is video
        assert ("chat_handler_kwargs" in error) is video
    llm.reset.assert_called_once()
    llm._ctx.synchronize.assert_called_once()
    assert llm.n_tokens == 0 and llm._last_eval_output_count == 0
    assert llm._prefilled_prompt is None and llm._restored_logits is None
    llm._ctx.memory_seq_add.assert_not_called()
    llm.create_completion.assert_not_called()
    handler._free_mtmd_resources.assert_called_once()

    # Retry on the same handler/context after a partially committed request.
    llm._ctx.memory_seq_rm.return_value = True
    backend.mtmd_helper_eval_chunk_single.side_effect = evaluate
    handler._process_mtmd_prompt.return_value = (
        [-9, -9], [(0, 2, object(), 1, -9)], object(), []
    )
    assert handler(llama=llm, messages=[]) == "completed"
    assert llm.n_tokens == 2
    assert llm.create_completion.call_args.kwargs["prompt"] == [-9, -9]
    llm._mark_prefilled_prompt.assert_called_once()
    assert handler._free_mtmd_resources.call_count == 2


@pytest.mark.parametrize("handler_name", [
    "MiniCPMv45ChatHandler", "GLM41VChatHandler", "GLM46VChatHandler",
    "GraniteDoclingChatHandler", "LFM2VLChatHandler", "PaddleOCRChatHandler",
    "Qwen25VLChatHandler", "Qwen3ASRChatHandler", "Qwen3VLChatHandler", "Qwen35ChatHandler",
])
def test_handlers_preserve_ledger_for_base_cache_matching(make_handler, monkeypatch, handler_name):
    import numpy as np
    from llama_cpp import llama_multimodal as multimodal

    handler = make_handler(handler_name)
    llm = SimpleNamespace(input_ids=np.array([1, -9, -9, 2]))
    seen = []
    monkeypatch.setattr(multimodal.MTMDChatHandler, "__call__",
                        lambda self, **kwargs: seen.append(kwargs["llama"].input_ids.tolist()))
    handler(llama=llm, messages=[])
    assert seen == [[1, -9, -9, 2]]


@pytest.mark.parametrize("mode, embedding_rows", [
    ("plain", 2), ("hybrid", 2), ("shift", 2),
    ("partial", 2), ("hybrid-partial", 2), ("plain", 4),
])
def test_chat_prefill_success_hands_off_rebuilt_prompt(chat_prefill, mode, embedding_rows):
    handler, llm, backend = chat_prefill
    expected = [1, 2, -9, -9]
    # Embedding rows may exceed the two positions occupied by this media chunk.
    backend.mtmd_input_chunk_get_n_tokens = lambda chunk: embedding_rows
    if "partial" in mode:
        llm.input_ids[:4] = expected
        llm.n_tokens = 4
    if mode == "shift":
        llm.n_tokens = 6
        llm.input_ids[:] = [1, 2, 3, 4, 5, 6]
        handler._process_mtmd_prompt.return_value = (
            [1, 2, 3, 4, 5, 6, -9, -9], [(6, 8, object(), 1, -9)], object(), []
        )
        expected = [4, 5, 6, -9, -9]
    if mode.startswith("hybrid"):
        llm.is_hybrid = True
        llm._hybrid_cache_mgr = SimpleNamespace(
            max_checkpoints=2, clear=Mock(), save_checkpoint=Mock(),
            find_best_checkpoint=Mock(return_value=SimpleNamespace(pos=2)),
            restore_checkpoint=Mock(return_value=True),
        )
    items = [{"type": "image", "url": "custom.png"}]
    handler._get_media_items = Mock(return_value=items)
    message = {"role": "user", "content": [{"attachment": "custom.png"}]}
    assert handler(llama=llm, messages=[message]) == "completed"
    handler._get_media_items.assert_called_once()
    assert handler._get_media_items.call_args.args[0][-1] is message
    assert handler._process_mtmd_prompt.call_args.kwargs["media_items"] is items
    assert llm.n_tokens == len(expected)
    assert llm.create_completion.call_args.kwargs["prompt"] == expected
    llm._mark_prefilled_prompt.assert_called_once()
    llm.reset.assert_not_called()
    handler._free_mtmd_resources.assert_called_once()
    if mode == "shift":
        llm._ctx.memory_seq_add.assert_called_once_with(0, 3, 6, -3)
    if mode.startswith("hybrid"):
        llm._hybrid_cache_mgr.clear.assert_not_called()
        llm._hybrid_cache_mgr.save_checkpoint.assert_called_once()
    if "partial" in mode:
        assert backend.mtmd_helper_eval_chunk_single.call_args.args[3].value == 2
        if mode.startswith("hybrid"):
            llm._hybrid_cache_mgr.find_best_checkpoint.assert_called_once_with([1, 2], seq_id=0)
        else:
            llm._ctx.memory_seq_rm.assert_called_once_with(0, 2, -1)


def test_chat_media_prefill_and_generation_share_options(chat_prefill, monkeypatch):
    from llama_cpp import Llama, llama_chat_format, llama_multimodal

    handler, llm, backend = chat_prefill
    llm.chat_handler = handler
    llm._require_model_operation = Mock()
    llm._apply_eval_adapters = Mock()
    llm.eval = Mock()
    events = Mock()
    events.attach_mock(llm._apply_eval_adapters, "adapters")
    events.attach_mock(backend.mtmd_helper_eval_chunk_single, "image")
    handler._process_mtmd_prompt.return_value = (
        [-9, -9, 8], [(0, 2, object(), 1, -9), (2, 3, [8], 0, None)], object(), []
    )
    handler._is_text_chunk = lambda kind: kind == 0
    options = dict(penalty_last_n=-1, dynatemp_range=0.25, dynatemp_exponent=1.5,
                   min_keep=3, grammar_lazy=True, active_loras=[{"name": "a"}], control_vector={"data": [1.]})
    messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "prefix"}]
    assert Llama.create_chat_completion(llm, messages=messages, assistant_prefill=True,
                                        add_generation_prompt=False, chat_template_kwargs={"enable_thinking": False},
                                        **options) == "completed"
    prompt = handler._process_mtmd_prompt.call_args.kwargs
    assert prompt["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in llm.create_completion.call_args.kwargs
    assert prompt["assistant_prefix"] == "prefix" and not prompt["add_generation_prompt"]
    assert prompt["messages"][-1]["role"] == "user" and len(messages) == 2
    llm.reset.assert_called_once()
    assert [c[0] for c in events.mock_calls][:2] == ["adapters", "image"]
    llm._apply_eval_adapters.assert_called_once_with(options["active_loras"], options["control_vector"])
    llm.eval.assert_called_once_with([8], active_loras=options["active_loras"], control_vector=options["control_vector"])
    assert {k: llm.create_completion.call_args.kwargs[k] for k in options} == options

    monkeypatch.setattr(llama_multimodal, "_convert_completion_to_chat", llama_chat_format._convert_completion_to_chat)
    llm.create_completion.return_value = dict(id="1", created=0, model="test", usage={},
        choices=[dict(text="why[/r]answer", logprobs=None, finish_reason="stop")])
    for mode, expected in (("deepseek", ("why", "answer")), ("auto", (None, "why[/r]answer"))):
        response = Llama.create_chat_completion(
            llm, messages[:1], reasoning_format=mode, reasoning_start="[r]",
            reasoning_end="[/r]", reasoning_start_in_prompt=True,
        )
        message = response["choices"][0]["message"]
        assert (message.get("reasoning_content"), message["content"]) == expected
        assert "reasoning_format" not in llm.create_completion.call_args.kwargs


@pytest.mark.parametrize("restore", [True, False])
def test_media_checkpoint_restores_before_rewritten_assistant_suffix(chat_prefill, monkeypatch, restore):
    handler, llm, backend = chat_prefill
    llm.is_hybrid = True
    llm.n_tokens = 5
    llm.input_ids[:5] = [1, 2, -9, -9, 7]
    llm._hybrid_cache_mgr = SimpleNamespace(
        max_checkpoints=4, clear=Mock(), save_checkpoint=Mock(),
        find_best_checkpoint=Mock(return_value=None), restore_checkpoint=Mock(),
    )
    media_cache = SimpleNamespace(find_best_checkpoint=Mock(return_value=SimpleNamespace(pos=4)),
                                 restore_checkpoint=Mock(return_value=restore), save_checkpoint=Mock())
    monkeypatch.setattr(handler, "_get_media_checkpoint_cache", lambda llama: media_cache)
    monkeypatch.setattr(handler, "_is_text_chunk", lambda kind: kind == 0)
    handler._process_mtmd_prompt.return_value = (
        [1, 2, -9, -9, 8], [(0, 2, [1, 2], 0, None), (2, 4, object(), 1, -9),
                             (4, 5, [8], 0, None)], object(), [],
    )

    def evaluate(text):
        llm.input_ids[llm.n_tokens:llm.n_tokens + len(text)] = text
        llm.n_tokens += len(text)

    llm.eval = Mock(side_effect=evaluate)
    assert handler(llama=llm, messages=[]) == "completed"
    media_cache.find_best_checkpoint.assert_called_once_with([1, 2, -9, -9], seq_id=0)
    llm._hybrid_cache_mgr.restore_checkpoint.assert_not_called()
    assert llm.create_completion.call_args.kwargs["prompt"] == [1, 2, -9, -9, 8]
    if restore:
        backend.mtmd_helper_eval_chunk_single.assert_not_called()
        llm.eval.assert_called_once_with([8])
        llm.reset.assert_not_called()
    else:
        llm.reset.assert_called_once()
        backend.mtmd_helper_eval_chunk_single.assert_called_once()
        media_cache.save_checkpoint.assert_called_once_with(4, [1, 2, -9, -9], seq_id=0)


@pytest.mark.parametrize("enabled, hybrid, qwen", [(True, True, True), (False, True, True),
                                                  (True, False, True), (True, True, False)])
def test_generic_media_checkpoint_lifecycle(tmp_path, monkeypatch, enabled, hybrid, qwen):
    from llama_cpp import llama_cache, llama_multimodal

    created = []
    def cache_factory(ctx, **kwargs):
        cache = SimpleNamespace(_context_ref=None, on_device=kwargs["on_device"], clear=Mock(), close=Mock())
        created.append((ctx, kwargs, cache))
        return cache

    monkeypatch.setattr(llama_cache, "HybridCheckpointCache", cache_factory)
    handler = llama_multimodal.GenericMTMDChatHandler(chat_format="hello", mmproj_path=str(tmp_path), verbose=False)
    handler._qwen_vision_template = qwen
    ctx = SimpleNamespace(ctx=object())
    ctx._register_checkpoint_cache = lambda cache: setattr(cache, "_context_ref", lambda: ctx)
    llm = SimpleNamespace(_ctx=ctx, is_hybrid=hybrid, speculative=None,
                          _hybrid_cache_mgr=SimpleNamespace(max_checkpoints=4 if enabled else 0, on_device=False))
    try:
        cache = handler._get_media_checkpoint_cache(llm)
        if enabled and hybrid and qwen:
            assert cache is handler._get_media_checkpoint_cache(llm)
            assert len(created) == 1
            assert created[0][1]["max_checkpoints"] == 1
            assert created[0][1]["on_device"] is True
            llm._hybrid_cache_mgr.max_checkpoints = 0
            assert handler._get_media_checkpoint_cache(llm) is None
            cache.clear.assert_called_once()
        else:
            assert cache is None and not created
    finally:
        handler.close()
    if created:
        created[0][2].close.assert_called_once()


@pytest.fixture
def media_checkpoint(make_handler, monkeypatch):
    import numpy as np
    from llama_cpp import llama_cpp as lib
    from llama_cpp._internals import LlamaContext
    from llama_cpp.llama_cache import HybridCheckpointCache

    native = {}
    for name, result in (("state_seq_get_size_ext", 4), ("state_seq_get_data_ext", 4),
                         ("state_seq_set_data_ext", 4), ("get_memory", object()),
                         ("memory_seq_pos_min", 0), ("memory_seq_pos_max", 2),
                         ("memory_seq_rm", True)):
        native[name] = Mock(return_value=result)
        monkeypatch.setattr(lib, "llama_" + name, native[name])
    ctx = SimpleNamespace(ctx=object(), _checkpoint_caches=[])
    def register(cache):
        ctx._checkpoint_caches.append(cache)
        cache._context_ref = lambda: ctx
    ctx._register_checkpoint_cache = register
    ctx._invalidate_checkpoints = lambda *a, **kw: LlamaContext._invalidate_checkpoints(ctx, *a, **kw)
    manager = HybridCheckpointCache(ctx.ctx, max_checkpoints=4)
    register(manager)
    handler = make_handler("GenericMTMDChatHandler", chat_format="hello")
    handler._qwen_vision_template = True
    llm = SimpleNamespace(_ctx=ctx, is_hybrid=True, speculative=None, _hybrid_cache_mgr=manager,
                          n_tokens=3, input_ids=np.array([1, -9, -9, 0]))
    yield handler, llm, native
    for cache in ctx._checkpoint_caches:
        cache.close()


@pytest.mark.parametrize("conflict", [None, "manager", "speculative", "peer", "host-peer", "closed-peer"])
def test_media_checkpoint_reserves_only_an_unused_device_slot(media_checkpoint, conflict):
    from llama_cpp.llama_cache import HybridCheckpointCache

    handler, llm, _ = media_checkpoint
    if conflict == "manager":
        llm._hybrid_cache_mgr.on_device = True
    elif conflict == "speculative":
        llm.speculative = object()  # Also exclude engines without process_media().
    elif conflict in ("peer", "host-peer", "closed-peer"):
        peer = HybridCheckpointCache(llm._ctx.ctx, on_device=conflict != "host-peer")
        llm._ctx._register_checkpoint_cache(peer)
        if conflict == "closed-peer":
            peer.close()
    cache = handler._get_media_checkpoint_cache(llm)
    assert cache.on_device is (conflict in (None, "host-peer", "closed-peer"))
    assert handler._get_media_checkpoint_cache(llm) is cache
    assert handler._save_media_checkpoint(llm, cache)
    checkpoint = cache.find_best_checkpoint([1, -9, -9])
    assert checkpoint is not None and cache.restore_checkpoint(checkpoint)


@pytest.mark.parametrize("conflict", ["manager", "speculative", "peer"])
def test_media_checkpoint_mode_change_discards_old_device_snapshot(media_checkpoint, conflict):
    from llama_cpp.llama_cache import HybridCheckpointCache

    handler, llm, native = media_checkpoint
    old = handler._get_media_checkpoint_cache(llm)
    assert handler._save_media_checkpoint(llm, old)
    checkpoint = old.checkpoints[0]
    if conflict == "manager":
        llm._hybrid_cache_mgr.on_device = True
    elif conflict == "speculative":
        llm.speculative = object()
    else:
        peer = HybridCheckpointCache(llm._ctx.ctx, on_device=True)
        llm._ctx._register_checkpoint_cache(peer)
    cache = handler._get_media_checkpoint_cache(llm)
    assert cache is not old and not cache.on_device
    assert old._ctx is None and not old.restore_checkpoint(checkpoint)
    native["state_seq_set_data_ext"].assert_not_called()
    assert handler._save_media_checkpoint(llm, cache)
    llm._hybrid_cache_mgr.on_device = False
    llm.speculative = None
    if conflict == "peer":
        peer.close()
    assert handler._get_media_checkpoint_cache(llm).on_device
    assert cache._ctx is None


@pytest.mark.parametrize("failure", ["size", "export"])
def test_media_checkpoint_device_export_failure_retries_host_once(media_checkpoint, failure):
    from llama_cpp import llama_cpp as lib

    handler, llm, native = media_checkpoint
    if failure == "size":
        native["state_seq_get_size_ext"].side_effect = lambda ctx, seq, flags: (
            0 if flags & lib.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE else 4
        )
    else:
        native["state_seq_get_data_ext"].side_effect = lambda ctx, dst, size, seq, flags: (
            0 if flags & lib.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE else size
        )
    device_cache = handler._get_media_checkpoint_cache(llm)
    assert handler._save_media_checkpoint(llm, device_cache)
    host_cache = handler._get_media_checkpoint_cache(llm)
    assert host_cache is not device_cache and not host_cache.on_device
    assert device_cache._ctx is None
    assert host_cache.restore_checkpoint(host_cache.checkpoints[0])
    assert handler._save_media_checkpoint(llm, host_cache)
    flags = [call.args[-1] for call in native["state_seq_get_size_ext"].call_args_list]
    assert [bool(flag & lib.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) for flag in flags] == [True, False, False]
    native["state_seq_get_data_ext"].return_value = 0
    native["state_seq_get_data_ext"].side_effect = None
    assert not handler._save_media_checkpoint(llm, host_cache)
    assert native["state_seq_get_size_ext"].call_count == 4


def test_media_checkpoint_context_change_resets_device_failure(media_checkpoint):
    handler, llm, _ = media_checkpoint
    old = handler._get_media_checkpoint_cache(llm)
    handler._media_checkpoint_device_failed = True
    new_context = SimpleNamespace(ctx=object())
    new_context._register_checkpoint_cache = lambda cache: setattr(cache, "_context_ref", lambda: new_context)
    llm._ctx = new_context
    cache = handler._get_media_checkpoint_cache(llm)
    assert cache is not old and old._ctx is None
    assert cache.on_device and not handler._media_checkpoint_device_failed
    assert cache._ctx is new_context.ctx


@pytest.mark.parametrize("overwrite", ["peer-save", "context-export"])
def test_media_device_snapshot_survives_host_save_but_not_slot_overwrite(media_checkpoint, overwrite):
    from llama_cpp import llama_cpp as lib
    from llama_cpp._internals import LlamaContext
    from llama_cpp.llama_cache import HybridCheckpointCache

    handler, llm, native = media_checkpoint
    cache = handler._get_media_checkpoint_cache(llm)
    assert handler._save_media_checkpoint(llm, cache)
    checkpoint = cache.checkpoints[0]
    assert llm._hybrid_cache_mgr.save_checkpoint(3, [1, -9, -9])
    assert cache.find_best_checkpoint([1, -9, -9]) is checkpoint
    if overwrite == "peer-save":
        peer = HybridCheckpointCache(llm._ctx.ctx, on_device=True)
        llm._ctx._register_checkpoint_cache(peer)
        assert peer.save_checkpoint(3, [1, -9, -9])
    else:
        llm._ctx._assert_ctx = lambda: None
        LlamaContext.get_state_seq_data_ext(
            llm._ctx, (ctypes.c_uint8 * 4)(), 4, 0,
            lib.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | lib.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE,
        )
    assert cache.find_best_checkpoint([1, -9, -9]) is None
    assert not cache.restore_checkpoint(checkpoint)
    assert llm._hybrid_cache_mgr.checkpoints
    native["state_seq_set_data_ext"].assert_not_called()


@pytest.mark.parametrize("failure", [None, "encode", "decode", "callback", "interrupt", "overflow", "media-overflow"])
def test_chat_prefill_mtp_callback_and_cleanup(chat_prefill, failure):
    module = importlib.import_module("llama_cpp.mtmd_cpp")
    handler, llm, backend = chat_prefill
    embeddings = (ctypes.c_float * 4)(1, 2, 3, 4)
    positions = (ctypes.c_int32 * 8)(0, 0, 0, 1, 0, 1, 0, 0)
    received = []

    def process_media(batch):
        received.append((batch.n_tokens, batch.n_embd, batch.n_pos,
                         list(batch.embd[:4]), list(batch.pos[:8])))
        if failure == "callback":
            raise RuntimeError("MTP callback failed")
        if failure == "interrupt":
            raise KeyboardInterrupt

    llm.speculative = SimpleNamespace(supports_predecoded_media=True,
                                     process_media=process_media, clear=Mock())
    llm.is_hybrid = True
    llm._hybrid_cache_mgr = SimpleNamespace(max_checkpoints=2, clear=Mock(),
                                          save_checkpoint=Mock(), find_best_checkpoint=Mock())
    handler._process_mtmd_prompt.return_value = (
        [-9, -9], [(0, 2, object(), 1, -9)], object(), []
    )
    if failure == "overflow":
        handler._process_mtmd_prompt.return_value = (
            [-9] * 7, [(0, 7, object(), 1, -9)], object(), []
        )
    if failure == "media-overflow":
        backend.mtmd_input_chunk_get_n_tokens = lambda chunk: 7
    backend.mtmd_encode_chunk = Mock(return_value=1 if failure == "encode" else 0)
    backend.mtmd_get_output_embd = Mock(return_value=embeddings)
    backend.mtmd_helper_post_decode_callback = module.mtmd_helper_post_decode_callback

    def decode(mtmd, ctx, chunk, embd, pos, seq, batch_size, output, callback, data):
        # Invoke the real ctypes trampoline, including exception transport.
        view = module.mtmd_helper_embd_batch(2, embd, 2, positions, 4, 0)
        result = callback(ctypes.byref(view), data)
        output._obj.value = 2
        return result or (1 if failure == "decode" else 0)

    backend.mtmd_helper_decode_image_chunk = Mock(side_effect=decode)
    if failure is None:
        assert handler(llama=llm, messages=[]) == "completed"
        assert llm.create_completion.call_args.kwargs["prompt"] == [-9, -9]
        assert llm.reset.call_count == 1
        llm._mark_prefilled_prompt.assert_called_once()
    else:
        with pytest.raises((ValueError, RuntimeError, KeyboardInterrupt)):
            handler(llama=llm, messages=[])
        assert llm.n_tokens == 0 and llm.reset.call_count == 2
        llm.create_completion.assert_not_called()
    if failure not in ("encode", "overflow", "media-overflow"):
        assert received == [(2, 2, 4, [1, 2, 3, 4], list(positions))]
    else:
        backend.mtmd_helper_decode_image_chunk.assert_not_called()
    backend.mtmd_helper_eval_chunk_single.assert_not_called()
    llm._ctx.memory_seq_rm.assert_not_called()
    llm._hybrid_cache_mgr.find_best_checkpoint.assert_not_called()
    llm._hybrid_cache_mgr.save_checkpoint.assert_not_called()
    assert llm.speculative.clear.call_count == llm.reset.call_count
    handler._free_mtmd_resources.assert_called_once()


@pytest.fixture
def mtmd():
    return importlib.import_module("llama_cpp.mtmd_cpp")


@pytest.fixture
def native_chunks(mtmd):
    chunks = mtmd.mtmd_test_create_input_chunks()
    assert chunks
    try:
        yield chunks
    finally:
        mtmd.mtmd_input_chunks_free(chunks)


VIDEO_DEFAULTS = dict(fps_target=4.0, ffmpeg_bin_dir=None, timestamp_interval_ms=5000,
                      no_soundtrack=False, decoder=None, no_pixel_aspect=False)


@pytest.mark.parametrize("name, expected, free", [
    ("mtmd_helper_video_init_params", VIDEO_DEFAULTS, None),
    ("mtmd_helper_init_opt", {"audio_resample_sinc": False,
                              **{"video_params." + key: value for key, value in VIDEO_DEFAULTS.items()}}, None),
    ("mtmd_audio_stream_params", dict(step_ms=320, prompt=None, n_prompt=0), "mtmd_audio_stream_free"),
    ("mtmd_gen_state_params", dict(seed=0xFFFFFFFF), "mtmd_gen_state_free"),
    ("mtmd_helper_gen_audio_inp", dict(stream=False, seq_id=0, prompt=None, prompt_len=0,
                                     n_past=0, out_mode=0, speaker_ref=None, speaker_ref_text=None, lang=None,
                                     top_k=50, top_p=1.0, temp=-1.0, seed=0xFFFFFFFF,
                                     speed=1.0, loudness=0.0, cfg_scale=0.0, flow_steps=0, out_type=1), None),
])
def test_mtmd_parameter_defaults(mtmd, name, expected, free):
    default = getattr(mtmd, name + "_default")
    if getattr(default, "__ctypes_optional__", False):
        pytest.skip(f"This libmtmd does not provide {name}")
    if name == "mtmd_helper_video_init_params":
        assert getattr(mtmd, name)._fields_ == [
            ("fps_target", ctypes.c_float), ("ffmpeg_bin_dir", ctypes.c_char_p),
            ("timestamp_interval_ms", ctypes.c_int64), ("no_soundtrack", ctypes.c_bool),
            ("decoder", ctypes.POINTER(mtmd.mtmd_helper_video_decoder)), ("no_pixel_aspect", ctypes.c_bool),
        ]
    elif name == "mtmd_helper_init_opt":
        assert getattr(mtmd, name)._fields_ == [
            ("video_params", mtmd.mtmd_helper_video_init_params), ("audio_resample_sinc", ctypes.c_bool),
        ]
    params = default()
    for field, expected_value in expected.items():
        actual = attrgetter(field)(params)
        if isinstance(actual, ctypes._Pointer) and not actual:
            actual = None
        assert actual == expected_value, field
    if free:
        getattr(mtmd, free)(None)


@pytest.mark.parametrize("failure", ["missing-callback", "open", "stream-info"])
def test_mtmd_custom_video_decoder_failure_cleanup(mtmd, failure):
    ptr = ctypes.POINTER
    for name, result, args in (
        ("open", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p, ptr(ctypes.c_uint8),
                                  ctypes.c_size_t, ptr(mtmd.mtmd_helper_video_stream_info)]),
        ("start", ctypes.c_bool, [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ptr(ctypes.c_bool)]),
        ("read_frame", ctypes.c_bool, [ctypes.c_void_p, ptr(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_uint32]),
        ("read_audio", ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int, ptr(ctypes.c_size_t)]),
        ("close", None, [ctypes.c_void_p]),
    ):
        callback = getattr(mtmd, "mtmd_helper_video_decoder_" + name)
        assert callback._restype_ is result and list(callback._argtypes_) == args
    calls = []
    state = ctypes.c_int(7)

    @mtmd.mtmd_helper_video_decoder_open
    def open_decoder(user_data, path, buf, size, info):
        calls.append("open")
        assert user_data == ctypes.addressof(state) and path == b"custom"
        assert not buf and size == 0
        # Invalid stream dimensions make native initialization fail before using a model.
        assert info.contents.n_frames == -1 and info.contents.duration == -1
        return None if failure == "open" else ctypes.addressof(state)

    @mtmd.mtmd_helper_video_decoder_read_frame
    def read_frame(*args):
        calls.append("frame")
        return False

    @mtmd.mtmd_helper_video_decoder_close
    def close_decoder(handle):
        assert handle == ctypes.addressof(state)
        calls.append("close")

    decoder = mtmd.mtmd_helper_video_decoder(
        open=open_decoder, close=close_decoder, user_data=ctypes.addressof(state),
    )
    if failure != "missing-callback":
        decoder.read_frame = read_frame
    params = mtmd.mtmd_helper_video_init_params_default()
    assert not params.decoder
    params.decoder = ctypes.pointer(decoder)
    assert not mtmd.mtmd_helper_video_init(None, b"custom", params)
    assert calls == {"missing-callback": [], "open": ["open"],
                     "stream-info": ["open", "close"]}[failure]

    # Pointer-returning audio callbacks must return a retained address, not a ctypes pointer.
    audio = (ctypes.c_float * 2)(0.25, -0.25)
    @mtmd.mtmd_helper_video_decoder_read_audio
    def read_audio(handle, rate, count):
        assert handle == ctypes.addressof(state) and rate == 16000
        count[0] = 2
        return ctypes.addressof(audio)
    decoder.read_audio = read_audio
    count = ctypes.c_size_t()
    address = decoder.read_audio(ctypes.addressof(state), 16000, ctypes.byref(count))
    assert count.value == 2
    assert ctypes.cast(address, ctypes.POINTER(ctypes.c_float))[:2] == [0.25, -0.25]


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "GIF", "BMP", "audio", "video", "unknown"])
def test_mtmd_media_metadata(mtmd, kind):
    import io
    import wave
    from PIL import Image

    events = []
    @mtmd.mtmd_helper_video_decoder_open
    def open_decoder(user, path, data, size, info):
        events.append("open")
        if kind != "video":
            return None
        info[0] = mtmd.mtmd_helper_video_stream_info(16, 8, 2, 4, 2, stored_width=12, stored_height=6)
        return 1
    @mtmd.mtmd_helper_video_decoder_read_frame
    def read_frame(*args):
        events.append("decode")
        return False
    @mtmd.mtmd_helper_video_decoder_close
    def close_decoder(state):
        events.append("close")
    decoder = mtmd.mtmd_helper_video_decoder(open=open_decoder, read_frame=read_frame, close=close_decoder)
    opt = mtmd.mtmd_helper_init_opt_default()
    opt.video_params.decoder = ctypes.pointer(decoder)
    stream = io.BytesIO()
    if kind in ("JPEG", "PNG", "GIF", "BMP"):
        Image.new("RGB", (13, 7), "red").save(stream, format=kind)
        kind = "image"
    elif kind == "audio":
        with wave.open(stream, "wb") as wav:
            wav.setparams((1, 2, 16000, 8000, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 8000)
    payload = stream.getvalue() or b"custom"
    buffer = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
    meta = mtmd.mtmd_helper_media_meta()
    query = mtmd.mtmd_helper_get_media_meta
    assert query.argtypes == [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                             mtmd.mtmd_helper_init_opt, ctypes.POINTER(type(meta))]
    assert query.restype is ctypes.c_int32
    assert query(buffer, len(buffer), opt, ctypes.byref(meta)) == int(kind == "unknown")
    expected = {"image": (1, 13, 7, 0, -1, -1), "audio": (2, 0, 0, 16000, 0.5, -1),
                "video": (3, 16, 8, 0, 2, 4), "unknown": (0, 0, 0, 0, -1, -1)}[kind]
    assert tuple(getattr(meta, field) for field, _ in meta._fields_) == expected
    assert events == {"image": [], "audio": [], "video": ["open", "close"], "unknown": ["open"]}[kind]
    if kind == "image":
        # Still images decode without a projector or a call to the video decoder.
        result = mtmd.mtmd_helper_bitmap_init_from_buf(None, buffer, len(buffer), False, opt)
        try:
            assert result.bitmap and not result.video_ctx and not events
            assert mtmd.mtmd_bitmap_get_n_bytes(result.bitmap) == 13 * 7 * 3
            assert mtmd.mtmd_bitmap_get_data(result.bitmap)[0] > 240
        finally:
            if result.bitmap:
                mtmd.mtmd_bitmap_free(result.bitmap)
    if kind == "video":
        opt.video_params.no_pixel_aspect = True
        assert query(buffer, len(buffer), opt, ctypes.byref(meta)) == 0
        assert (meta.width, meta.height) == (12, 6)
        assert events == ["open", "close"] * 2


@pytest.mark.parametrize("rate_in,rate_out", [(16000, 16000), (48000, 16000), (16000, 24000), (44100, 16000)])
def test_mtmd_resampler_stream_and_lifetime(mtmd, rate_in, rate_out):
    import numpy as np

    if getattr(mtmd.mtmd_helper_resampler_init, "__ctypes_optional__", False):
        pytest.skip("This libmtmd does not provide the streaming resampler")
    if rate_in == rate_out:
        for rates in ((0, rate_out), (rate_in, 0), (-1, rate_out), (rate_in, -1)):
            assert not mtmd.mtmd_helper_resampler_init(*rates)
        mtmd.mtmd_helper_resampler_free(None)
    samples = np.sin(2 * np.pi * 440 * np.arange(rate_in // 10) / rate_in).astype(np.float32)
    ptr = ctypes.POINTER(ctypes.c_float)

    def resample(chunk_size):
        ctx = mtmd.mtmd_helper_resampler_init(rate_in, rate_out)
        assert ctx
        try:
            chunks = []
            for offset in range(0, len(samples), chunk_size):
                chunk = samples[offset:offset + chunk_size]
                out = ptr()
                count = mtmd.mtmd_helper_resampler_process(ctx, chunk.ctypes.data_as(ptr), len(chunk), ctypes.byref(out))
                assert count >= 0
                if rate_in == rate_out:
                    assert count == len(chunk)
                    assert ctypes.cast(out, ctypes.c_void_p).value == chunk.ctypes.data
                if count:
                    # Copy before the next call or context release invalidates native storage.
                    chunks.append(np.ctypeslib.as_array(out, shape=(count,)).copy())
            out = ptr()
            assert mtmd.mtmd_helper_resampler_process(ctx, samples.ctypes.data_as(ptr), 0, ctypes.byref(out)) == 0
            return np.concatenate(chunks)
        finally:
            mtmd.mtmd_helper_resampler_free(ctx)

    whole, streamed = resample(len(samples)), resample(137)
    assert np.isfinite(streamed).all()
    assert abs(len(streamed) - len(samples) * rate_out / rate_in) < 64
    np.testing.assert_allclose(streamed, whole, rtol=1e-5, atol=1e-6)
    if rate_in == rate_out:
        np.testing.assert_array_equal(streamed, samples)


def test_mtmd_native_audio_helpers(mtmd):
    count = ctypes.c_size_t(17)
    assert not mtmd.mtmd_gen_state_get_ref_codes(None, ctypes.byref(count))
    assert count.value == 0
    assert mtmd.mtmd_helper_gen_audio_max_frames(None) == 0
    buf = ctypes.create_string_buffer(16)
    assert mtmd.mtmd_gen_audio_g2p(None, b"word", buf, len(buf)) == 0
    bitmap = mtmd.mtmd_bitmap_init_from_audio(1, (ctypes.c_float * 1)(0))
    assert bitmap
    try:
        mtmd.mtmd_bitmap_set_transcript(bitmap, b"hello")
        mtmd.mtmd_bitmap_set_transcript(bitmap, None)
    finally:
        mtmd.mtmd_bitmap_free(bitmap)


def test_mtmd_decoder_pos_abi(mtmd, native_chunks):
    position = mtmd.mtmd_decoder_pos
    assert ctypes.sizeof(position) == 16
    assert ctypes.alignment(position) == ctypes.alignment(ctypes.c_uint32)
    assert [getattr(position, field).offset for field in ("t", "x", "y", "z")] == [0, 4, 8, 12]

    # Exercise native struct returns and array writes without loading a model.
    chunk = mtmd.mtmd_input_chunks_get(native_chunks, 1)
    image = mtmd.mtmd_input_chunk_get_tokens_image(chunk)
    assert image
    count = mtmd.mtmd_image_tokens_get_n_tokens(image)
    assert count > 1
    positions = (position * count)()
    mtmd.mtmd_helper_image_get_decoder_pos(image, 7, positions)
    for index, actual in enumerate(positions):
        returned = mtmd.mtmd_image_tokens_get_decoder_pos(image, 7, index)
        expected = (7 + index,) * 4
        assert (actual.t, actual.x, actual.y, actual.z) == expected
        assert (returned.t, returned.x, returned.y, returned.z) == expected


def test_mtmd_chunk_serialization_writable_buffer(mtmd, native_chunks):
    for index in range(mtmd.mtmd_input_chunks_size(native_chunks)):
        chunk = mtmd.mtmd_input_chunks_get(native_chunks, index)
        size = ctypes.c_size_t()
        assert mtmd.mtmd_input_chunk_save(chunk, None, 0, ctypes.byref(size)) == 0
        assert size.value > 0
        # A sentinel also verifies that native serialization respects out_len.
        output = (ctypes.c_uint8 * (size.value + 1))()
        output[-1] = 0xA5
        assert mtmd.mtmd_input_chunk_save(chunk, output, size.value - 1, ctypes.byref(size)) != 0
        assert not any(output[:-1])
        with pytest.raises(ctypes.ArgumentError):
            mtmd.mtmd_input_chunk_save(chunk, b"\0" * size.value, size.value, ctypes.byref(size))
        assert mtmd.mtmd_input_chunk_save(chunk, output, size.value, ctypes.byref(size)) == 0
        assert output[-1] == 0xA5
        restored = mtmd.mtmd_input_chunk_load(bytes(output[:-1]), size.value)
        assert restored
        try:
            for name in ("type", "n_tokens", "n_pos", "id"):
                query = getattr(mtmd, "mtmd_input_chunk_get_" + name)
                assert query(restored) == query(chunk)
        finally:
            mtmd.mtmd_input_chunk_free(restored)


def test_mtmd_helper_post_decode_callback(mtmd):
    user = ctypes.c_int32(11)
    record = Mock(return_value=-3)
    on_range = mtmd.mtmd_helper_post_decode_range_callback(record)
    on_batch = mtmd.mtmd_helper_post_decode_callback(record)
    assert mtmd.mtmd_helper_decode_batch_chunk.argtypes[8] is type(on_range)
    assert mtmd.mtmd_helper_decode_image_chunk.argtypes[8] is type(on_batch)
    assert on_range(3, 2, ctypes.byref(user)) == -3
    record.assert_called_once_with(3, 2, ctypes.addressof(user))

    embeddings = (ctypes.c_float * 6)(1, 2, 3, 4, 5, 6)
    for axes in (1, 4):
        positions = (ctypes.c_int32 * (2 * axes))(*range(2 * axes))
        batch = mtmd.mtmd_helper_embd_batch(2, embeddings, 3, positions, axes, 7)
        assert on_batch(ctypes.byref(batch), ctypes.byref(user)) == -3
        ptr, data = record.call_args.args
        view = ptr.contents
        assert ctypes.addressof(view) == ctypes.addressof(batch) and data == ctypes.addressof(user)
        assert (view.n_tokens, view.n_embd, view.n_pos, view.seq_id) == (2, 3, axes, 7)
        assert view.embd[:6] == embeddings[:] and view.pos[:2 * axes] == positions[:]


@pytest.mark.parametrize("handler_name", ["MTMDBaseHandler", "MTMDChatHandler"])
@pytest.mark.parametrize("no_soundtrack", [None, False, True])
def test_mtmd_chat_handler_video_options(tmp_path, make_handler, handler_name, no_soundtrack):
    module = importlib.import_module("llama_cpp.mtmd_cpp")

    executable_suffix = ".exe" if os.name == "nt" else ""
    for executable_name in ("ffmpeg", "ffprobe"):
        executable_path = tmp_path / (executable_name + executable_suffix)
        executable_path.touch()
        executable_path.chmod(0o755)

    handler = make_handler(
        handler_name,
        video_fps_target=2.5,
        video_ffmpeg_bin_dir=tmp_path,
        video_timestamp_interval_ms=10000,
        video_no_soundtrack=no_soundtrack,
    )
    video_params = handler._mtmd_helper_init_opt.video_params
    assert video_params.fps_target == 2.5
    assert video_params.ffmpeg_bin_dir == os.fsencode(os.path.abspath(tmp_path))
    assert video_params.timestamp_interval_ms == 10000
    assert video_params.no_soundtrack is bool(no_soundtrack)

    opt = module.mtmd_helper_init_opt_default()
    handler = make_handler(handler_name, mtmd_helper_init_opt=opt)
    assert handler._mtmd_helper_init_opt is opt

    for options in ({"video_fps_target": 1.0}, {"video_no_soundtrack": False},
                    {"video_decoder": module.mtmd_helper_video_decoder()}):
        with pytest.raises(ValueError, match="cannot be combined"):
            make_handler(handler_name, mtmd_helper_init_opt=opt, **options)
    with pytest.raises(TypeError, match="video_decoder"):
        make_handler(handler_name, video_decoder=object())
    with pytest.raises(ValueError, match="requires open, read_frame and close"):
        make_handler(handler_name, video_decoder=module.mtmd_helper_video_decoder())
    with pytest.raises(TypeError, match="video_no_soundtrack"):
        make_handler(handler_name, video_no_soundtrack="false")


@pytest.mark.parametrize("use_parts", [False, True])
def test_mtmd_tokenize_video_policy_and_cleanup(make_handler, mtmd, monkeypatch, use_parts):
    handler = make_handler("MTMDBaseHandler", video_no_soundtrack=True)
    monkeypatch.setattr(handler, "_init_mtmd_context", Mock())
    monkeypatch.setattr(handler, "mtmd_ctx", 1)
    monkeypatch.setattr(handler, "is_support_video", True)
    handler.media_marker = "<marker>"
    seen, freed = [], []

    def load(ctx, buf, size, placeholder, options):
        seen.append((options.video_params.no_soundtrack, options.video_params.no_pixel_aspect,
                     options.audio_resample_sinc))
        return SimpleNamespace(bitmap=2, video_ctx=3)

    monkeypatch.setattr(mtmd, "mtmd_helper_bitmap_init_from_buf", load)
    monkeypatch.setattr(mtmd, "mtmd_input_chunks_init", lambda: 4)
    monkeypatch.setattr(mtmd, "mtmd_input_chunks_free", freed.append)
    monkeypatch.setattr(mtmd, "mtmd_bitmap_free", freed.append)
    monkeypatch.setattr(mtmd, "mtmd_helper_video_free", freed.append)
    monkeypatch.setattr(mtmd, "mtmd_helper_get_n_tokens", lambda chunks: 5)
    monkeypatch.setattr(mtmd, "mtmd_helper_get_n_pos", lambda chunks: 5)
    tokenize = Mock(return_value=0)
    monkeypatch.setattr(mtmd, "mtmd_tokenize_from_parts" if use_parts else "mtmd_tokenize", tokenize)

    def request(**kwargs):
        if use_parts:
            return handler.tokenize_parts(object(), ["literal <marker><marker>", b"video"], **kwargs)
        return handler.tokenize(object(), "clip<marker>", [b"video"], **kwargs)

    for policy in ({}, {"video_no_soundtrack": False}):
        with pytest.raises(ValueError, match="allow_video=True"), request(**policy):
            pass
        assert freed == [2, 3]
        freed.clear()
    if not use_parts:
        with pytest.raises(ValueError, match="media marker mismatch"), handler.tokenize(object(), "clip<marker>"):
            pass
        assert freed == [4]
        freed.clear()
    tokenize.assert_not_called()

    overrides = dict(video_no_soundtrack=False, video_no_pixel_aspect=True, audio_resample_sinc=True)
    for name in overrides:
        with pytest.raises(TypeError, match=name), request(**{name: 1}):
            pass
    for policy, expected in (({}, (True, False, False)), (overrides, (False, True, True)), ({}, (True, False, False))):
        with request(allow_video=True, **policy) as chunks:
            assert chunks.n_tokens == 5 and seen[-1] == expected and not freed
        assert freed == [4, 2, 3]
        freed.clear()

    for status, hint in ((1, "input part" if use_parts else "marker count mismatch"),
                         (2, "Media preprocessing failed"), (99, "code 99")):
        tokenize.return_value = status
        with pytest.raises(ValueError, match=hint), request(allow_video=True, **overrides):
            pass
        assert freed == [4, 2, 3]
        freed.clear()
    monkeypatch.setattr(mtmd, "mtmd_helper_bitmap_init_from_buf",
                        Mock(return_value=SimpleNamespace(bitmap=None, video_ctx=3)))
    with pytest.raises(ValueError, match="67,108,864 pixels") as error, request(allow_video=True):
        pass
    assert "seconds" not in str(error.value) and freed == [3]
    freed.clear()
    with pytest.raises(ValueError, match="WAV.*3600 seconds") as error:
        handler._create_bitmap_from_bytes(b"RIFF....WAVE")
    assert "pixels" not in str(error.value) and freed == [3]
    freed.clear()
    monkeypatch.setattr(mtmd, "mtmd_helper_bitmap_init_from_buf", load)
    monkeypatch.setattr(handler, "is_support_video", False)
    with pytest.raises(ValueError, match="does not support video"), request(allow_video=True):
        pass
    assert seen[-1] == (True, False, False)
    assert freed == [2, 3]


@pytest.mark.parametrize("handler_name", ["MTMDBaseHandler", "MTMDChatHandler"])
@pytest.mark.parametrize("via_options", [False, True])
def test_mtmd_video_decoder_ownership_and_close(make_handler, mtmd, monkeypatch, handler_name, via_options):
    events = []
    state = ctypes.c_int(1)

    @mtmd.mtmd_helper_video_decoder_open
    def open_decoder(user_data, path, buf, size, info):
        events.append("open")
        with pytest.raises(RuntimeError, match="active request"):
            handler.close()
        return ctypes.addressof(state)  # Invalid dimensions trigger native close on failure.

    @mtmd.mtmd_helper_video_decoder_read_frame
    def read_frame(*args):
        return False

    @mtmd.mtmd_helper_video_decoder_close
    def close_decoder(handle):
        events.append("video-close")
        assert handler._video_decoder is not None

    decoder = mtmd.mtmd_helper_video_decoder(open=open_decoder, read_frame=read_frame, close=close_decoder)
    refs = [weakref.ref(decoder)]  # ctypes retains callback thunks, not their Python wrappers.
    opt = mtmd.mtmd_helper_init_opt_default()
    opt.video_params.decoder = ctypes.pointer(decoder)
    options = {"mtmd_helper_init_opt": opt} if via_options else {"video_decoder": decoder}
    handler = make_handler(handler_name, **options)
    del decoder, open_decoder, read_frame, close_decoder, opt, options
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert handler._video_decoder_cache_key

    # Run native initialization during the managed preprocessing scope.
    def prepare():
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as executor:
            # A worker callback attempting close must fail without waiting for the request lock.
            return executor.submit(mtmd.mtmd_helper_video_init, None, b"custom",
                                   handler._mtmd_helper_init_opt.video_params).result(timeout=5)
    monkeypatch.setattr(handler, "_process_mtmd_prompt_impl", prepare, raising=False)
    if handler_name == "MTMDBaseHandler":
        # The shared tokenize scope has the same reentrant-close guard.
        handler._active_requests += 1
        try:
            assert not handler._process_mtmd_prompt_impl()
        finally:
            handler._active_requests -= 1
    else:
        assert not handler._process_mtmd_prompt()
    assert events == ["open", "video-close"]
    assert handler._active_requests == 0
    handler.mtmd_ctx = 123
    handler._mtmd_cpp = SimpleNamespace(mtmd_free=lambda ctx: events.append("context"))

    def child_cleanup():
        assert all(ref() is not None for ref in refs)
        events.append("child")
        if via_options:
            raise RuntimeError("child failure")
    handler._exit_stack.callback(child_cleanup)
    if via_options:
        with pytest.raises(RuntimeError, match="child failure"):
            handler.close()
    else:
        handler.close()
    handler.close()
    gc.collect()
    assert events[-2:] == ["child", "context"]
    assert handler._video_decoder is handler._mtmd_helper_init_opt is None
    assert all(ref() is None for ref in refs)


def test_mtmd_chat_handler_rejects_invalid_ffmpeg_bin_dir(tmp_path, make_handler):
    with pytest.raises(ValueError, match="is not an existing directory"):
        make_handler(video_ffmpeg_bin_dir=tmp_path / "missing")

    with pytest.raises(ValueError, match="ffmpeg and ffprobe"):
        make_handler(video_ffmpeg_bin_dir=tmp_path)


@pytest.mark.parametrize("handler_name", ["MTMDBaseHandler", "MTMDChatHandler"])
@pytest.mark.parametrize("flash_attn, expected_flash", [(None, -1), (False, 0), (True, 1)])
@pytest.mark.parametrize("api", ["native", "legacy", "legacy-no-stream", "custom", "custom-no-vision"])
def test_mtmd_context_initialization_and_close(tmp_path, handler_name, flash_attn, expected_flash, api, monkeypatch):
    multimodal = importlib.import_module("llama_cpp.llama_multimodal")
    monkeypatch.setattr(multimodal.llama_cpp_lib, "llama_model_n_tokens_delay", lambda model: 0)
    handler = getattr(multimodal, handler_name)(
        clip_model_path=str(tmp_path), verbose=False, use_gpu=False,
        image_min_tokens=32, image_max_tokens=128, batch_max_tokens=256,
        flash_attn=flash_attn,
    )
    native = handler._mtmd_cpp
    custom = api.startswith("custom")
    if custom:
        # Callback validity is tested separately; this isolates effective capability selection.
        handler._video_decoder = object()
    cap = native.mtmd_helper_cap(chat=True, vision=True, video=True, text_gen=True, audio_stream=True)
    if custom:
        cap.video = False
        cap.vision = api != "custom-no-vision"
    backend = SimpleNamespace(
        mtmd_helper_cap=native.mtmd_helper_cap,
        mtmd_gen_audio_type=native.mtmd_gen_audio_type,
        mtmd_helper_get_capabilities=Mock(return_value=cap),
        mtmd_helper_model_can_chat=Mock(return_value=True),
        mtmd_support_audio_stream=Mock(return_value=True),
        mtmd_gen_audio_get_info=Mock(return_value=SimpleNamespace(type=0)),
        mtmd_context_params_default=native.mtmd_context_params_default,
        mtmd_helper_log_set=Mock(),
        mtmd_default_marker=Mock(return_value=b"<default>"),
        mtmd_get_marker=Mock(return_value=b"<media>"),
        mtmd_init_from_file=Mock(return_value=123),
        mtmd_support_vision=Mock(return_value=True),
        mtmd_support_audio=Mock(return_value=False),
        mtmd_helper_support_video=Mock(return_value=True),
        mtmd_free=Mock(),
    )
    if api.startswith("legacy"):
        backend.mtmd_helper_get_capabilities.__ctypes_optional__ = True
        backend.mtmd_helper_get_capabilities.side_effect = RuntimeError("unavailable")
    if api == "legacy-no-stream":
        backend.mtmd_support_audio_stream.__ctypes_optional__ = True
        backend.mtmd_support_audio_stream.side_effect = RuntimeError("unavailable")
    handler._mtmd_cpp = backend
    model = SimpleNamespace(model=456, _ctx=SimpleNamespace(ctx=789), n_threads=2)
    if handler_name == "MTMDChatHandler":
        model.token_eos = lambda: 2
        model.token_bos = lambda: 1
        model._model = SimpleNamespace(token_get_text=lambda token: {1: "<bos>", 2: "<eos>"}[token])
    try:
        handler._init_mtmd_context(model)
        other = SimpleNamespace(**vars(model))
        with pytest.raises(ValueError, match="different Llama"):
            if handler_name == "MTMDChatHandler":
                handler(llama=other, messages=[])
            else:
                handler._init_mtmd_context(other)
        handler._init_mtmd_context(model)
        assert handler._bound_model is model
        backend.mtmd_init_from_file.assert_called_once()
        backend.mtmd_get_marker.assert_called_once_with(123)
        assert handler.media_marker == "<media>"
        assert handler.is_support_vision == cap.vision
        assert not handler.is_support_audio
        assert handler.is_support_video == cap.vision
        assert handler.capabilities.chat and handler.capabilities.text_gen
        assert not handler.capabilities.audio_gen and not handler.capabilities.audio_gen_spk_ref
        assert handler.capabilities.audio_stream == (api != "legacy-no-stream")
        if not api.startswith("legacy"):
            backend.mtmd_helper_get_capabilities.assert_called_once_with(456, 123)
            backend.mtmd_support_vision.assert_not_called()
            backend.mtmd_support_audio.assert_not_called()
            backend.mtmd_helper_support_video.assert_not_called()
            backend.mtmd_helper_model_can_chat.assert_not_called()
        else:
            backend.mtmd_helper_get_capabilities.assert_not_called()
            backend.mtmd_helper_model_can_chat.assert_called_once_with(789, 123)
        assert handler.mctx_params.n_threads == 2
        assert not handler.mctx_params.use_gpu
        assert handler.mctx_params.image_min_tokens == 32
        assert handler.mctx_params.image_max_tokens == 128
        assert handler.mctx_params.batch_max_tokens == 256
        assert handler.mctx_params.flash_attn_type == expected_flash
        if handler_name == "MTMDChatHandler":
            assert handler.mtmd_bos_token == "<bos>"
            assert handler.mtmd_eos_token == "<eos>"
        else:
            assert not hasattr(handler, "chat_template")
            assert not hasattr(handler, "mtmd_bos_token")
    finally:
        handler.close()
        handler.close()
    backend.mtmd_free.assert_called_once_with(123)
    assert handler.capabilities is None


def test_mtmd_base_close_releases_context_after_callback_failure(tmp_path):
    multimodal = importlib.import_module("llama_cpp.llama_multimodal")
    handler = multimodal.MTMDBaseHandler(mmproj_path=str(tmp_path), verbose=False)
    events = []
    handler.mtmd_ctx = 123
    handler._mtmd_cpp = SimpleNamespace(mtmd_free=lambda ctx: events.append("context"))

    def release_child():
        events.append("child")
        raise RuntimeError("child cleanup failed")

    handler._exit_stack.callback(release_child)
    with pytest.raises(RuntimeError, match="child cleanup failed"):
        handler.close()
    handler.close()
    assert events == ["child", "context"]
    assert handler.mtmd_ctx is None


@pytest.mark.parametrize("kind, template, delay, expected", [
    (1, None, 0, (False, False)), (2, b"", 0, (True, True)),
    (0, None, 2, (True, False)), (4, b"chat", 0, (True, True)),
    (0, None, None, (True, True)),
    (MOSHI, b"chat", 2, (True, False)),
])
def test_mtmd_legacy_capabilities_match_text_and_delay_semantics(make_handler, monkeypatch, mtmd, kind, template, delay, expected):
    from llama_cpp import llama_cpp as native

    handler = make_handler("MTMDBaseHandler")
    handler._mtmd_cpp = SimpleNamespace(
        mtmd_helper_cap=mtmd.mtmd_helper_cap, mtmd_gen_audio_type=mtmd.mtmd_gen_audio_type,
        mtmd_gen_audio_get_info=lambda ctx: SimpleNamespace(type=kind),
        mtmd_helper_model_can_chat=lambda *args: True,
        mtmd_support_vision=lambda ctx: False, mtmd_support_audio=lambda ctx: True,
        mtmd_support_audio_stream=Mock(),
        mtmd_helper_support_video=lambda ctx: False,
    )
    monkeypatch.setattr(native, "llama_model_chat_template", lambda *args: template)
    query = Mock(return_value=delay)
    if delay is None:
        query.__ctypes_optional__ = True
        query.side_effect = RuntimeError("unavailable")
    monkeypatch.setattr(native, "llama_model_n_tokens_delay", query)
    for stream in (False, True):
        handler._mtmd_cpp.mtmd_support_audio_stream.return_value = stream
        cap = handler._query_capabilities(SimpleNamespace(model=456, _ctx=SimpleNamespace(ctx=789)))
        assert (cap.text_gen, cap.chat) == expected
        assert cap.audio_duplex == (stream and kind == MOSHI)
        assert cap.audio_gen == (kind != 0) and cap.audio_gen_spk_ref == (kind in (1, 2))


def test_mtmd_chat_constructor_preserves_template_options(tmp_path):
    multimodal = importlib.import_module("llama_cpp.llama_multimodal")

    class CustomChatHandler(multimodal.MTMDChatHandler):
        chat_format = "custom: {{ value }}"

    arguments = {"value": "hello"}
    handler = CustomChatHandler(
        str(tmp_path), False, True, -1, -1, "override", 512, arguments,
    )
    try:
        assert isinstance(handler, multimodal.MTMDBaseHandler)
        assert handler.chat_template.render(**handler.extra_template_arguments) == "custom: hello"
        handler.mtmd_eos_token = handler.mtmd_bos_token = ""
        handler.media_marker = "<marker>"
        handler._chat_format_parser_tags = []
        assert handler._render_and_replace_media([], [], chat_template_kwargs={"value": "request"}) == "custom: request"
        assert handler._render_mtmd_prompt([]) == "custom: hello"
        with pytest.raises(ValueError, match="cannot override tools"):
            handler._render_mtmd_prompt([], chat_template_kwargs={"tools": []})
        arguments["value"] = "changed"
        assert handler.extra_template_arguments == {"value": "hello"}
    finally:
        handler.close()


def test_mtmd_chat_template_raise_exception_preserves_message(make_handler):
    handler = make_handler(
        chat_template_override=(
            "{% if video %}{{ raise_exception('Video not supported') }}"
            "{% else %}text supported{% endif %}"
        ),
    )
    assert handler.chat_template.render(video=False) == "text supported"
    with pytest.raises(TemplateError, match="Video not supported"):
        handler.chat_template.render(video=True)


def test_mtmd_chat_template_strftime_now(make_handler):
    import datetime

    handler = make_handler(
        chat_template_override="{{ strftime_now('%Y') }}",
    )
    assert handler.chat_template.render() == datetime.datetime.now().strftime("%Y")


def test_inkling2_media_template_preserves_history_and_image_marker(make_handler):
    template = (
        "{% generation %}{{ {'text': 'hello'} | tojson(separators=(',', ':')) }}"
        "{% endgeneration %}<|content_image|><|unused_200054|><|end_message|>"
    )
    handler = make_handler("GenericMTMDChatHandler", chat_format=template)
    handler.media_marker = "<__media__>"
    handler._ensure_chat_template(SimpleNamespace(metadata={"general.architecture": "inkling2"}))
    prompt = handler._replace_media_placeholders(
        handler.chat_template.render(), [{"type": "image", "url": "/path/to/image.png"}],
    )
    assert prompt == '{"text":"hello"}<__media__><|end_message|>'


@pytest.mark.parametrize("kind, handler_name, path, label, item", [
    pytest.param("image", handler_name, "/path/to/image.png", "Picture",
                 {"type": "image_url", "image_url": image_url},
                 id=f"{handler_name}-{form}")
    for handler_name in ("Qwen25VLChatHandler", "Qwen35ChatHandler")
    for form, image_url in (("path", "/path/to/image.png"),
                            ("object", {"url": "/path/to/image.png"}))
] + [
    pytest.param("video", "Qwen35ChatHandler", "/path/to/clip.mp4", "Video", item, id=name)
    for name, item in [
        ("video-path", {"type": "video", "video": "/path/to/clip.mp4"}),
        ("video-object", {"type": "video", "video": {"url": "/path/to/clip.mp4"}}),
        ("video-url-path", {"type": "video_url", "video_url": "/path/to/clip.mp4"}),
        ("video-url-object", {"type": "video_url", "video_url": {"url": "/path/to/clip.mp4"}}),
    ]
] + [
    pytest.param("image", "Qwen3VLChatHandler", "/path/to/image.png", "Picture", item, id=name)
    for name, item in [
        ("image-untyped", {"image": "/path/to/image.png"}),
        ("image-url-untyped", {"image_url": {"url": "/path/to/image.png"}}),
        ("image-object", {"type": "image", "image": {"url": "/path/to/image.png"}}),
        ("image-url-path", {"type": "image_url", "image_url": "/path/to/image.png"}),
    ]
])
def test_qwen_templates_inject_media_marker(make_handler, kind, handler_name, path, label, item):
    handler = make_handler(handler_name)
    handler.mtmd_bos_token = handler.mtmd_eos_token = ""
    handler.media_marker = "<__media__>"
    setattr(handler, "is_support_vision" if kind == "image" else "is_support_video", True)
    messages = [{"role": "user", "content": [item]}]
    rendered = handler._render_mtmd_prompt(messages=messages, add_generation_prompt=False)
    assert "<|vision_start|>" not in rendered and "<|vision_end|>" not in rendered
    assert path in rendered
    messages, media_items = handler._prepare_media_messages(messages)
    prompt = handler._render_and_replace_media(
        messages=messages, media_items=media_items, add_generation_prompt=False,
    )
    assert media_items == [{"url": path, "type": kind}]
    assert f"{label} 1: <__media__>" in prompt
    assert all(token not in prompt for token in
               ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"))
    if kind == "video":
        with pytest.raises(TemplateError, match="System message cannot contain videos"):
            handler._render_mtmd_prompt(
                messages=[{"role": "system", "content": [item]}],
                add_generation_prompt=False,
            )


@pytest.mark.parametrize("placeholder", ["<|image_pad|>", "<|video_pad|>", "<|video|>", "/path/to/media"])
@pytest.mark.parametrize("architecture", ["qwen35", "qwen3vl", "lfm3", "gemma4", ""])
def test_generic_media_normalization_preserves_template_boundaries(make_handler, placeholder, architecture):
    template = "literal <|vision_start|>text<|vision_end|> <|vision_start|>\n" + placeholder + " <|vision_end|>"
    handler = make_handler(
        "GenericMTMDChatHandler", chat_format=template,
    )
    handler.media_marker = "<__media__>"
    handler._ensure_chat_template(SimpleNamespace(metadata={"general.architecture": architecture}))
    prompt = handler._replace_media_placeholders(
        handler.chat_template.render(), [{"url": "/path/to/media", "type": "image"}],
    )
    expected = "<__media__>" if architecture.startswith("qwen") or architecture == "lfm3" else "<|vision_start|>\n<__media__> <|vision_end|>"
    assert prompt == "literal <|vision_start|>text<|vision_end|> " + expected
    assert handler._qwen_vision_template == architecture.startswith("qwen")


@pytest.fixture
def chunk_ledger(tmp_path, make_handler, monkeypatch):
    module = importlib.import_module("llama_cpp.mtmd_cpp")
    projector = tmp_path / "mmproj.gguf"
    projector.write_bytes(b"test")
    handler = make_handler(mmproj_path=str(projector))
    handler.is_support_vision = handler.is_support_audio = handler.is_support_video = True
    monkeypatch.setattr(handler, "_render_and_replace_media", lambda **kwargs: "media")
    monkeypatch.setattr(handler, "load_media", lambda url, kind: url.encode())
    monkeypatch.setattr(handler, "_create_bitmap_from_bytes", lambda data: (object(), None))
    monkeypatch.setattr(handler, "_free_mtmd_resources", Mock())
    chunks = []
    monkeypatch.setattr(handler, "_mtmd_tokenize", lambda **kwargs: chunks)
    backend = SimpleNamespace(
        mtmd_input_chunk_type=module.mtmd_input_chunk_type,
        mtmd_input_chunks_size=len,
        mtmd_input_chunks_get=lambda entries, index: entries[index],
        mtmd_input_chunk_get_type=lambda chunk: chunk.kind,
        mtmd_input_chunk_get_n_tokens=lambda chunk: 2,
        mtmd_input_chunk_get_n_pos=lambda chunk: 2,
        mtmd_input_chunk_get_id=lambda chunk: chunk.identity,
    )
    monkeypatch.setattr(handler, "_mtmd_cpp", backend)

    def ledger(identities, media_items):
        chunks[:] = [SimpleNamespace(kind=kind, identity=identity) for kind, identity in identities]
        messages = [{"role": "user", "content": media_items}]
        messages, items = handler._prepare_media_messages(messages)
        _, spans, _, _ = handler._process_mtmd_prompt(llama=SimpleNamespace(n_threads=1), messages=messages, media_items=items)
        return [span[4] for span in spans]

    return handler, ledger


@pytest.mark.parametrize("source, soundtrack", [("video", False), ("video", True), ("audio", False)])
def test_media_chunk_identity_survives_expansion_before_image(chunk_ledger, source, soundtrack):
    _, ledger = chunk_ledger
    kind = 1 if source == "video" else 2
    media = [{"type": source, source: "first.media"}, {"type": "image_url", "image_url": "last.png"}]
    identities = [(kind, b"first+0"), (kind, b"first+2"), (1, b"last-image")]
    if soundtrack:
        identities.insert(1, (2, b"first+audio0"))
    first = ledger(identities, media)
    assert len(set(first)) == len(identities)
    assert ledger(identities, media) == first
    changed = ledger([(k, identity.replace(b"first", b"changed")) for k, identity in identities], media)
    assert changed[:-1] != first[:-1]
    assert changed[-1] == first[-1]


def test_media_chunk_identity_uses_content_and_subchunk_not_url(chunk_ledger):
    _, ledger = chunk_ledger
    media = [{"type": "image_url", "image_url": "same.png"}]
    original = ledger([(1, b"original"), (1, b"original")], media)
    assert original[0] != original[1]
    assert ledger([(1, b"original"), (1, b"original")], media) == original
    assert ledger([(1, b"changed"), (1, b"changed")], media) != original
    assert ledger([(1, b"original"), (1, b"original")],
                  [{"type": "image_url", "image_url": "renamed.png"}]) == original
    assert ledger([(1, b"")], media) != ledger([(1, b"")], media)


@pytest.mark.parametrize("field, value", [("fps_target", 0.5), ("timestamp_interval_ms", 1000),
                                         ("no_soundtrack", True), ("no_pixel_aspect", True),
                                         ("audio_resample_sinc", True), ("decoder", "custom-decoder")])
def test_media_chunk_identity_includes_preprocessing(chunk_ledger, field, value):
    handler, ledger = chunk_ledger
    media = [{"type": "video", "video": "same.mp4"}]
    first = ledger([(1, b"video+0")], media)
    if field == "decoder":
        handler._video_decoder_cache_key = value
    elif field == "audio_resample_sinc":
        handler._mtmd_helper_init_opt.audio_resample_sinc = value
    else:
        setattr(handler._mtmd_helper_init_opt.video_params, field, value)
    changed = ledger([(1, b"video+0")], media)
    assert changed != first
    assert ledger([(1, b"video+0")], media) == changed


def test_media_ledger_and_following_text_use_native_positions(chunk_ledger, monkeypatch):
    handler, _ = chunk_ledger
    backend = handler._mtmd_cpp
    chunks = [SimpleNamespace(kind=0, tokens=[10, 11]),
              SimpleNamespace(kind=1, identity=b"image"),
              SimpleNamespace(kind=0, tokens=[12, 13])]
    monkeypatch.setattr(handler, "_mtmd_tokenize", lambda **kwargs: chunks)
    backend.mtmd_input_chunk_get_n_tokens = lambda chunk: 64
    backend.mtmd_input_chunk_get_n_pos = lambda chunk: 8

    def text_tokens(chunk, count):
        count._obj.value = len(chunk.tokens)
        return chunk.tokens

    backend.mtmd_input_chunk_get_tokens_text = text_tokens
    ledger, spans, _, _ = handler._process_mtmd_prompt(
        llama=SimpleNamespace(n_threads=1),
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": "same.png"}]}],
        media_items=[{"type": "image", "url": "same.png"}],
    )
    assert [(span[0], span[1]) for span in spans] == [(0, 2), (2, 10), (10, 12)]
    assert ledger == [10, 11] + [spans[1][4]] * 8 + [12, 13]


def test_media_cache_token_checks_full_identity_on_hash_collision(chunk_ledger, monkeypatch):
    handler, _ = chunk_ledger
    multimodal = importlib.import_module("llama_cpp.llama_multimodal")
    monkeypatch.setattr(multimodal.hashlib, "sha256", lambda data: SimpleNamespace(digest=lambda: b"\0" * 32))
    first = handler._media_cache_token(("first",))
    second = handler._media_cache_token(("second",))
    assert first != second
    assert handler._media_cache_token(("first",)) == first
    assert handler._media_cache_token(("second",)) == second
    assert -(2**31) <= second < first < 0


def test_mtmd_base_image_loader_uses_subclass_byte_loader(monkeypatch):
    import io
    from PIL import Image
    multimodal = importlib.import_module("llama_cpp.llama_multimodal")
    payload = io.BytesIO()
    Image.new("RGBA", (2, 2), (255, 0, 0, 128)).save(payload, format="PNG")

    class CustomMediaHandler(multimodal.MTMDBaseHandler):
        @staticmethod
        def _load_bytes(media_url, timeout=15, kind="media"):
            assert media_url == "custom-image"
            assert kind == "image"
            return payload.getvalue()

    result = CustomMediaHandler._load_image("custom-image")
    with Image.open(io.BytesIO(result)) as image:
        assert image.format == "JPEG"
        assert image.mode == "RGB"
        assert image.size == (2, 2)

    oversized = Mock(size=(8192, 8193))
    monkeypatch.setattr(Image, "open", Mock(return_value=oversized))
    with pytest.raises(ValueError, match="8192 x 8193.*67,108,864"):
        CustomMediaHandler._load_image("custom-image")
    oversized.close.assert_called_once()
    oversized.convert.assert_not_called()


@pytest.fixture
def audio_pipeline(tmp_path, monkeypatch):
    multimodal = importlib.import_module("llama_cpp.llama_multimodal")
    native = importlib.import_module("llama_cpp.mtmd_cpp")
    generator = multimodal.MTMDAudioGenerator(mmproj_path=str(tmp_path), verbose=False)
    hidden = (ctypes.c_float * 2)(1, 2)
    output = ctypes.create_string_buffer(struct.pack("4f", 0.0, 0.1, -0.1, 0.0))
    import io, wave
    state = SimpleNamespace(kind=1, steps=0, fail=None, prompts=[], tokens=[], stop_at=3,
                            voices=0, variant=None, multilingual=False, channels=1)

    def set_input(ctx, ptr):
        inp = ctypes.cast(ptr, ctypes.POINTER(native.mtmd_helper_gen_audio_inp)).contents
        assert inp.stream is False and inp.seq_id == 0
        state.delivery = (inp.speed, inp.loudness)
        state.language = inp.lang
        state.speaker_ref_text = inp.speaker_ref_text
        state.guidance = (inp.cfg_scale, inp.flow_steps)
        if state.kind not in (8, VOXCPM2):
            assert state.guidance == (0, 0)
        state.prompts.append((ctypes.string_at(inp.prompt, inp.prompt_len), inp.seed))
        state.frame_temperature = inp.temp
        state.speaker = inp.speaker_ref
        state.steps = 0
        state.out_type = inp.out_type
        return 2 if state.fail == "invalid_input" else 1 if state.fail == "set_input" else 0

    def step_gen(ctx, token, previous, next_ptr, stop_ptr):
        state.steps += 1
        state.tokens.append(token)
        assert previous[0] == 1
        if state.fail == "step_gen":
            return 1
        stop = state.steps >= state.stop_at
        ctypes.cast(stop_ptr, ctypes.POINTER(ctypes.c_bool))[0] = stop
        if not stop and state.fail != "missing_hidden":
            ctypes.cast(next_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_float)))[0] = ctypes.cast(hidden, ctypes.POINTER(ctypes.c_float))
        return 0

    def get_output(ctx, rate, data, size, samples):
        sample_rate = {3: 32000, 6: 44100, 7: 44100, 8: 48000, VOXCPM2: 48000}.get(state.kind, 24000)
        ctypes.cast(rate, ctypes.POINTER(ctypes.c_int32))[0] = sample_rate
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav:
            wav.setparams((state.channels, 2, sample_rate, 4 // state.channels, "NONE", "not compressed"))
            wav.writeframes(b"\x00\x00\x01\x00\xff\xff\x00\x00")
        state.wav_output = ctypes.create_string_buffer(wav_buffer.getvalue())
        buffer = output if state.out_type == 0 else state.wav_output
        ctypes.cast(data, ctypes.POINTER(ctypes.c_char_p))[0] = ctypes.cast(buffer, ctypes.c_char_p)
        ctypes.cast(size, ctypes.POINTER(ctypes.c_size_t))[0] = len(buffer) - 1
        ctypes.cast(samples, ctypes.POINTER(ctypes.c_int64))[0] = 4 // state.channels
        return 1 if state.fail == "get_output" else 0

    backend = SimpleNamespace(
        mtmd_gen_audio_type=native.mtmd_gen_audio_type,
        mtmd_helper_gen_audio_outtype=native.mtmd_helper_gen_audio_outtype,
        mtmd_helper_gen_audio_inp=native.mtmd_helper_gen_audio_inp,
        mtmd_gen_audio_get_info=lambda ctx: SimpleNamespace(
            type=state.kind, model_variant=state.variant, n_voices=state.voices, n_channels=state.channels),
        mtmd_gen_audio_voice_name=Mock(return_value=b"default"),
        mtmd_gen_audio_read_tensor=lambda *args: int(state.multilingual),
        mtmd_helper_gen_audio_init=Mock(return_value=456),
        mtmd_helper_gen_audio_free=Mock(), mtmd_helper_gen_audio_reset=Mock(),
        mtmd_helper_gen_audio_max_frames=Mock(return_value=512),
        mtmd_helper_gen_audio_set_input=set_input,
        mtmd_helper_gen_audio_step_prompt=lambda ctx, batch: -1 if state.fail == "step_prompt" else 0,
        mtmd_helper_gen_audio_step_gen=step_gen,
        mtmd_helper_gen_audio_get_output=get_output,
        mtmd_bitmap_is_audio=lambda bitmap: True,
        mtmd_gen_audio_get_voice=Mock(side_effect=lambda ctx, name: 987 if name in (b"alba", b"default") else None),
        mtmd_bitmap_free=Mock(), mtmd_helper_video_free=Mock(), mtmd_free=Mock(),
    )
    generator._mtmd_cpp = backend
    generator.mtmd_ctx = 123
    generator.is_support_audio = True
    monkeypatch.setattr(generator, "_create_bitmap_from_bytes", lambda payload: (789, None))
    monkeypatch.setattr(multimodal.llama_cpp_lib, "llama_get_embeddings_ith", lambda ctx, idx: ctypes.cast(hidden, ctypes.POINTER(ctypes.c_float)))
    monkeypatch.setattr(multimodal.llama_cpp_lib, "llama_model_meta_arr_n", lambda *args: -1)
    sampler = Mock()
    sampler.sample.return_value = 42
    sampler_factory = Mock(return_value=sampler)
    monkeypatch.setattr(generator, "_create_audio_sampler", sampler_factory)
    llama = SimpleNamespace(
        _model=SimpleNamespace(model=654, classifier_free_guidance=Mock(return_value=True),
                               n_ctx_train=lambda: 24576,
                               model_chat_template=Mock(return_value="{{ messages[0].content }}")),
        _ctx=SimpleNamespace(ctx=321, pooling_type=lambda: 0, n_batch=lambda: 64, n_seq_max=lambda: 2, n_ctx_seq=lambda: 24576),
        context_params=SimpleNamespace(embeddings=True, kv_unified=True, type_k=1, type_v=1),
        _abort_event=threading.Event(), _native_abort_flag=ctypes.c_bool(False),
        reset=Mock(),
    )
    generator._bound_model = llama
    yield generator, llama, backend, state, sampler_factory, output
    generator.close()


@pytest.mark.parametrize("kind,options", [
    (1, {}), (1, {"temperature": None}), (1, {"temperature": 0.0}), (1, {"temperature": 0.7}),
    (3, {"temperature": 0.0}), (5, {"temperature": 0.7}),
])
def test_tts_sampled_models_repeated_requests_copy_binary_output(audio_pipeline, kind, options):
    generator, llama, backend, state, factory, output = audio_pipeline
    state.kind = kind
    state.voices = int(kind == 5)
    generator.is_support_audio = kind != 3
    text = "Hello" if kind == 3 else "你好"
    expected = output.raw[:-1]
    for _ in range(2):
        result = generator.create_speech(llama=llama, text=text, seed=7, response_format="pcm_f32", **options)
        assert result.data == expected
        assert result.finish_reason == "stop"
        assert result.sample_rate == (32000 if kind == 3 else 24000)
        assert result.duration == 4 / result.sample_rate
    output[0] = b"z"
    assert result.data == expected
    temperature = options.get("temperature")
    assert state.frame_temperature == pytest.approx(-1.0 if temperature is None else temperature)
    assert factory.call_args.kwargs["temperature"] == (0.8 if temperature is None else temperature)
    assert state.delivery == (1.0, 0.0)
    assert state.prompts == [(text.encode(), 7)] * 2
    assert state.tokens == [42] * 6
    assert llama.reset.call_count == 4
    assert factory.return_value.accept.call_count == 6
    assert factory.return_value.close.call_count == 2
    assert backend.mtmd_helper_gen_audio_reset.call_count == 2
    llama._model.classifier_free_guidance.assert_not_called()
    backend.mtmd_helper_gen_audio_init.assert_called_once()
    generator.close()
    backend.mtmd_helper_gen_audio_free.assert_called_once_with(456)


@pytest.mark.parametrize("kind, frames, native_limit", [
    (2, 1, 512), (3, 2, 512), (6, 1, 512),
    (3, None, 512), (7, None, 1), (7, None, 512), (7, None, 0), (7, None, -1),
    (VOXCPM2, 1, 0), (VOXCPM2, None, 0),
])
def test_tts_model_specific_frame_limits(audio_pipeline, kind, frames, native_limit):
    generator, llama, backend, state, factory, _ = audio_pipeline
    state.kind = kind
    backend.mtmd_helper_gen_audio_max_frames.return_value = native_limit
    options = {"speaker_reference": b"RIFF0000WAVE"} if kind == 2 else {}
    if frames is None and native_limit < 0:
        with pytest.raises(RuntimeError, match="invalid model frame limit"):
            generator.create_speech(llama=llama, text="hello", max_frames=frames)
        assert not state.prompts
        llama.reset.assert_not_called()
        return
    result = generator.create_speech(llama=llama, text="hello", max_frames=frames, **options)
    effective = frames if frames is not None else native_limit or state.stop_at
    assert result.finish_reason == ("stop" if effective >= state.stop_at else "length")
    llama._model.classifier_free_guidance.assert_not_called()
    assert result.sample_rate == {2: 24000, 3: 32000, 6: 44100, 7: 44100, VOXCPM2: 48000}[kind]
    assert state.tokens == [42 if kind == 3 else -1] * min(effective, state.stop_at)
    assert backend.mtmd_helper_gen_audio_max_frames.call_count == int(frames is None)
    if kind != 3:
        factory.assert_not_called()
        if kind == 2:
            backend.mtmd_bitmap_free.assert_called_once_with(789)
    else:
        factory.assert_called_once()


@pytest.mark.parametrize("kind,stage", [
    (1, "set_input"), (1, "reference"), (2, "set_input"), (7, "invalid_input"), (8, "step_prompt"), (3, "step_gen"),
    (7, "get_output"), (1, "missing_hidden"), (3, "abort"), (8, "abort"), (7, "invalid_output"),
])
def test_tts_failure_can_be_followed_by_success(audio_pipeline, monkeypatch, stage, kind):
    generator, llama, backend, state, factory, output = audio_pipeline
    state.kind = kind
    valid = output.raw
    response_format = "pcm_f32" if stage == "invalid_output" else "wav"
    request = dict(llama=llama, text="hello", response_format=response_format)
    if kind == 2:
        request["voice"] = "alba"
    elif stage == "reference":
        request["speaker_reference"] = b"RIFF0000WAVE"
    elif stage == "set_input":
        request["language"] = "en"
    with monkeypatch.context() as patch:
        state.fail = "set_input" if stage == "reference" else stage
        if stage == "abort":
            def abort(ctx, batch):
                llama._abort_event.set()
                return -1
            patch.setattr(backend, "mtmd_helper_gen_audio_step_prompt", abort)
        elif stage == "invalid_output":
            ctypes.memmove(output, struct.pack("4f", -1, -1, -1, -1), 16)
        with pytest.raises(InterruptedError if stage == "abort" else ValueError if stage == "invalid_input" else RuntimeError,
                           match="invalid audio" if stage == "invalid_output" else None) as exc:
            generator.create_speech(**request)
        if state.fail == "set_input":
            message = str(exc.value)
            assert "TTS set_input failed (code 1)" in message
            assert ("language code" in message) == ("language" in request)
            assert ("5 mel frames" in message) == ("speaker_reference" in request)
    backend.mtmd_helper_gen_audio_reset.assert_called_once()
    if kind in (1, 3):
        factory.return_value.close.assert_called_once()
    else:
        factory.assert_not_called()
    assert llama.reset.call_count == 2
    ctypes.memmove(output, valid, len(valid))
    state.fail = None
    assert generator.create_speech(**request).finish_reason == "stop"
    if kind == 2:
        assert backend.mtmd_bitmap_free.call_count == 2


def test_tts_validates_model_and_request_before_decode(audio_pipeline):
    generator, llama, backend, state, factory, _ = audio_pipeline
    cases = [
        (1, {"text": " "}, None), (1, {"max_frames": 0}, None), (1, {"raw_prompt": "false"}, "raw_prompt"),
        *((2, {"temperature": value}, "temperature")
          for value in (-1, float("nan"), float("inf"), float("-inf"), 1e39)),
        (1, {"seed": -1}, None), (1, {"response_format": "mp3"}, None),
        (1, {"speaker_ref_text": "transcript"}, "requires speaker_reference"),
        *((1, {"speaker_reference": b"audio", "speaker_ref_text": value}, "speaker_ref_text")
          for value in (" ", "bad\x00text", 42)),
        (2, {"speaker_reference": b"audio", "speaker_ref_text": "hello"}, "only for Qwen"),
        *((kind, {"speaker_reference": b"audio"}, "omit speaker_reference") for kind in (KOKORO, TINY_VOCA)),
        *((TINY_VOCA, {"speed": speed}, "between 0.25 and 4") for speed in (0.24, 4.1)),
        *((kind, {}, "supported TTS") for kind in (0, 9, 10, MOSHI)),
        (2, {}, "requires speaker_reference"),
        (2, {"voice": "alba", "language": "ja"}, "determined by its weights"),
        (2, {"voice": "alba", "speaker_reference": b"audio"}, "mutually exclusive"),
        (2, {"voice": "missing"}, "Unknown predefined voice"),
        (7, {"voice": "missing"}, "Unknown predefined voice"),
        (3, {"speaker_reference": "missing.wav"}, "speaker_reference"),
        (3, {"language": "en"}, "omit language"),
        (3, {"max_frames": 1}, "max_frames >= 2"),
        (6, {"language": "en"}, "omit language"),
        (6, {"voice": "default"}, "speaker tags"),
        (VOXCPM2, {"language": "en"}, "omit language"),
        (VOXCPM2, {"voice": "default"}, "predefined voices"),
        (VOXCPM2, {"speaker_reference": b"audio", "speaker_ref_text": "hello"}, "only for Qwen"),
        *((VOXCPM2, {"flow_steps": steps}, "between 2 and 32") for steps in (1, 33)),
    ]
    for kind, options, message in cases:
        state.kind = kind
        with pytest.raises(ValueError, match=message):
            generator.create_speech(**{"llama": llama, "text": "hello", **options})
    backend.mtmd_helper_gen_audio_init.assert_not_called()
    llama.reset.assert_not_called()
    factory.assert_not_called()

    state.kind = 3
    assert generator.create_speech(llama=llama, text="hello").finish_reason == "stop"


@pytest.mark.parametrize("kind,options", [
    (2, {"voice": "alba"}), (2, {"voice": "alba", "temperature": 0.0}), (2, {"voice": "alba", "temperature": 0.7}),
    (7, {}), (7, {"voice": "alba", "response_format": "pcm_f32", "temperature": 0.7}),
    (7, {"speaker_reference": b"RIFF0000WAVE", "speed": 1.25, "loudness": -20}),
])
def test_tts_pocket_and_zonos_voice_delivery(audio_pipeline, kind, options):
    generator, llama, backend, state, factory, _ = audio_pipeline
    state.kind, state.voices = kind, 2
    generator.capabilities = SimpleNamespace(audio_gen_spk_ref=False)
    for _ in range(2):
        audio = generator.create_speech(llama=llama, text="Hello", seed=42, **options)
        assert audio.sample_rate == (24000 if kind == 2 else 44100) and audio.finish_reason == "stop"
    assert state.delivery == (options.get("speed", 1), options.get("loudness", 0))
    assert state.frame_temperature == pytest.approx(options.get("temperature", -1))
    assert state.prompts == [(b"Hello", 42)] * 2
    assert state.speaker == (789 if "speaker_reference" in options else 987)
    assert backend.mtmd_bitmap_free.call_count == 2
    backend.mtmd_bitmap_free.assert_called_with(state.speaker)
    if "speaker_reference" not in options:
        backend.mtmd_gen_audio_get_voice.assert_called_with(generator.mtmd_ctx, options.get("voice", "default").encode())
    if kind == 7:
        llama._model.model_chat_template.assert_called_once_with(b"tts")
    else:
        llama._model.model_chat_template.assert_not_called()
    factory.assert_not_called()
    llama._model.classifier_free_guidance.assert_not_called()


@pytest.mark.parametrize("default_language", [None, "", "ja"])
def test_tts_phonon_template_and_language(audio_pipeline, default_language):
    from pathlib import Path

    generator, llama, backend, state, _, _ = audio_pipeline
    state.kind, state.variant, state.voices = 2, b"phonon", 1
    template = llama._model.model_chat_template
    template.return_value = None  # Legacy GGUF without a named template.
    if default_language is not None:
        path = Path(__file__).resolve().parents[1] / "vendor/llama.cpp/models/templates/gradium-Phonon-tts.jinja"
        template.return_value = path.read_text("utf8").replace('default_language = ""', f'default_language = "{default_language}"')
    text, spaced = "今日はAI123です", "今 日 は AI123 で す 。"
    for language, raw in ((None, False), ("ja", False), ("en", False), ("ja", True)):
        generator.create_speech(llama=llama, text=text, language=language, raw_prompt=raw)
        japanese = default_language is not None and (language or default_language) == "ja"
        assert state.prompts[-1][0] == (spaced if japanese and not raw else text).encode()
        assert state.language == (language.encode() if language else None)
    backend.mtmd_gen_audio_get_voice.assert_called_with(generator.mtmd_ctx, b"default")
    with pytest.raises(ValueError, match="omit speaker_reference"):
        generator.create_speech(llama=llama, text=text, speaker_reference=b"audio")


@pytest.mark.parametrize("voice,settings,error", [
    (None, {}, None), ("full", {}, None), ("melody", {"cfg_scale": 1.2, "flow_steps": 4}, None),
    ("off", {}, None), ("OFF", {"cfg_scale": 1}, None),
    ("missing", {}, "voice must"), (None, {"speaker_reference": b"audio"}, "speaker_reference"),
    (None, {"language": "en"}, "omit language"),
    ("off", {"context": "small"}, "24576 context positions"),
    ("off", {"context": "kv-type"}, "F16 KV"),
    ("off", {"context": "no-cfg"}, "CFG-enabled"),
    ("off", {"context": "single"}, "n_seq_max=2"),
    ("off", {"context": "split-kv"}, "kv_unified=True"),
    ("off", {"context": "single", "cfg_scale": 1}, None),
    ("off", {"context": "single", "cfg_scale": 1.000000001}, None),
])
def test_tts_yue2_planning_context_and_stereo(audio_pipeline, voice, settings, error):
    generator, llama, backend, state, sampler, _ = audio_pipeline
    state.kind, state.channels = 8, 2
    settings = dict(settings)
    context = settings.pop("context", None)
    if context == "small":
        llama._ctx.n_ctx_seq = lambda: 4096
    elif context == "kv-type":
        llama.context_params.type_v = 2
    elif context == "no-cfg":
        llama._model.classifier_free_guidance.return_value = False
    elif context == "single":
        llama._ctx.n_seq_max = lambda: 1
    elif context == "split-kv":
        llama.context_params.kv_unified = False
    if error:
        with pytest.raises(ValueError, match=error):
            generator.create_speech(llama=llama, text="song", voice=voice, **settings)
        backend.mtmd_helper_gen_audio_init.assert_not_called()
        llama.reset.assert_not_called()
        return
    llama._model.model_chat_template.return_value = "{{ voice }}:{{ messages[0].content }}"
    for format in ("wav", "pcm_f32", "wav"):
        audio = generator.create_speech(llama=llama, text="song", voice=voice, response_format=format, **settings)
        assert (audio.channels, audio.sample_rate, audio.n_samples) == (2, 48000, 2)
        assert audio.duration == 2 / 48000
        assert audio.finish_reason == "stop"
        assert state.guidance == pytest.approx((settings.get("cfg_scale", 0), settings.get("flow_steps", 0)))
    sampler.assert_not_called()
    backend.mtmd_gen_audio_get_voice.assert_not_called()
    backend.mtmd_bitmap_free.assert_not_called()
    backend.mtmd_helper_gen_audio_init.assert_called_once()
    assert backend.mtmd_helper_gen_audio_reset.call_count == 3
    llama._model.model_chat_template.assert_called_once_with(b"tts")


def test_tts_demo_voice_query_reuse_and_cleanup(tmp_path, monkeypatch):
    from pathlib import Path
    from runpy import run_path
    import llama_cpp
    from llama_cpp import llama_multimodal

    demo = run_path(str(Path(__file__).resolve().parents[1] / "examples/streamlit_tts/tts_engine.py"))
    model = tmp_path / "model.gguf"
    model.touch()
    config = demo["ModelConfig"](str(model), str(model))
    llama, generator = Mock(), Mock()
    load = Mock(return_value=llama)
    monkeypatch.setattr(llama_cpp, "Llama", load)
    monkeypatch.setattr(llama_multimodal, "MTMDAudioGenerator", Mock(return_value=generator))
    generator._mtmd_cpp.mtmd_gen_audio_get_info.return_value = SimpleNamespace(n_voices=1, sample_rate=44100)
    generator._mtmd_cpp.mtmd_gen_audio_voice_name.return_value = b"preset"
    engine = demo["TTSEngine"]()
    try:
        assert engine.describe(config) == dict(voices=["preset"], sample_rate=44100)
        engine.synthesize(config, text="hello", voice="preset")
        load.assert_called_once()
        generator.create_speech.assert_called_once_with(llama=llama, text="hello", voice="preset")
        with engine._lock:
            for action in (engine.describe, engine.synthesize):
                with pytest.raises(RuntimeError, match="Another request"):
                    action(config)
            with pytest.raises(RuntimeError, match="Wait before unloading"):
                engine.unload()
        generator._init_mtmd_context.side_effect = RuntimeError("projector failed")
        with pytest.raises(RuntimeError, match="projector failed"):
            engine.describe(config)
        assert engine._config is None and not engine._lock.locked()
    finally:
        engine.close()
    generator.close.assert_called_once()
    llama.close.assert_called_once()


def test_tts_zonos_normalization_and_template_errors(audio_pipeline, monkeypatch):
    from pathlib import Path
    from llama_cpp import _utils

    generator, llama, _, state, _, _ = audio_pipeline
    state.kind = 7
    root = Path(__file__).resolve().parents[1] / "vendor/llama.cpp"
    # Package the reference implementation so installed wheels do not depend on vendor files.
    assert Path(_utils.__file__).read_text("utf8").split("# Upstream reference follows.\n", 1)[1] == (root / "scripts/chat_tts_norm.py").read_text("utf8").replace("from __future__ import annotations\n", "")
    source = (root / "models/templates/Zyphra-ZONOS3-Mini-tts.jinja").read_text("utf8")
    llama._model.model_chat_template.return_value = source
    for text, language, expected in (
        ("It costs $3.50.", "en", "three dollars"),
        ("I have 2 cats.", "en", "two cats"),
        ("有2只猫。", "zh", "二"),
        ("7 cats", "unsupported", "7 cats"),
    ):
        generator.create_speech(llama=llama, text=text, language=language)
        assert expected in state.prompts[-1][0].decode()
    del generator._tts_template
    llama._model.model_chat_template.return_value = None
    with pytest.raises(ValueError, match="named 'tts'"):
        generator.create_speech(llama=llama, text="hello")
    llama._model.model_chat_template.return_value = "{{ messages[0].content }}"
    assert generator.create_speech(llama=llama, text="retry").finish_reason == "stop"
    # Retained GGUF dictionaries contain JSON values; malformed arrays are ignored.
    arrays = {
        b"tokenizer.tts_dicts": [b"lexicon", b"broken"],
        b"tokenizer.tts_dict.lexicon.keys": [b"hello"],
        b"tokenizer.tts_dict.lexicon.values": [b'{"phones": "h eh l ow"}'],
        b"tokenizer.tts_dict.broken.keys": [b"a"],
        b"tokenizer.tts_dict.broken.values": [],
    }
    lib = importlib.import_module("llama_cpp.llama_cpp")
    monkeypatch.setattr(lib, "llama_model_meta_arr_n", lambda model, key: len(arrays[key]) if key in arrays else -1)
    monkeypatch.setattr(lib, "llama_model_meta_arr_str", lambda model, key, index: arrays[key][index])
    del generator._tts_template
    llama._model.model_chat_template.return_value = "{{ tts_dict('lexicon', 'hello').phones }} {{ tts_dict('lexicon', 'missing') }}"
    generator.create_speech(llama=llama, text="hello")
    assert state.prompts[-1][0] == b"h eh l ow None"
    lookup = generator._tts_template.environment.globals["tts_dict"]
    for name in ("broken", "missing"):
        with pytest.raises(KeyError, match="unknown dictionary"):
            lookup(name, "a")
    with pytest.raises(TypeError, match="must be strings"):
        lookup("lexicon", 1)


def test_tts_delivery_validation_before_decode(audio_pipeline):
    generator, llama, backend, state, _, _ = audio_pipeline
    for field, values in {
        "speed": (0, -1, float("nan"), float("inf"), 1e39, 1e-50, True),
        "loudness": (1, float("nan"), float("-inf"), -1e39, True),
        "cfg_scale": (-1, float("nan"), float("inf"), 1e39, 1e-50, True),
        "flow_steps": (-1, 1025, 1.5, True),
    }.items():
        for value in values:
            with pytest.raises(ValueError, match=field + " must"):
                generator.create_speech(llama=llama, text="hello", **{field: value})

    for kind in (1, 2, 3, 5, 6, 7, 8, KOKORO, TINY_VOCA, VOXCPM2):
        state.kind = kind
        for field, value, supported in (
            ("speed", 1.1, (7, KOKORO, TINY_VOCA)), ("loudness", -20, (7,)),
            ("cfg_scale", 1, (8, VOXCPM2)), ("flow_steps", 4, (8, VOXCPM2)),
        ):
            if kind not in supported:
                with pytest.raises(ValueError, match="Non-default .*" + field):
                    generator.create_speech(llama=llama, text="hello", **{field: value})
    backend.mtmd_helper_gen_audio_init.assert_not_called()
    llama.reset.assert_not_called()


@pytest.mark.parametrize("multilingual,cfg,sequences,unified,error", [
    (False, False, 1, False, None),
    (True, False, 2, True, "classifier_free_guidance=true"),
    (True, None, 2, True, "missing CFG query"),
    (True, True, 1, True, "n_seq_max=2, kv_unified=True"),
    (True, True, 2, False, "n_seq_max=2, kv_unified=True"),
    (True, True, 2, True, None), (True, True, 4, True, None),
])
def test_tts_chatterbox_cfg_and_reference(audio_pipeline, multilingual, cfg, sequences, unified, error):
    generator, llama, backend, state, _, _ = audio_pipeline
    native = importlib.import_module("llama_cpp.mtmd_cpp")
    state.kind, state.multilingual = 5, multilingual
    llama._ctx.n_seq_max = lambda: sequences
    llama.context_params.n_seq_max = sequences
    llama.context_params.kv_unified = unified
    query = llama._model.classifier_free_guidance
    query.return_value = cfg
    if cfg is None:
        query.side_effect = RuntimeError("missing CFG query")
    generator.capabilities = native.mtmd_helper_cap(audio_gen=True, audio_gen_spk_ref=False)
    if error is None:
        for _ in range(2):
            assert generator.create_speech(llama=llama, text="hello", speaker_reference=b"RIFF0000WAVE").finish_reason == "stop"
        assert state.speaker == 789
        assert backend.mtmd_bitmap_free.call_count == 2
    else:
        with pytest.raises((ValueError, RuntimeError), match=error):
            generator.create_speech(llama=llama, text="hello", speaker_reference=b"RIFF0000WAVE")
        backend.mtmd_helper_gen_audio_init.assert_not_called()
    assert query.call_count == (0 if not multilingual else 2 if error is None else 1)
    assert llama._ctx.n_seq_max() == llama.context_params.n_seq_max == sequences
    assert llama.context_params.kv_unified is unified


@pytest.mark.parametrize("kind,reference_cap,audio_cap,accepted", [
    (1, True, False, True), (1, False, True, False),
    (6, False, True, True), (6, False, False, False),
    (VOXCPM2, False, True, True), (VOXCPM2, False, False, False),
])
def test_tts_reference_uses_generation_capability(audio_pipeline, kind, reference_cap, audio_cap, accepted):
    generator, llama, backend, state, sampler, _ = audio_pipeline
    native = importlib.import_module("llama_cpp.mtmd_cpp")
    state.kind = kind
    generator.capabilities = native.mtmd_helper_cap(audio_gen=True, audio_gen_spk_ref=reference_cap, audio=audio_cap)
    generator.is_support_audio = audio_cap
    request = dict(llama=llama, text="hello", speaker_reference=b"RIFF0000WAVE")
    if not accepted:
        with pytest.raises(ValueError, match="reference audio"):
            generator.create_speech(**request)
        backend.mtmd_helper_gen_audio_init.assert_not_called()
        return

    if kind == VOXCPM2:
        llama._ctx.n_seq_max = lambda: 1
        llama.context_params.kv_unified = False
        for steps in (2, 32):
            audio = generator.create_speech(**request, cfg_scale=1.5, flow_steps=steps, temperature=0.5)
            assert audio.finish_reason == "stop" and audio.sample_rate == 48000
            assert state.guidance == (1.5, steps) and state.frame_temperature == 0.5
        sampler.assert_not_called()
        llama._model.classifier_free_guidance.assert_not_called()
    else:
        for transcript in ("早上好", None):
            audio = generator.create_speech(**request, speaker_ref_text=transcript)
            assert audio.finish_reason == "stop"
            assert state.speaker == 789
            assert state.speaker_ref_text == (transcript.encode() if transcript else None)
    assert backend.mtmd_bitmap_free.call_args_list == [((789,), {}), ((789,), {})]


@pytest.mark.parametrize("kind", [KOKORO, TINY_VOCA], ids=["kokoro", "tiny-voca"])
def test_tts_phoneme_model_voices_speed_and_template(audio_pipeline, kind):
    generator, llama, backend, state, sampler, _ = audio_pipeline
    state.kind, state.voices = kind, 2

    def pronounce(ctx, word, buf, size):
        assert ctx == generator.mtmd_ctx and word == b"word" and size == len(buf)
        buf.value = b"W ER1 D"
        return len(buf.value) if kind == TINY_VOCA else 0

    backend.mtmd_gen_audio_g2p = pronounce
    llama._model.model_chat_template.return_value = None
    generator.create_speech(llama=llama, text="h ə l ˈoʊ", speed=1.25)
    assert state.prompts[-1][0] == "h ə l ˈoʊ".encode() and state.delivery == (1.25, 0)
    backend.mtmd_gen_audio_get_voice.assert_called_with(generator.mtmd_ctx, b"default")
    llama._model.model_chat_template.return_value = (
        "{% set phones = [voice] %}{% set _ = phones.append(tts_g2p(messages[0].content) or 'unknown') %}"
        "{{ phones | join(' ') }}"
    )
    generator.create_speech(llama=llama, text="word", voice="alba")
    assert state.prompts[-1][0] == (b"alba W ER1 D" if kind == TINY_VOCA else b"alba unknown")
    # The raw request bypasses the cached template, including its G2P callback.
    phonemes = "h ə l ˈoʊ <sp> w ˈɜː l d ." if kind == TINY_VOCA else "həlˈO wˈɜɹld."
    audio = generator.create_speech(llama=llama, text=phonemes, voice="alba", speed=1.25, raw_prompt=True)
    assert audio.finish_reason == "stop" and state.prompts[-1][0] == phonemes.encode()
    assert state.delivery == (1.25, 0)
    assert backend.mtmd_bitmap_free.call_count == 3
    sampler.assert_not_called()


@pytest.mark.parametrize("failure", ["projector", "capabilities", "helper"])
def test_tts_retries_initialization_then_rejects_rebinding(audio_pipeline, failure):
    generator, llama, backend, _, _, _ = audio_pipeline
    generator.mtmd_ctx = generator._bound_model = None
    llama.model, llama.n_threads = 654, 2
    other = SimpleNamespace(**{**vars(llama), "model": 655})
    backend.mtmd_helper_log_set = Mock()
    backend.mtmd_context_params_default = SimpleNamespace
    backend.mtmd_init_from_file = Mock(side_effect=[None if failure == "projector" else 111, 222])
    backend.mtmd_get_marker = Mock(return_value=b"<media>")
    cap = SimpleNamespace(audio=True, vision=False, video=False, audio_gen_spk_ref=True)
    backend.mtmd_helper_get_capabilities = Mock(return_value=cap)
    if failure == "capabilities":
        backend.mtmd_helper_get_capabilities.side_effect = [RuntimeError("capability query"), cap]
    if failure == "helper":
        backend.mtmd_helper_gen_audio_init.side_effect = [None, 456]
    with pytest.raises((ValueError, RuntimeError), match="Failed to load mtmd.*native logs|capability query|initialize TTS helper"):
        generator.create_speech(llama=other, text="hello")
    assert generator._bound_model is generator.mtmd_ctx is generator._audio_ctx is None
    assert [call.args[0] for call in backend.mtmd_free.call_args_list] == ([] if failure == "projector" else [111])
    generator.create_speech(llama=llama, text="hello")
    assert generator._bound_model is llama
    with pytest.raises(ValueError, match="different Llama"):
        generator.create_speech(llama=other, text="hello")
    generator.close()
    backend.mtmd_helper_gen_audio_free.assert_called_once_with(456)
    assert backend.mtmd_free.call_args.args == (222,)
    with pytest.raises(RuntimeError, match="closed"):
        generator.create_speech(llama=llama, text="hello")


@pytest.mark.parametrize("invalid", ["embeddings", "pooling", "closed", "batch"])
def test_tts_rejects_unusable_llama_context(audio_pipeline, invalid):
    generator, llama, backend, _, _, _ = audio_pipeline
    if invalid == "embeddings":
        llama.context_params.embeddings = False
    elif invalid == "pooling":
        llama._ctx.pooling_type = lambda: 1
    elif invalid == "closed":
        llama._ctx.ctx = None
    else:
        generator.batch_max_tokens = 0
    with pytest.raises((ValueError, RuntimeError)):
        generator.create_speech(llama=llama, text="hello")
    backend.mtmd_helper_gen_audio_init.assert_not_called()
    llama.reset.assert_not_called()


def test_tts_rejects_concurrent_use(audio_pipeline):
    generator, llama, backend, _, _, _ = audio_pipeline
    with generator._request_lock:
        with pytest.raises(RuntimeError, match="already synthesizing"):
            generator.create_speech(llama=llama, text="hello")
        with pytest.raises(RuntimeError, match="during synthesis"):
            generator.close()
    assert generator.create_speech(llama=llama, text="hello").finish_reason == "stop"


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("format", ["wav", "pcm_f32"])
def test_generated_audio_wav_save(tmp_path, audio_pipeline, channels, format):
    import wave

    generator, llama, _, state, _, output = audio_pipeline
    state.channels = channels
    result = generator.create_speech(llama=llama, text="hello", response_format=format)
    assert result.channels == channels and result.n_samples == 4 // channels
    assert result.duration == result.n_samples / result.sample_rate
    path = tmp_path / ("speech.wav" if format == "wav" else "speech.pcm")
    result.save(path)
    assert path.read_bytes() == result.data
    if format == "pcm_f32":
        assert result.data == output.raw[:-1]
        assert len(result.data) == result.n_samples * channels * 4
        return
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == channels
        assert wav.getnframes() == result.n_samples
        assert wav.getframerate() == result.sample_rate
        assert wav.readframes(result.n_samples) == b"\x00\x00\x01\x00\xff\xff\x00\x00"


@pytest.mark.parametrize("values", [[], [float("nan"), 0.0], [float("inf"), 0.0], [-1.0]*4, [0.0]*4, [0.2]*4, [-1.0, 1.0]*50, [2.0, 0.0]])
def test_tts_rejects_invalid_pcm(values):
    from llama_cpp.llama_multimodal import MTMDAudioGenerator
    with pytest.raises(RuntimeError):
        MTMDAudioGenerator._validate_audio(struct.pack(f"{len(values)}f", *values), "pcm_f32", 24000, len(values))


def test_tts_audio_validation_keeps_quiet_speech_and_checks_lengths():
    from llama_cpp.llama_multimodal import MTMDAudioGenerator
    payload = struct.pack("4f", 0, 1e-8, -1e-8, 0)
    MTMDAudioGenerator._validate_audio(payload, "pcm_f32", 24000, 4)
    MTMDAudioGenerator._validate_audio(payload, "pcm_f32", 24000, 2, 2)
    for channels in (0, -1):
        with pytest.raises(RuntimeError, match="channel count"):
            MTMDAudioGenerator._validate_audio(payload, "pcm_f32", 24000, 4, channels)
    with pytest.raises(RuntimeError, match="constant signal"):
        MTMDAudioGenerator._validate_audio(struct.pack("4f", 0.1, -0.1, 0.1, -0.1), "pcm_f32", 24000, 2, 2)
    with pytest.raises(RuntimeError, match="byte length"):
        MTMDAudioGenerator._validate_audio(payload, "pcm_f32", 24000, 5)
    with pytest.raises(RuntimeError, match="malformed WAV"):
        MTMDAudioGenerator._validate_audio(b"bad", "wav", 24000, 4)


@pytest.fixture(scope="module", params=["plain", "ngram", "mtp", "mtp-device"])
def vision_model(request):
    from llama_cpp import Llama
    from llama_cpp.llama_multimodal import Qwen35ChatHandler
    from llama_cpp.llama_speculative import SpecConfig, SpeculativeType
    paths = [os.environ.get(name) for name in
             ("LLAMA_TEST_HYBRID_MODEL", "LLAMA_TEST_MMPROJ")]
    if not all(paths):
        if os.environ.get("GITHUB_ACTIONS") == "true":
            pytest.fail("LLAMA_TEST_HYBRID_MODEL and LLAMA_TEST_MMPROJ are required in Actions")
        pytest.skip("Set LLAMA_TEST_HYBRID_MODEL and LLAMA_TEST_MMPROJ for media tests")
    assert all(os.path.isfile(path) for path in paths), paths
    spec = None
    if request.param == "ngram":
        spec = SpecConfig(spec_type=SpeculativeType.NGRAM_MAP_K, ngram_size_n=2, ngram_size_m=4)
    elif request.param in ("mtp", "mtp-device"):
        spec = SpecConfig(spec_type=SpeculativeType.DRAFT_MTP, draft_n_max=3)
    with Qwen35ChatHandler(
        mmproj_path=paths[1], use_gpu=False, image_max_tokens=64, verbose=False, enable_thinking=False,
    ) as handler, closing(Llama(
        model_path=paths[0], chat_handler=handler, n_ctx=512, n_batch=32, n_ubatch=32,
        n_gpu_layers=0, verbose=False, ctx_checkpoints=4, speculative=spec,
    )) as llm:
        if request.param == "mtp-device":
            llm._ctx.n_rs_seq = lambda: 0
            llm.speculative._use_native_draft_rollback = False
        yield llm, handler


def _color_png(color):
    import io
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGB", (256, 256), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _color_chat(llm, color, stream=False, *, prompt="Name the color. Answer in one word.", max_tokens=8):
    import base64
    url = "data:image/png;base64," + base64.b64encode(_color_png(color)).decode()
    result = llm.create_chat_completion(messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": prompt},
    ]}], max_tokens=max_tokens, temperature=0, seed=42, stream=stream)
    return result if stream else result["choices"][0]["message"]["content"]


@pytest.mark.parametrize("vision_model", ["plain"], indirect=True, scope="module")
def test_real_media_batch_transfer_and_decode(vision_model, mtmd):
    import llama_cpp
    from llama_cpp import _ggml

    llm, handler = vision_model
    llm.reset()
    with handler.tokenize(llm, None, parts=[_color_png("blue")]) as request, ExitStack() as cleanup:
        cleanup.callback(llm.reset)
        chunks = (mtmd.mtmd_input_chunks_get(request._chunks, i)
                  for i in range(mtmd.mtmd_input_chunks_size(request._chunks)))
        chunk = next(c for c in chunks if handler._is_image_chunk(mtmd.mtmd_input_chunk_get_type(c)))
        count = mtmd.mtmd_input_chunk_get_n_tokens(chunk)
        batch = mtmd.mtmd_batch_init(handler.mtmd_ctx)
        assert batch
        cleanup.callback(mtmd.mtmd_batch_free, batch)
        dst = llama_cpp.llama_batch_ext_init(llm.ctx)
        assert dst
        cleanup.callback(llama_cpp.llama_batch_ext_free, dst)
        transfer = mtmd.mtmd_batch_transfer_output
        for _ in range(2):
            mtmd.mtmd_batch_clear(batch)
            assert transfer(batch, chunk, dst, 0, 0, 0, 1) < 0
            assert mtmd.mtmd_batch_add_chunk(batch, chunk) == 0
            assert mtmd.mtmd_batch_encode(batch) == 0
        assert transfer(batch, chunk, dst, 0, 0, count, 1) < 0
        assert transfer(batch, chunk, dst, 0, 0, 1, 1) == 0

        # Append a row from the borrowed host view to the same destination.
        width = llm.n_embd_inp()
        src = _ggml.ggml_tensor(type=_ggml.GGMLType.GGML_TYPE_F32)
        src.ne[:] = (width, count, 1, 1)
        row_bytes = ctypes.sizeof(ctypes.c_float) * width
        src.nb[:] = (ctypes.sizeof(ctypes.c_float), row_bytes, row_bytes * count, row_bytes * count)
        src.data = ctypes.cast(mtmd.mtmd_batch_get_output_embd(batch, chunk), ctypes.c_void_p)
        assert llama_cpp.llama_batch_ext_add_embd_tensor(dst, 0, src, count, 1) == -2
        assert llama_cpp.llama_batch_ext_add_embd_tensor(dst, 0, src, 0, 1) == 1

        ranges = Mock(return_value=0)
        on_range = mtmd.mtmd_helper_post_decode_range_callback(ranges)
        past = llama_cpp.llama_pos()
        assert mtmd.mtmd_helper_decode_batch_chunk(
            handler.mtmd_ctx, llm.ctx, chunk, batch, 0, 0, llm.n_batch, ctypes.byref(past), on_range, None
        ) == 0
        assert [call.args for call in ranges.call_args_list] == [
            (i, min(llm.n_batch, count - i), None) for i in range(0, count, llm.n_batch)
        ]
        assert past.value == mtmd.mtmd_input_chunk_get_n_pos(chunk)


def test_real_inkling2_image_chat_with_dspark(monkeypatch):
    import re
    from llama_cpp import Llama
    from llama_cpp.llama_multimodal import GenericMTMDChatHandler
    from llama_cpp.llama_speculative import SpecConfig, SpeculativeType

    paths = [os.environ.get(f"LLAMA_TEST_INKLING2_{name}") for name in ("MODEL", "MMPROJ", "DSPARK")]
    if not all(paths):
        pytest.skip("Set LLAMA_TEST_INKLING2_MODEL, LLAMA_TEST_INKLING2_MMPROJ and LLAMA_TEST_INKLING2_DSPARK")
    model, mmproj, sidecar = paths
    gpu_layers = int(os.environ.get("LLAMA_TEST_N_GPU_LAYERS", "0"))
    spec = SpecConfig(spec_type=SpeculativeType.DRAFT_DSPARK, draft_model_path=sidecar,
                      draft_n_max=4, draft_n_gpu_layers=gpu_layers)
    with GenericMTMDChatHandler(
        chat_format=None, mmproj_path=mmproj, use_gpu=gpu_layers != 0, verbose=False,
        extra_template_arguments={"reasoning_effort": "none"},
    ) as handler, closing(Llama(
        model_path=model, chat_handler=handler, speculative=spec,
        n_ctx=2048, n_batch=32, n_ubatch=32, n_gpu_layers=gpu_layers, verbose=False,
    )) as llm:
        engine = llm.speculative
        assert engine.has_markov_context
        original = engine.process_media
        rows = []

        def capture(batch):
            rows.append(batch.n_tokens)
            original(batch)

        monkeypatch.setattr(engine, "process_media", capture)
        responses = {}
        for color in ("red", "blue", "red"):
            rows.clear()
            answer = _color_chat(
                llm, color, prompt="What is the dominant color of the image? Describe it in one short sentence.",
                max_tokens=128,
            )
            assert answer and re.search(rf"\b{color}\b", answer, re.IGNORECASE)
            assert len(rows) > 1 and 0 < max(rows) <= llm.n_batch
            stats = llm.last_speculative_stats
            assert stats["drafted"] > 0 and stats["verified"] > 0
            if color in responses:
                assert answer == responses[color]
            responses[color] = answer


def test_real_media_image_reuse_and_retry(vision_model, monkeypatch):
    import numpy as np

    llm, handler = vision_model
    references = {}
    ledgers = {}
    engine = llm.speculative
    is_mtp = getattr(engine, "process_media", None) is not None
    media_rows = []
    if is_mtp:
        process_media = engine.process_media

        def consume(batch):
            media_rows.append(batch.n_tokens)
            target_h = engine._copy_rows(llm._ctx.get_embeddings_nextn(), batch.n_tokens, engine.n_embd)
            result = process_media(batch)
            np.testing.assert_array_equal(engine.pending_h, target_h[-1])
            assert engine.draft_context.memory_seq_pos_max(0) == llm._ctx.memory_seq_pos_max(0)
            return result
        monkeypatch.setattr(engine, "process_media", consume)
    for color in ("red", "blue"):
        # Keep the cold reference on the same decoding path: quantized target-only
        # and MTP verification batches need not produce identical greedy text.
        llm.reset()
        media_rows.clear()
        references[color] = _color_chat(llm, color)
        assert references[color]
        if is_mtp:
            assert len(media_rows) > 1 and max(media_rows) <= llm.n_batch
            stats = llm.last_speculative_stats
            assert stats["drafted"] > 0 and stats["verified"] > 0
            assert stats["checkpoint_device_captures" if not engine._use_native_draft_rollback
                         else "checkpoint_native_captures"] > 0
        ledgers[color] = [int(t) for t in llm._input_ids if t < 0]
        assert ledgers[color]
    assert ledgers["red"] != ledgers["blue"]
    for color in ("red", "red", "blue"):
        assert _color_chat(llm, color) == references[color]
    with closing(_color_chat(llm, "red", stream=True)) as stream:
        next(stream)
        next(stream)
    assert _color_chat(llm, "blue") == references["blue"]

    # Fail after committing the red image, then retry against the same cold blue reference.
    helper = "mtmd_helper_decode_image_chunk" if is_mtp else "mtmd_helper_eval_chunk_single"
    decode = getattr(handler._mtmd_cpp, helper)
    committed = []

    def fail_after_commit(*args):
        assert decode(*args) == 0
        committed.append(llm._ctx.memory_seq_pos_max(0))
        return 1

    with monkeypatch.context() as patch:
        patch.setattr(handler._mtmd_cpp, helper, fail_after_commit)
        with pytest.raises(ValueError, match="Media evaluation failed"):
            _color_chat(llm, "red")
    assert committed and committed[0] >= 0
    assert llm.n_tokens == 0 and llm._ctx.memory_seq_pos_max(0) == -1
    assert llm._prefilled_prompt is None and llm._restored_logits is None
    assert not llm._hybrid_cache_mgr.checkpoints
    if is_mtp:
        assert engine.draft_context.memory_seq_pos_max(0) == -1
        assert not engine.pending_h.any()
    assert _color_chat(llm, "blue") == references["blue"]
    llm.reset()
