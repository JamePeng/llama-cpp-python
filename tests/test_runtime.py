import os
import sys
import ctypes
import json
import multiprocessing
import pickle
import threading
import gc
import weakref
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from contextlib import closing, contextmanager, nullcontext
from functools import partial

import pytest
import numpy as np

import llama_cpp
import llama_cpp._internals as internals
from llama_cpp.llama_embedding import LlamaEmbedding, LLAMA_POOLING_TYPE_NONE

MODEL = "./vendor/llama.cpp/models/ggml-vocab-llama-spm.gguf"


@contextmanager
def _native_batch(ctx):
    batch = llama_cpp.llama_batch_ext_init(ctx)
    assert batch
    try:
        yield batch
    finally:
        llama_cpp.llama_batch_ext_free(batch)


def _last_logits(model, context=None):
    context = model._ctx if context is None else context
    return np.ctypeslib.as_array(context.get_logits_ith(-1), shape=(model.n_vocab(),))


def _uses_mrope(model):
    return model._model.rope_type() in (
        llama_cpp.llama_rope_type.LLAMA_ROPE_TYPE_MROPE,
        llama_cpp.llama_rope_type.LLAMA_ROPE_TYPE_IMROPE,
    )


def _required_model_path(variable):
    path = os.environ.get(variable)
    if not path:
        if os.environ.get("GITHUB_ACTIONS") == "true":
            pytest.fail(f"{variable} is required in Actions")
        pytest.skip(f"Set {variable} to run real-model tests")
    assert os.path.isfile(path), path
    return path


def test_native_context_parameter_layouts():
    """Compare ctypes layouts and enum values with the checked-out vendor sources."""
    from llama_cpp import _ggml, mtmd_cpp
    from llama_cpp.llama_speculative import SpeculativeType

    vendor = Path(__file__).resolve().parents[1] / "vendor/llama.cpp"
    modules = {"ggml": _ggml, "llama": llama_cpp, "mtmd": mtmd_cpp}
    sources = {}

    def read_body(path, kind, name):
        """Read a C enum or struct body, ignoring commented-out declarations."""
        if path not in sources:
            source = (vendor / path).read_text(encoding="utf-8")
            sources[path] = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
        match = re.search(rf"\b{kind}\s+{name}" r"\s*\{([^{}]*)\}", sources[path])
        assert match, f"Missing {kind} {name} in {path}"
        return match[1]

    # Preserve explicit IDs and gaps as well as implicitly numbered entries.
    for header, name, enum_type in (
        ("ggml/include/ggml.h", "ggml_type", _ggml.GGMLType),
        ("ggml/include/ggml.h", "ggml_ftype", _ggml.GGMLFType),
        ("ggml/include/ggml-backend.h", "ggml_backend_buffer_usage", _ggml.GGMLBackendBufferUsage),
        ("ggml/include/ggml-backend.h", "ggml_backend_dev_type", _ggml.GGMLBackendDevType),
        ("ggml/include/ggml-backend.h", "ggml_backend_meta_split_axis", _ggml.GGMLBackendMetaSplitAxis),
        ("include/llama.h", "llama_ftype", llama_cpp.llama_ftype),
        ("common/common.h", "common_speculative_type", SpeculativeType),
        ("tools/mtmd/mtmd.h", "mtmd_gen_audio_type", mtmd_cpp.mtmd_gen_audio_type),
        ("tools/mtmd/mtmd.h", "mtmd_video_template", mtmd_cpp.mtmd_video_template),
        ("tools/mtmd/mtmd-helper.h", "mtmd_helper_media_type", mtmd_cpp.mtmd_helper_media_type),
    ):
        body = read_body(header, "enum", name)
        expected, value = {}, -1
        for entry in filter(None, map(str.strip, body.split(","))):
            key, explicit, number = entry.partition("=")
            value = int(number, 0) if explicit else value + 1
            expected[key.strip().removeprefix("COMMON_SPECULATIVE_TYPE_")] = value
        assert enum_type.__members__ == expected, name

    # ggml_context is opaque in ggml.h. Its layout lives in ggml.c.
    cases = (
        ("ggml/src/ggml.c", "ggml_context"),
        ("ggml/include/ggml-alloc.h", "ggml_tallocr"),
        *(("ggml/include/ggml-backend.h", name) for name in (
            "ggml_backend_feature", "ggml_backend_meta_split_state", "ggml_backend_graph_copy",
        )),
        ("include/llama.h", "llama_model_params"),
        ("include/llama.h", "llama_context_params"),
        ("include/llama.h", "llama_model_probe_data"),
        ("include/llama.h", "llama_model_quantize_params"),
        ("src/llama-ext.h", "llama_test_moe_cache_borrow_info"),
        ("src/llama-ext.h", "llama_test_moe_cache_host_info"),
        ("tools/mtmd/mtmd.h", "mtmd_context_params"),
        *(("tools/mtmd/mtmd.h", name) for name in (
            "mtmd_caps", "mtmd_gen_audio_info", "mtmd_gen_inp", "mtmd_gen_out", "mtmd_gen_state_params",
        )),
        ("tools/mtmd/mtmd-helper.h", "mtmd_helper_cap"),
        ("tools/mtmd/mtmd-helper.h", "mtmd_helper_gen_audio_inp"),
        *(('tools/mtmd/mtmd-helper.h', name) for name in (
            'mtmd_helper_video_stream_info', 'mtmd_helper_video_decoder',
            'mtmd_helper_video_init_params', 'mtmd_helper_init_opt', 'mtmd_helper_media_meta',
        )),
    )
    for header, name in cases:
        body = read_body(header, "struct", name)
        scalars = {"uint32_t": ctypes.c_uint32, "int32_t": ctypes.c_int32,
                   "int": ctypes.c_int, "int64_t": ctypes.c_int64, "float": ctypes.c_float, "bool": ctypes.c_bool,
                   "double": ctypes.c_double, "size_t": ctypes.c_size_t, "llama_seq_id": ctypes.c_int32}
        pointers = {"ggml_backend_sched_eval_callback", "ggml_abort_callback", "ggml_backend_buffer_t",
                    "mtmd_progress_callback", "ggml_backend_dev_t", "llama_progress_callback"}
        scalars['struct mtmd_helper_video_init_params'] = mtmd_cpp.mtmd_helper_video_init_params
        # Function-pointer fields have pointer storage; their signatures are checked separately.
        body = re.sub(r'[^;]+?\(\*(\w+)\)\([^;]*\)', r'void * \1', body)
        fields = []
        for declaration in body.split(";"):
            if not declaration.strip():
                continue
            match = re.fullmatch(r"\s*(.*?)\s+(\w+)\s*(?:\[([^]]+)\])?\s*", declaration)
            assert match, f"Unsupported vendor declaration: {declaration}"
            c_type, field = " ".join(match[1].split()), match[2]
            if "*" in c_type or c_type in pointers:
                field_type = ctypes.c_void_p
            elif c_type.startswith("enum "):
                field_type = ctypes.c_int
            else:
                assert c_type in scalars, f"Unsupported vendor field type: {c_type}"
                field_type = scalars[c_type]
            if match[3]:
                # Fixed arrays may use a product of literals and header constants.
                count = 1
                for factor in map(str.strip, match[3].split("*")):
                    if not factor.isdecimal():
                        define = re.search(rf"^#define\s+{factor}\s+(\d+)\b", sources[header], re.M)
                        assert define, f"Unknown array bound: {factor}"
                        factor = define[1]
                    count *= int(factor)
                field_type *= count
            fields.append((field, field_type))
        expected = type("VendorParams", (ctypes.Structure,), {"_fields_": fields})
        module = modules[name.partition("_")[0]]
        actual = getattr(module, name)
        if not hasattr(actual, "_fields_"):  # A C struct tag may also name a function.
            actual = getattr(module, name + "_t")
        assert [field for field, _ in actual._fields_] == [field for field, _ in fields], name
        assert (ctypes.sizeof(actual), ctypes.alignment(actual)) == (ctypes.sizeof(expected), ctypes.alignment(expected)), name
        for (field, actual_type), (_, expected_type) in zip(actual._fields_, fields):
            assert getattr(actual, field).offset == getattr(expected, field).offset, (name, field)
            # Pointer declarations may use typed handles or callbacks. Preserve scalar signedness.
            if expected_type is not ctypes.c_void_p:
                assert actual_type is expected_type, (name, field)
            assert (ctypes.sizeof(actual_type), ctypes.alignment(actual_type)) == (ctypes.sizeof(expected_type), ctypes.alignment(expected_type)), (name, field)

    limit = re.search(r"^#define\s+LLAMA_MAX_POOL_SPANS\s+(\d+)\b", sources["src/llama-ext.h"], re.M)
    assert limit and llama_cpp.LLAMA_MAX_POOL_SPANS == int(limit[1])


def test_context_options_validation_and_restore(monkeypatch, tmp_path):
    lib, cls = internals.llama_cpp, llama_cpp.Llama
    f32, bf16 = llama_cpp.GGMLType.GGML_TYPE_F32, llama_cpp.GGMLType.GGML_TYPE_BF16
    native = lib.llama_context_default_params()
    assert native.moe_cache_host_size == 0 and native.kv_offload_dir is None and native.type_act == f32
    monkeypatch.setattr(cls, "_Llama__backend_initialized", True)
    defaults = Mock(side_effect=lib.llama_context_params)
    monkeypatch.setattr(lib, "llama_context_default_params", defaults)
    monkeypatch.setattr(lib, "llama_model_default_params", lib.llama_model_params)
    load = Mock(side_effect=RuntimeError("model load boundary"))
    monkeypatch.setattr(internals, "LlamaModel", load)
    for invalid in (False, 0.0, "30", -1, 1, 2**32 + 30):
        with pytest.raises(ValueError, match="type_act"):
            cls(MODEL, type_act=invalid, verbose=False)
    overflow = ctypes.c_size_t(-1).value + 1
    for device, host in ((0, 1), (1024, -1), (1024, overflow), (overflow, 1)):
        with pytest.raises(ValueError, match="moe_cache_"):
            cls(MODEL, moe_cache_size=device, moe_cache_host_size=host, verbose=False)
    for share in (-0.1, 1.1, float("nan"), float("inf"), float("-inf")):
        with closing(object.__new__(cls)) as model:
            with pytest.raises(ValueError, match="moe_cache_cpu_share"):
                model.__init__(MODEL, moe_cache_cpu_share=share, verbose=False)
    monkeypatch.setattr(sys, "platform", "win32")
    for directory, error in ((tmp_path, "Linux and macOS"), ("bad\0path", "NUL")):
        with pytest.raises(ValueError, match=f"kv_offload_dir.*{error}"):
            cls(MODEL, kv_offload_dir=directory, verbose=False)
    defaults.assert_not_called()
    load.assert_not_called()

    # Use a non-ASCII directory to verify filesystem encoding and restoration from saved state.
    path = tmp_path / "kv-缓存"
    path.mkdir()
    for platform, share, directory, act in (
        ("win32", 0.0, "", None), ("linux", 0.5, path, bf16), ("darwin", 1.0, str(path), f32),
    ):
        monkeypatch.setattr(sys, "platform", platform)
        encoded = os.fsencode(directory) if directory else None
        with closing(object.__new__(cls)) as model:
            with pytest.raises(RuntimeError, match="model load boundary"):
                model.__init__(MODEL, moe_cache_size=1024, moe_cache_cpu_share=share, moe_cache_host_size=4096,
                               kv_offload_dir=directory, type_act=act, verbose=False)
            assert model.context_params.moe_cache_cpu_share == pytest.approx(share)
            assert model.context_params.kv_offload_dir == encoded
            model.chat_format = model.chat_handler = model.speculative_config = None
            state = model.__getstate__()
        assert state["moe_cache_cpu_share"] == pytest.approx(share)
        assert state["moe_cache_host_size"] == 4096
        assert state["kv_offload_dir"] == (str(directory) if directory else None)
        assert state["type_act"] == (f32 if act is None else act)

        legacy = state.copy()
        del legacy["type_act"]
        del legacy["moe_cache_cpu_share"]
        del legacy["moe_cache_host_size"]
        del legacy["kv_offload_dir"]
        for settings, expected, kv_dir in ((state, share, encoded), (legacy, 0.0, None)):
            with closing(object.__new__(cls)) as restored:
                with pytest.raises(RuntimeError, match="model load boundary"):
                    restored.__setstate__(settings)
                assert restored.context_params.moe_cache_cpu_share == pytest.approx(expected)
                assert restored.context_params.moe_cache_size == 1024
                assert restored.context_params.moe_cache_host_size == settings.get("moe_cache_host_size", 0)
                assert restored.context_params.kv_offload_dir == kv_dir
                assert restored.context_params.type_act == settings.get("type_act", f32)


def test_server_context_options_reach_model(monkeypatch):
    """Check CLI and configuration values before constructing the native model."""
    import argparse
    import inspect
    pytest.importorskip("pydantic_settings")
    from llama_cpp.server.cli import add_args_from_model, parse_model_from_args
    from llama_cpp.server.model import LlamaProxy
    from llama_cpp.server.settings import ConfigFileSettings, ModelSettings

    parser = argparse.ArgumentParser()
    add_args_from_model(parser, ModelSettings)
    shared = ModelSettings.model_fields.keys() & inspect.signature(llama_cpp.Llama).parameters.keys()
    load = Mock()
    monkeypatch.setattr(llama_cpp, "Llama", load)
    monkeypatch.setenv("N_THREADS", "-1")
    monkeypatch.setenv("N_THREADS_BATCH", "-1")
    monkeypatch.setenv("LOG_FILTERS", '["CUDA Graph", "debug"]')
    monkeypatch.setenv("MOE_CACHE_CPU_SHARE", "0.5")
    for option, value, expected, layers, numa in (
        ("--act-type", "bf16", 30, "all", "2"), ("--type_act", "0", 0, "auto", "false"),
    ):
        args = parser.parse_args([
            "--model", MODEL, option, value, "--n_gpu_layers", layers, "--numa", numa,
            "--model_shards", "ple.gguf", "--load_mode", "mmap", "--lazy_mode", "on", "--n_cpu_moe", "12",
            "--moe_cache_size", "1024", "--moe_cache_host_size", "4096",
            "--n_keep", "32", "--n_rs_seq", "2", "--logits_all", "false",
            "--n_outputs_max", "8", "--n_outputs_max_per_seq", "4",
            "--type_k", "Q8_0", "--type_v", "1", "--kv_offload_dir", "",
            "--ctx_checkpoints", "4", "--checkpoint_interval", "128", "--checkpoint_on_device", "true",
            "--verbosity", "warn", "--log_filters_case_sensitive", "false",
            "--kv_overrides", "text=str:a:b=c", "flag=bool:false", "count=int:2", "scale=float:0.5",
        ])
        settings = parse_model_from_args(ModelSettings, args)
        LlamaProxy.load_llama_from_model_settings(settings)
        params = load.call_args.kwargs
        assert all(params[k] == getattr(settings, k) for k in shared - {"kv_overrides"})
        assert (params["load_mode"], params["lazy_mode"]) == (1, 2)
        assert (params["type_k"], params["type_v"], params["verbosity"]) == (8, 1, 2)
        assert params["log_filters"] == ["CUDA Graph", "debug"] and params["moe_cache_cpu_share"] == 0.5
        assert params["moe_cache_host_size"] == 4096
        assert params["type_act"] == expected
        assert params["n_gpu_layers"] == (-2 if layers == "all" else -1)
        assert params["numa"] == (2 if numa == "2" else False)
        assert params["n_threads"] == params["n_threads_batch"] == multiprocessing.cpu_count()
        assert params["kv_overrides"] == dict(text="a:b=c", flag=False, count=2, scale=0.5)
    for value in (False, "f16", 1, 30.0):
        with pytest.raises(ValueError, match="type_act"):
            ModelSettings(model=MODEL, type_act=value)
    # Repository loads must forward the same context options and explicit empty filters.
    config = ConfigFileSettings.model_validate_json(json.dumps({"models": [
        dict(model="*.gguf", hf_model_repo_id="org/model", cpu_moe=True, ctx_checkpoints=0,
             model_shards=["ple.gguf"], load_mtp=True, spm_infill=True, log_filters=[], verbosity=0)
    ]})).models[0]
    LlamaProxy.load_llama_from_model_settings(config)
    remote = load.from_pretrained.call_args.kwargs
    assert remote["log_filters"] == [] and remote["verbosity"] == 0
    assert all(remote[k] == getattr(config, k) for k in shared)
    for invalid in (dict(type_v="q8_0", flash_attn_type=0), dict(n_rs_seq=3, n_batch=4),
                    dict(n_seq_max=2, n_outputs_max=1, logits_all=False), dict(moe_cache_host_size=1)):
        with pytest.raises(ValueError):
            ModelSettings(model=MODEL, **invalid)
    for option, invalid in (
        ("numa", 5), ("n_gpu_layers", -3), ("n_threads", -2), ("lazy_mode", 3),
        ("n_cpu_moe", -1), ("moe_cache_cpu_share", 1.1), ("moe_cache_host_size", -1), ("checkpoint_interval", 0),
        ("ctx_checkpoints", -1), ("type_k", "bad"), ("type_v", 999), ("verbosity", "bad"),
        ("n_outputs_max", 1), ("n_rs_seq", -1),
    ):
        with pytest.raises(ValueError, match=option):
            ModelSettings(model=MODEL, **{option: invalid})
    for entry in ("missing=type", "flag=bool:typo", "count=int:bad", "=str:no-key"):
        with pytest.raises(ValueError, match="kv_overrides"):
            LlamaProxy.load_llama_from_model_settings(ModelSettings(model=MODEL, kv_overrides=[entry]))


@pytest.mark.parametrize("failing_query", ["model_desc", "model_size"])
def test_normal_model_metadata_fallback_after_context_creation(monkeypatch, failing_query):
    read_metadata = internals.LlamaModel.metadata
    context_ready = []
    with closing(object.__new__(llama_cpp.Llama)) as llama:
        def read(model):
            context_ready.append(getattr(llama, "_ctx", None) is not None)
            return read_metadata(model)

        monkeypatch.setattr(internals.LlamaModel, "metadata", read)
        monkeypatch.setattr(internals.LlamaModel, failing_query, Mock(side_effect=ValueError("unavailable")))
        llama.__init__(MODEL, vocab_only=True, n_ctx=64, n_gpu_layers=0, verbose=False)
        assert context_ready == [True]
        assert llama.decision_type is None and llama.metadata == {}
        assert llama.tokenize(b"hello")


def test_native_logger_keeps_errors_at_error_verbosity(monkeypatch, capsys):
    from llama_cpp import _logger

    monkeypatch.setattr(_logger, "_config", _logger.LoggerConfig(verbosity=_logger.LOG_LEVEL_ERROR, stderr=sys.stderr))
    monkeypatch.setattr(_logger, "_last_verbosity", _logger.LOG_LEVEL_ERROR)
    for level, message in enumerate((b"debug", b"info", b"warn", b"error", b"continued"), 1):
        _logger.ggml_log_callback(level, message + b"\n", None)
    assert capsys.readouterr().err == "error\ncontinued\n"


@pytest.mark.parametrize("kind", ["single", "shards", "duplicates", "vocab-failure"])
def test_model_shard_loading_preserves_order_and_ownership(tmp_path, monkeypatch, kind):
    main, extra = (tmp_path / name for name in ("model.gguf", "table-\u4e2d\u6587.gguf"))
    for path in (main, extra):
        path.write_bytes(b"gguf")
    lib, owned = internals.llama_cpp, object()
    single, free = Mock(return_value=owned), Mock()
    paths = []

    def load(files, count, params):
        paths.extend(files[i].decode("utf-8") for i in range(count))
        return owned

    monkeypatch.setattr(lib, "llama_model_load_from_file", single)
    monkeypatch.setattr(lib, "llama_model_load_from_splits", load)
    monkeypatch.setattr(lib, "llama_model_get_vocab", lambda _: None if kind == "vocab-failure" else object())
    monkeypatch.setattr(lib, "llama_model_free", free)
    shards = [] if kind == "single" else [extra]
    if kind == "duplicates":
        shards = [main, extra, extra]
    with pytest.raises(ValueError, match="get vocab") if kind == "vocab-failure" else nullcontext():
        with closing(internals.LlamaModel(path_model=str(main), shards=shards, params=object(), verbose=False)) as model:
            assert model.shards == (() if kind == "single" else (str(extra),))
    assert paths == ([] if kind == "single" else [str(main), str(extra)])
    assert single.call_count == int(kind == "single")
    free.assert_called_once_with(owned)


def test_model_shards_and_activation_settings_roundtrip():
    # Repeated main paths deduplicate without needing additional model files.
    with closing(llama_cpp.Llama(MODEL, model_shards=[MODEL, MODEL], vocab_only=True,
                                 type_act=llama_cpp.GGMLType.GGML_TYPE_BF16, n_ctx=64, n_batch=16, verbose=False)) as llm:
        state = llm.__getstate__()
        signature = llm._state_compatibility()
        assert signature["type_act"] == llama_cpp.GGMLType.GGML_TYPE_BF16
    assert state["model_shards"] == (MODEL, MODEL)
    with closing(llama_cpp.Llama(**state)) as restored:
        assert restored.model_shards == (MODEL, MODEL)
        assert restored._state_compatibility() == signature
    del state["type_act"]
    with closing(llama_cpp.Llama(**state)) as legacy:
        assert "type_act" not in legacy._state_compatibility()
        with pytest.raises(ValueError, match="configuration does not match"):
            legacy.load_state(SimpleNamespace(compatibility=signature))


def test_model_load_mode_and_context_queries():
    from llama_cpp import _ggml

    quant = llama_cpp.llama_model_quantize_default_params()
    assert not quant.dkl_probes
    tensor = _ggml.ggml_tensor()
    types = _ggml.GGMLType
    for width, expected in ((256, types.GGML_TYPE_Q4_K), (97, types.GGML_TYPE_F16)):
        tensor.ne[0] = width
        assert llama_cpp.llama_quant_get_fallback_type(ctypes.byref(tensor), types.GGML_TYPE_Q4_K) == expected

    mode = llama_cpp.llama_load_mode
    params = llama_cpp.llama_model_default_params()
    read_mode = ctypes.CFUNCTYPE(ctypes.c_int, llama_cpp.llama_model_params)(lambda p: p.load_mode)
    for requested in mode:
        params.load_mode = requested
        params.no_alloc = True
        assert read_mode(params) == mode.LLAMA_LOAD_MODE_NONE
        params.no_alloc = False
        assert read_mode(params) == requested
    with closing(llama_cpp.Llama(MODEL, vocab_only=True, n_ctx=64, no_alloc=True, verbose=False)) as model:
        state = model.__getstate__()
        assert state["no_alloc"] and state["load_mode"] == mode.LLAMA_LOAD_MODE_NONE
        assert llama_cpp.llama_model_n_layer_offload.restype is ctypes.c_uint32
        for name in ("n_layer", "n_layer_nextn", "n_layer_offload", "n_layer_swa", "n_embd_nextn"):
            native = getattr(llama_cpp, f"llama_model_{name}")(model.model)
            assert getattr(model, name)() == getattr(model._model, name)() == native, name
        assert model.uses_kv_rows() is model._ctx.uses_kv_rows() is llama_cpp.llama_uses_kv_rows(model.ctx)
        assert model.n_spans_max() == model._ctx.n_spans_max() == llama_cpp.llama_n_spans_max(model.ctx) > 0
        assert model.state_seq_compat_id() == model._ctx.state_seq_compat_id() == llama_cpp.llama_state_seq_compat_id(model.ctx)
        # A vocabulary-only model has no lazy weights or cached experts.
        dev = _ggml.ggml_backend_dev_by_type(_ggml.GGMLBackendDevType.GGML_BACKEND_DEVICE_TYPE_CPU)
        assert dev and llama_cpp.llama_get_memory_available() >= 0
        assert llama_cpp.llama_model_lazy_size(model.model) == 0
        assert llama_cpp.llama_model_moe_cache_host_experts_size(model.model) == 0
        assert not any(bytes(llama_cpp.llama_test_get_moe_cache_host_info(model.ctx)))
        assert llama_cpp.llama_model_moe_cache_borrow_n_tokens(model.model, dev) == 0
        assert llama_cpp.llama_get_moe_cache_borrow_size(model.ctx, dev) == 0
        assert isinstance(llama_cpp.llama_get_compute_shareable(model.ctx), bool)
    with pytest.raises(RuntimeError, match="closed model"):
        model.n_layer_offload()
    with closing(llama_cpp.Llama(**dict(state, no_alloc=False, load_mode=mode.LLAMA_LOAD_MODE_MMAP))) as model:
        assert model.model_params.load_mode == mode.LLAMA_LOAD_MODE_MMAP


def test_constructor_preserves_zero_seed():
    with closing(llama_cpp.Llama(MODEL, vocab_only=True, n_ctx=64, seed=0, verbose=False)) as model:
        assert model.__getstate__()["seed"] == 0


def test_pickle_preserves_embeddings_n_keep_and_speculative_config():
    from llama_cpp.llama_speculative import SpecConfig, SpeculativeType

    config = SpecConfig(spec_type=SpeculativeType.NGRAM_MAP_K, ngram_size_m=4)
    with closing(llama_cpp.Llama(MODEL, vocab_only=True, n_ctx=64, embeddings=True,
                                 n_keep=17, speculative=config, verbose=False)) as model:
        removed = {"draft_model", "last_n_tokens_size", "mul_mat_q", "use_mmap", "use_mlock", "use_direct_io"}
        assert removed.isdisjoint(model.__getstate__())
        payload = pickle.dumps(model)
    with closing(pickle.loads(payload)) as restored:
        assert restored.context_params.embeddings
        assert restored.n_keep == 17
        assert restored.speculative_config == config
        assert restored.speculative is not None


def test_removed_constructor_options_are_not_silently_ignored():
    for name, value, hint in (
        ("draft_model", None, "speculative"), ("draft_model", Mock(), "speculative"),
        ("use_mmap", False, "load_mode"), ("use_direct_io", True, "load_mode"),
        ("use_mlock", True, "load_mode"), ("last_n_tokens_size", 64, "penalty_last_n"),
        ("mul_mat_q", False, "backend"),
    ):
        with pytest.raises(TypeError, match=f"{name}.*{hint}"):
            llama_cpp.Llama(MODEL, **{name: value})
    with closing(object.__new__(llama_cpp.Llama)) as model:
        with pytest.raises(TypeError, match="draft_model.*speculative"):
            model.__setstate__(dict(model_path=MODEL, draft_model=Mock()))


@pytest.mark.parametrize("settings, expected, mode", [
    ({"embedding": True, "draft_model": None, "use_mmap": True, "use_mlock": True},
     True, llama_cpp.llama_load_mode.LLAMA_LOAD_MODE_MMAP_MLOCK),
    ({"embedding": True, "embeddings": False, "use_direct_io": True,
      "load_mode": llama_cpp.llama_load_mode.LLAMA_LOAD_MODE_NONE},
     False, llama_cpp.llama_load_mode.LLAMA_LOAD_MODE_NONE),
])
def test_restore_legacy_constructor_settings(settings, expected, mode):
    with closing(object.__new__(llama_cpp.Llama)) as model:
        model.__setstate__(dict(model_path=MODEL, vocab_only=True, n_ctx=64, verbose=False,
                                last_n_tokens_size=128, mul_mat_q=True, **settings))
        assert model.model_params.load_mode == mode
        assert model.context_params.embeddings == expected
        assert model.n_keep == 256


@pytest.mark.parametrize("options, expected_count", [
    ({}, 0),
    ({"use_infill": True}, 1),
    ({"use_infill": True, "mirostat_mode": 2}, 0),
])
def test_completion_native_infill_sampler(monkeypatch, options, expected_count):
    names = []
    with closing(llama_cpp.Llama(MODEL, vocab_only=True, n_ctx=64, verbose=False)) as model:
        def inspect_chain(*args, **kwargs):
            chain = model._sampling_ctx.sampler_chain.sampler
            for i in range(llama_cpp.llama_sampler_chain_n(chain)):
                names.append(llama_cpp.llama_sampler_name(llama_cpp.llama_sampler_chain_get(chain, i)))
            # The vocabulary fixture has no weights to decode the prompt.
            raise internals.LlamaDecodeAbort()

        monkeypatch.setattr(model, "eval", inspect_chain)
        model.create_completion("hello", max_tokens=1, **options)

    assert names
    assert names.count(b"infill") == expected_count
    if expected_count:
        assert names[-2] == b"infill"  # After candidate filters and before token selection.


def test_model_suppress_tokens_copies_native_storage(monkeypatch):
    for tokens in ([], [3, 1, 3]):
        storage = (ctypes.c_int32 * len(tokens))(*tokens)
        calls = []

        def get_suppressed(vocab, count):
            calls.append(vocab)
            ctypes.cast(count, ctypes.POINTER(ctypes.c_int32))[0] = len(tokens)
            return storage if tokens else None

        monkeypatch.setattr(internals.llama_cpp, "llama_vocab_get_suppress_tokens", get_suppressed)
        model = SimpleNamespace(vocab=123)
        result = internals.LlamaModel.suppress_tokens(model)
        if tokens:
            storage[0] = 99
        assert result == tokens
        model.vocab = None
        with pytest.raises(RuntimeError, match="vocab is None"):
            internals.LlamaModel.suppress_tokens(model)
        assert calls == [123]


@pytest.fixture
def sampling_model(monkeypatch):
    internals.llama_cpp.llama_backend_init()
    monkeypatch.setattr(internals.llama_cpp, "llama_model_get_vocab", lambda _: None)
    return SimpleNamespace(model=None, n_vocab=lambda: 32,
                           suppress_tokens=Mock(return_value=[31]))


@pytest.mark.parametrize("suppressed,temp,probability_filters", [
    ([], 0.0, False), ([], 1.0, True),
    ([31], 0.0, True), ([31], 1.0, False),
    ([31, 30], 0.0, False), ([31, 30], 1.0, True),
])
def test_sampling_suppression_and_bias_match_native_chain(sampling_model, suppressed, temp, probability_filters):
    lib = internals.llama_cpp
    sampling_model.suppress_tokens.return_value = suppressed
    logits = np.arange(32, dtype=np.float32) * 0.25
    saved = logits.copy()
    # Without suppression, doubling this bias incorrectly moves token 29 to first.
    biases = [lib.llama_logit_bias(29, 0.3)]
    if suppressed:
        biases.append(lib.llama_logit_bias(31, 100.0))
    original_biases = [(item.token, item.bias) for item in biases]
    samplers = [internals.CommonSamplerType.TOP_K]
    if probability_filters:
        samplers.extend([internals.CommonSamplerType.TOP_P, internals.CommonSamplerType.MIN_P,
                         internals.CommonSamplerType.TEMPERATURE])
    params = internals.LlamaSamplingParams(
        temp=temp, top_k=10, top_p=0.8, min_p=0.12, min_keep=1, seed=42,
        logit_bias=biases, samplers=samplers,
    )
    native = internals.LlamaTokenDataArray(n_vocab=32)
    native.copy_logits(logits)
    with closing(internals.LlamaSampler()) as reference:
        reference.add_logit_bias(32, biases + [lib.llama_logit_bias(token, float("-inf")) for token in suppressed])
        reference.add_top_k(10)
        if probability_filters:
            reference.add_top_p(0.8, 1)
            reference.add_min_p(0.12, 1)
            reference.add_temp(temp)
        if temp == 0:
            reference.add_greedy()
        else:
            reference.add_dist(42)
        lib.llama_sampler_apply(reference.sampler, ctypes.byref(native.candidates))
    expected = native.candidates_data[:native.candidates.size]
    token = native.candidates.data[native.candidates.selected].id
    assert token not in suppressed
    context = SimpleNamespace(
        get_sampled_token_ith=lambda _: lib.LLAMA_TOKEN_NULL,
        get_logits_ith=lambda _: logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    with closing(internals.LlamaSamplingContext(params, sampling_model)) as sampler:
        for source in (None, logits):  # Context outputs and restored snapshots.
            sampler.reset()
            with closing(sampler.cp()) as clone:
                for current in (sampler, clone):
                    assert current.sample(context, logits=source) == token
                    actual = current._cur_p.candidates_data[:current._cur_p.candidates.size]
                    np.testing.assert_array_equal(actual["id"], expected["id"])
                    # Greedy selection does not populate probabilities.
                    for field in (("logit", "p") if temp else ("logit",)):
                        np.testing.assert_allclose(actual[field], expected[field], rtol=2e-6, atol=1e-8)
    sampling_model.suppress_tokens.assert_called_once_with()
    assert [(item.token, item.bias) for item in params.logit_bias] == original_biases
    np.testing.assert_array_equal(logits, saved)


def test_sampling_modes_match_native_selection(sampling_model):
    """Configured modes must change probabilities, including across accepts."""
    sampling_model.suppress_tokens.return_value = []
    logits = np.linspace(-1, 1, 32, dtype=np.float32)
    lib = internals.llama_cpp
    for mode in ("dynamic", "adaptive", "mirostat-1", "mirostat-2"):
        params = internals.LlamaSamplingParams(
            seed=42, temp=0.0 if mode == "dynamic" else 0.8,
            top_k=0, top_p=1.0, min_p=0.0,
            samplers=[internals.CommonSamplerType.PENALTIES,
                      internals.CommonSamplerType.TOP_K,
                      internals.CommonSamplerType.TEMPERATURE],
        )
        with closing(internals.LlamaSampler()) as reference:
            if mode == "dynamic":
                params.dynatemp_range = 0.6
                params.dynatemp_exponent = 1.5
                reference.add_temp_ext(0.0, 0.6, 1.5)
                reference.add_dist(42)
            elif mode == "adaptive":
                params.adaptive_target = 0.1
                reference.add_temp(0.8)
                reference.add_adaptive_p(0.1, 0.9, 42)
            else:
                params.mirostat = int(mode[-1])
                # These would collapse/reweight the distribution if not bypassed.
                params.top_k = 1
                params.penalty_repeat = 2.0
                params.dynatemp_range = 0.6
                params.adaptive_target = 0.1
                reference.add_temp(0.8)
                if params.mirostat == 1:
                    reference.add_mirostat(32, 42, 5.0, 0.1, 100)
                else:
                    reference.add_mirostat_v2(42, 5.0, 0.1)
            with closing(internals.LlamaSamplingContext(params, sampling_model)) as sampler:
                sampler.accept(31, False)
                reference.accept(31)
                for _ in range(3):
                    expected = internals.LlamaTokenDataArray(n_vocab=32)
                    expected.copy_logits(logits)
                    lib.llama_sampler_apply(reference.sampler, ctypes.byref(expected.candidates))
                    token = expected.candidates.data[expected.candidates.selected].id
                    assert sampler.sample(SimpleNamespace(), logits=logits) == token, mode
                    actual = sampler._cur_p
                    assert actual.candidates.size == expected.candidates.size, mode
                    n = expected.candidates.size
                    np.testing.assert_allclose(actual.candidates_data["p"][:n],
                                               expected.candidates_data["p"][:n], rtol=2e-6,
                                               err_msg=mode)
                    sampler.accept(token, False)
                    reference.accept(token)


@pytest.mark.parametrize("grammar_first", [False, True])
def test_sampling_suppression_survives_grammar_resampling(sampling_model, grammar_first):
    lib = internals.llama_cpp
    logits = np.arange(32, dtype=np.float32)
    params = internals.LlamaSamplingParams(temp=0.0, top_k=1,
                                          samplers=[internals.CommonSamplerType.TOP_K])
    with closing(internals.LlamaSampler()) as grammar, closing(internals.LlamaSamplingContext(params, sampling_model)) as sampler:
        # A native mask stands in for a grammar that rejects the first allowed token.
        grammar.add_logit_bias(32, [lib.llama_logit_bias(30, float("-inf"))])
        sampler.grammar_sampler = SimpleNamespace(grammar=grammar.sampler, close=lambda: None)
        assert sampler.sample(SimpleNamespace(), logits=logits, grammar_first=grammar_first) == 29
    np.testing.assert_array_equal(logits, np.arange(32, dtype=np.float32))


def test_sampling_xtc_reuses_full_vocabulary(sampling_model):
    params = internals.LlamaSamplingParams(
        temp=0.0, xtc_probability=1.0, xtc_threshold=0.15, min_keep=1,
        samplers=[internals.CommonSamplerType.XTC],
    )
    logits = np.full(32, -np.inf, dtype=np.float32)
    logits[:3] = [2.0, 1.9, 1.8]  # XTC skips the first two candidates.
    with closing(internals.LlamaSamplingContext(params, sampling_model)) as sampler:
        for offset in (0, 1):
            token = sampler.sample_and_accept(SimpleNamespace(), logits=np.roll(logits, offset))
            assert token == offset + 2
            assert sampler._cur_p.candidates.size == 30
        assert list(sampler.prev) == [2, 3]


def test_sampling_backend_selected_token_skips_cpu_suppression(sampling_model):
    context = SimpleNamespace(_sampler_refs={0: object()}, get_sampled_token_ith=lambda _: 31,
                              get_logits_ith=Mock(side_effect=AssertionError("CPU fallback is not allowed")))
    params = internals.LlamaSamplingParams(samplers=[internals.CommonSamplerType.TOP_K])
    with closing(internals.LlamaSamplingContext(params, sampling_model)) as sampler:
        assert sampler.sample_and_accept(context) == 31
        assert list(sampler.prev) == [31]
        assert llama_cpp.llama_perf_sampler(sampler.sampler_chain.sampler).n_sample == 1
        assert sampler._cur_p is None
    context.get_logits_ith.assert_not_called()


@pytest.mark.parametrize("suppressed", [[31], [30], [30, 31]])
def test_sampling_reasoning_budget_preserves_native_logits_and_suppression(sampling_model, suppressed):
    lib = internals.llama_cpp
    sampling_model.suppress_tokens.return_value = suppressed
    sampling_model.tokenize = lambda *args, **kwargs: [30]
    params = internals.LlamaSamplingParams(
        temp=1.0, top_k=32, seed=42, reasoning_budget=0,
        reasoning_start_in_prompt=True, logit_bias=[lib.llama_logit_bias(30, 0.5)],
        samplers=[internals.CommonSamplerType.TOP_K],
    )
    logits = np.arange(32, dtype=np.float32) * 0.25
    # common_reasoning_budget_apply masks other tokens and preserves the forced
    # token's original score; common_sampler_sample then applies the bias chain.
    expected = np.full(32, -np.inf, dtype=np.float32)
    expected[30] = logits[30] + 0.5
    expected[suppressed] = -np.inf
    candidates = internals.LlamaTokenDataArray(n_vocab=32)
    candidates.copy_logits(logits)
    with closing(internals.LlamaSamplingContext(params, sampling_model)) as sampler:
        chain = sampler.sampler_chain.sampler
        # Inspect preprocessing before top-k/dist, including the all-masked
        # conflict case for which no valid sampling distribution exists.
        for index in range(lib.llama_sampler_chain_n(chain) - 2):
            lib.llama_sampler_apply(lib.llama_sampler_chain_get(chain, index), ctypes.byref(candidates.candidates))
        np.testing.assert_array_equal(candidates._logit_view, expected)
        assert not np.isnan(candidates._logit_view).any()
        if 30 not in suppressed:
            assert sampler.sample(SimpleNamespace(), logits=logits) == 30
            probabilities = [sampler._cur_p.candidates.data[i].p for i in range(32)]
            assert np.isfinite(probabilities).all() and sum(probabilities) == pytest.approx(1.0)
    np.testing.assert_array_equal(logits, np.arange(32, dtype=np.float32) * 0.25)


def test_multimodal_embedding_requires_initialization():
    model = LlamaEmbedding.__new__(LlamaEmbedding)
    with pytest.raises(RuntimeError, match="not initialized"):
        model.embed_multimodal("hello")
    model._ctx = SimpleNamespace(ctx=123)
    try:
        with pytest.raises(ValueError, match="mmproj_path"):
            model.embed_multimodal("hello")
    finally:
        model._ctx = None


@pytest.mark.parametrize("profile,width,pooling,causal", [
    ("MULTIMODAL", 768, llama_cpp.LLAMA_POOLING_TYPE_MEAN, False),
    ("QWEN3VL", 4096, llama_cpp.LLAMA_POOLING_TYPE_LAST, True),
])
def test_real_multimodal_embedding_entrypoint_readiness(profile, width, pooling, causal):
    import io
    from PIL import Image
    from llama_cpp.llama_multimodal import MTMDEmbeddingHandler

    model_path = os.environ.get(f"LLAMA_TEST_{profile}_EMBEDDING_MODEL")
    mmproj_path = os.environ.get(f"LLAMA_TEST_{profile}_EMBEDDING_MMPROJ")
    if not model_path or not mmproj_path:
        pytest.skip(f"Set LLAMA_TEST_{profile}_EMBEDDING_MODEL/MMPROJ paths")
    image = io.BytesIO()
    Image.new("RGB", (224, 224), "red").save(image, format="PNG")
    handler = MTMDEmbeddingHandler(mmproj_path, use_gpu=False,
                                   image_max_tokens=64 if causal else 70, verbose=False)
    try:
        with closing(LlamaEmbedding(model_path, embedding_handler=handler, n_ctx=256,
                            n_batch=256, n_ubatch=256, n_threads=4, verbose=False,
                            n_gpu_layers=int(os.environ.get("LLAMA_TEST_N_GPU_LAYERS", "0")),
                            pooling_type=pooling)) as model:
            assert handler.mtmd_ctx is None
            prefix = ("<|im_start|>system\nRepresent the user's input.<|im_end|>\n"
                      "<|im_start|>user\n") if causal else "title: none | text: "
            suffix = "<|im_end|>\n<|im_start|>assistant\n" if causal else ""
            parts = [prefix, image.getvalue(), suffix]
            # Call directly after construction; no manual projector initialization.
            vector = model.embed_multimodal(parts=parts)
            assert len(vector) == width and np.isfinite(vector).all()
            assert model._ctx.get_causal_attn() is causal
            np.testing.assert_allclose(model.embed_multimodal(parts=parts), vector, atol=1e-5)
            if causal:
                # Match a direct native submission using the same decode shape.
                model.reset()
                with handler.tokenize_parts(model, parts) as request:
                    encoded = request.encode()
                    for chunk in encoded:
                        if chunk.tokens:
                            assert all(isinstance(pos, int) for pos in chunk.positions)
                        else:
                            assert all(len(pos) == 4 for pos in chunk.positions)
                    with _native_batch(model._ctx.ctx) as native:
                        for chunk in encoded:
                            rows = chunk.tokens if chunk.tokens else chunk.embeddings
                            for row, pos in zip(rows, chunk.positions):
                                if chunk.tokens:
                                    idx = llama_cpp.llama_batch_ext_add_token(native, 0, row)
                                    coords = (llama_cpp.llama_pos * 1)(pos)
                                else:
                                    embd = llama_cpp.llama_embd(row.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, len(row))
                                    idx = llama_cpp.llama_batch_ext_add_embd(native, 0, embd)
                                    coords = (llama_cpp.llama_pos * 4)(*pos)
                                assert idx >= 0 and llama_cpp.llama_batch_ext_set_pos(native, idx, coords)
                                assert llama_cpp.llama_batch_ext_set_output_logits(native, idx, True)
                        assert llama_cpp.llama_process(model._ctx.ctx, llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_DECODE, native) == 0
                        raw = np.ctypeslib.as_array(model._ctx.get_embeddings_seq(0), shape=(width,)).copy()
                        assert np.dot(vector, raw / np.linalg.norm(raw)) > 0.99999
                model.reset()
            handler.is_support_vision = False
            with pytest.raises(ValueError, match="does not support image"):
                model.embed_multimodal(parts=["title: none | text: ", image.getvalue()])
            handler.is_support_vision = True
            model._ctx.set_embeddings(False)
            vector = model.embed_multimodal(prefix + "hello" + suffix)
            assert len(vector) == width and np.linalg.norm(vector) == pytest.approx(1, abs=1e-6)
            assert model._ctx.get_causal_attn() is causal
        assert handler.mtmd_ctx is None
        with pytest.raises(RuntimeError, match="closed"):
            model.embed_multimodal("hello")
    finally:
        handler.close()


@pytest.fixture
def runtime_context(monkeypatch):
    ctx = internals.LlamaContext.__new__(internals.LlamaContext)
    ctx.__dict__.update(
        ctx=123, params=object(), verbose=False,
        _loras_applied=False, _cvec_applied=False, _lora_refs=(),
        model=SimpleNamespace(n_vocab=lambda: 100,
                              rope_type=lambda: llama_cpp.llama_rope_type.LLAMA_ROPE_TYPE_MROPE),
    )
    monkeypatch.setattr(internals.llama_cpp, "llama_free", Mock())
    monkeypatch.setattr(internals.llama_cpp, "llama_n_batch", lambda _: 3)
    monkeypatch.setattr(internals.llama_cpp, "llama_n_ubatch", lambda _: 3)
    monkeypatch.setattr(internals.llama_cpp, "llama_n_spans_max", lambda _: 3)
    monkeypatch.setattr(internals.llama_cpp, "llama_get_causal_attn", lambda _: True)
    monkeypatch.setattr(internals.llama_cpp, "llama_get_memory", lambda _: None)
    monkeypatch.setattr(internals.llama_cpp, "llama_n_seq_max", lambda _: 2)
    try:
        yield ctx
    finally:
        ctx.ctx = None
        ctx._batch_ext_refs = []
        ctx._checkpoint_caches = []


def test_nextn_device_row_bounds_and_width(runtime_context, monkeypatch):
    ctx = runtime_context
    ctx.model.n_embd_out, ctx.model.n_embd_nextn = lambda: 2, lambda: 8
    read, write = Mock(return_value=True), Mock(return_value=True)
    monkeypatch.setattr(internals.llama_cpp, "llama_get_embeddings_nextn_rows", read)
    monkeypatch.setattr(internals.llama_cpp, "llama_set_embeddings_nextn_rows", write)

    # The last two rows are reserved for the two sequences' pending states.
    rows = ctx.get_embeddings_nextn_rows(ctx.n_batch(), 2)
    assert rows.shape == (2, 8) and rows.dtype == np.float32
    ctx.set_embeddings_nextn_rows(ctx.n_batch(), rows)
    with pytest.raises(ValueError, match="n_embd_nextn"):
        ctx.set_embeddings_nextn_rows(0, rows[:, :2])
    with pytest.raises(ValueError):
        ctx.get_embeddings_nextn_rows(0, 1 << 64)
    with pytest.raises(ValueError):
        ctx.set_embeddings_nextn_rows(ctx.n_batch() + 1, rows)
    assert read.call_count == write.call_count == 1


@pytest.fixture
def batch_runtime(runtime_context, monkeypatch):
    lib = internals.llama_cpp
    rows, calls, freed = [], [], []
    state = SimpleNamespace(fail=False, status=0)
    context = runtime_context
    monkeypatch.setattr(lib, "llama_batch_ext_init", lambda _: 456)
    monkeypatch.setattr(lib, "llama_batch_ext_free", lambda p: freed.append(p))
    monkeypatch.setattr(lib, "llama_batch_ext_clear", lambda _: rows.clear())

    def add(_, sid, token):
        rows.append(dict(token=token, seq_ids=[sid]))
        return len(rows) - 1

    def payload(_, idx, embd, field):
        if state.fail == field:
            return False
        rows[idx][field] = np.ctypeslib.as_array(embd.data, shape=(embd.n_rows * embd.n_embd,)).copy()
        return True

    def add_embd(p, sid, embd):
        idx = add(p, sid, None)
        return idx if payload(p, idx, embd, "embedding") else -2

    def add_embd_row(p, sid, row):
        idx = add(p, sid, None)
        rows[idx]["embd_row"] = row
        return -2 if state.fail == "embd_row" else idx

    def sequence(_, idx, sid):
        rows[idx]["seq_ids"].append(sid)
        return True

    def position(_, idx, pos):
        n = 1 if rows[idx]["token"] is not None else 4
        rows[idx]["position"] = tuple(pos[i] for i in range(n))
        return True

    def output(_, idx, flag):
        rows[idx]["output"] = flag
        return True

    def process(ctx, kind, native):
        calls.append((ctx, kind, native))
        return state.status

    monkeypatch.setattr(lib, "llama_batch_ext_add_token", add)
    monkeypatch.setattr(lib, "llama_batch_ext_add_embd", add_embd)
    monkeypatch.setattr(lib, "llama_batch_ext_add_embd_row", add_embd_row)
    monkeypatch.setattr(lib, "llama_batch_ext_set_embd_token", lambda *args: payload(*args, "embedding"))
    monkeypatch.setattr(lib, "llama_batch_ext_set_embd_state", lambda *args: payload(*args, "state"))
    monkeypatch.setattr(lib, "llama_batch_ext_set_embd_state_row",
                        lambda _, idx, row: rows[idx].update(state_row=row) is None and state.fail != "state row")
    monkeypatch.setattr(lib, "llama_batch_ext_add_seq", sequence)
    monkeypatch.setattr(lib, "llama_batch_ext_set_pos", position)
    monkeypatch.setattr(lib, "llama_batch_ext_set_output_logits", output)
    monkeypatch.setattr(lib, "llama_process", process)
    try:
        with internals.LlamaBatchExt(context=context) as batch:
            yield SimpleNamespace(context=context, batch=batch, rows=rows, calls=calls, freed=freed, state=state)
    finally:
        context.ctx = None


@pytest.mark.parametrize("kind", ["tokens", "embeddings", "paired", "device"])
def test_device_state_rows_validate_ranges_and_native_failures(batch_runtime, kind):
    r, positions = batch_runtime, [(i, i, i, 0) for i in range(4)]
    state_rows = [9, 0, 1, 2]
    if kind == "tokens":
        r.batch.add_tokens([1, 2, 3, 4], positions=range(4), state_rows=state_rows)
    elif kind == "embeddings":
        r.batch.add_embeddings(np.ones((4, 2)), positions=positions, state_rows=state_rows)
    elif kind == "paired":
        for i, row in enumerate(state_rows):
            r.batch.add_token_embedding(i + 1, [1, 2], i, state_row=row)
    else:
        for i, row in enumerate(state_rows):
            r.batch.add_embd_row(7 + i, positions[i], state_row=row)
    assert r.context.decode(r.batch, start=1, count=3) == 0
    assert [row["state_row"] for row in r.rows] == [0, 1, 2]
    if kind == "device":
        assert [row["embd_row"] for row in r.rows] == [8, 9, 10]
    assert r.batch.submitted_indices == (1, 2, 3)
    r.state.fail = "state row"
    with pytest.raises(RuntimeError, match="state row at logical entry 1"):
        r.batch.render(start=1, count=1)
    assert not r.rows


def test_invalid_device_state_rows_leave_batch_intact(batch_runtime):
    r = batch_runtime
    r.batch.add_token(1, 0, state_row=0)
    r.batch.add_token(2, 1)
    with pytest.raises(ValueError, match="Device state rows"):
        r.batch.render()
    for value in (-1, 2**31, True, 0.5):
        with pytest.raises(ValueError, match="state_row"):
            r.batch.add_token(3, 2, state_row=value)
    with pytest.raises(ValueError, match="host state"):
        r.batch.add_token(3, 2, state=[1, 2], state_row=1)
    with pytest.raises(ValueError, match="state_row"):
        r.batch.add_embd_row(7, (1, 2, 3, 0), state=[1, 2], state_row=0)
    for rows in ([], [None]):
        with pytest.raises(ValueError, match="one row index"):
            r.batch.add_tokens([3], positions=[2], state_rows=rows)
    assert len(r.batch) == 2


def test_embedding_normalization_modes_preserve_nonzero_vectors():
    from llama_cpp._utils import normalize_embedding

    for mode in (-1, False, True, 0, 1, 2, 6):
        for values in ([0.0, 0.0], [3.0, -4.0], [1e7, -2e7]):
            case = f"mode={mode!r}, values={values}"
            with np.errstate(over="raise", invalid="raise"):
                result = np.asarray(normalize_embedding(values, mode), dtype=np.float64)
            assert np.isfinite(result).all(), case
            if mode is False or mode == -1 or not any(values):
                np.testing.assert_array_equal(result, values, err_msg=case)
            elif mode == 0:
                assert np.max(np.abs(result)) == pytest.approx(32760, rel=1e-6), case
            else:
                assert np.linalg.norm(result, ord=2 if mode is True else mode) == pytest.approx(1, rel=1e-6), case
            if any(values):
                assert result[0] / result[1] == pytest.approx(values[0] / values[1]), case


@pytest.mark.parametrize("causal,media_non_causal", [(True, False), (True, True), (False, True), (False, False)])
def test_multimodal_pooling_attention_and_failure_contract(batch_runtime, tmp_path, monkeypatch, causal, media_non_causal):
    from llama_cpp.llama_multimodal import MTMDEncodedChunk, MTMDEmbeddingHandler

    r = batch_runtime
    raw = np.array([3, 4], dtype=np.float32)
    monkeypatch.setattr(r.context, "get_causal_attn", lambda: causal)
    monkeypatch.setattr(r.context, "set_causal_attn", Mock())
    monkeypatch.setattr(r.context, "pooling_type", lambda: llama_cpp.LLAMA_POOLING_TYPE_LAST)
    monkeypatch.setattr(r.context, "n_ubatch", lambda: 3)
    monkeypatch.setattr(r.context, "set_embeddings", Mock())
    monkeypatch.setattr(r.context, "get_embeddings_seq", lambda seq: raw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    model = SimpleNamespace(_ctx=r.context, context_params=SimpleNamespace(embeddings=True),
                            n_ctx=lambda: 6, n_ctx_seq=lambda: 3, n_embd_out=lambda: 2, reset=Mock())
    chunks = (
        MTMDEncodedChunk(0, (1,), None, (0,), 1, False),
        MTMDEncodedChunk(1, (), np.ones((1, 2), dtype=np.float32), ((1, 2, 3, 0),), 1, media_non_causal),
    )
    request = SimpleNamespace(n_tokens=2, n_pos=2, encode=lambda: chunks)
    released = []

    @contextmanager
    def tokenize(*args, **kwargs):
        try:
            yield request
        finally:
            released.append(True)

    with MTMDEmbeddingHandler(str(tmp_path), verbose=False) as handler:
        monkeypatch.setattr(handler, "_init_mtmd_context", Mock())
        monkeypatch.setattr(handler, "tokenize", tokenize)
        handler.is_support_vision = True
        if causal and media_non_causal:
            with pytest.raises(NotImplementedError, match="chunk-local"):
                handler.embed(model, "prompt")
            assert not r.calls
        else:
            r.state.status = 1
            with pytest.raises(RuntimeError, match="decode failed"):
                handler.embed(model, "prompt")
            r.state.status = 0
            np.testing.assert_allclose(handler.embed(model, "prompt"), [0.6, 0.8])
        assert model.reset.call_count == len(released) * 2
        r.context.set_causal_attn.assert_not_called()
        assert r.context.get_causal_attn() is causal
        # Fits total capacity (6), but exceeds this sequence's positional budget (3).
        resets = model.reset.call_count
        request.n_pos = 4
        with pytest.raises(ValueError, match="must fit one microbatch"):
            handler.embed(model, "prompt")
        assert model.reset.call_count == resets


class MockLoraAdapter:
    def __init__(self, address):
        self.adapter = ctypes.cast(ctypes.c_void_p(address), internals.llama_cpp.llama_adapter_lora_p_ctypes)


def test_llama_context_wraps_backend_sampling_and_perf(runtime_context, monkeypatch):
    context = runtime_context
    context._sampler_refs = {}
    sampler = SimpleNamespace(sampler="native-sampler")
    calls = []
    monkeypatch.setattr(internals.llama_cpp, "llama_synchronize", lambda ctx: calls.append(("sync", ctx)))

    monkeypatch.setattr(
        internals.llama_cpp,
        "llama_set_sampler",
        lambda ctx, seq_id, ptr: calls.append(("set", ctx, seq_id, ptr)) or True,
    )
    assert context.set_sampler(2, sampler)
    assert context._sampler_refs[2] is sampler
    assert context.set_sampler(2, None)
    assert 2 not in context._sampler_refs
    assert calls == [("sync", 123), ("set", 123, 2, "native-sampler"),
                     ("sync", 123), ("set", 123, 2, None)]

    for field, result in (("probs", object()), ("logits", object()), ("candidates", object()),
                          ("token", 17), ("probs_count", 3), ("logits_count", 4), ("candidates_count", 5)):
        method = f"get_sampled_{field}_ith"
        native = Mock(return_value=result)
        monkeypatch.setattr(internals.llama_cpp, f"llama_{method}", native)
        assert getattr(context, method)(-1) == result
        native.assert_called_once_with(123, -1)

    perf = llama_cpp.llama_perf_context_data()
    perf.n_eval = 9
    monkeypatch.setattr(internals.llama_cpp, "llama_perf_context", lambda ctx: perf)
    assert context.perf_context().n_eval == 9
    for action, method in (("print", "print_timings"), ("reset", "reset_timings")):
        monkeypatch.setattr(internals.llama_cpp, f"llama_perf_context_{action}",
                            lambda ctx, action=action: calls.append((f"perf-{action}", ctx)))
        getattr(context, method)()
        assert calls[-1] == (f"perf-{action}", 123)


@pytest.mark.parametrize("failure", ["sync", "native", "rejected"])
def test_sampler_change_failure_tracks_native_ownership(runtime_context, monkeypatch, failure):
    context = runtime_context
    owner = SimpleNamespace(sampler=456)
    context._sampler_refs = {0: owner}
    sync = Mock(side_effect=RuntimeError("sync") if failure == "sync" else None)
    change = Mock(side_effect=RuntimeError("native") if failure == "native" else None, return_value=False)
    monkeypatch.setattr(internals.llama_cpp, "llama_synchronize", sync)
    monkeypatch.setattr(internals.llama_cpp, "llama_set_sampler", change)
    if failure == "rejected":
        assert context.set_sampler(0, SimpleNamespace(sampler=789)) is False
        assert not context._sampler_refs
    else:
        with pytest.raises(RuntimeError, match=failure):
            context.set_sampler(0, None)
        assert context._sampler_refs[0] is owner
    if failure == "sync":
        change.assert_not_called()


def test_closed_context_rejected_before_native_call(runtime_context, monkeypatch):
    runtime_context.close()
    getters = ("n_ctx", "n_ctx_seq", "n_batch", "n_ubatch", "n_spans_max", "n_seq_max", "n_rs_seq",
               "pooling_type", "n_threads", "n_threads_batch", "get_causal_attn")
    for method, args, native in (
        *((name, (), f"llama_{name}") for name in getters),
        ("set_n_threads", (1, 1), "llama_set_n_threads"),
        ("set_causal_attn", (True,), "llama_set_causal_attn"),
        ("clear_loras", (), "llama_set_adapters_lora"),
        ("apply_loras", ([],), "llama_set_adapters_lora"),
        ("clear_cvec", (), "llama_set_adapter_cvec"),
        ("apply_cvec", ([], 1, 1, 1), "llama_set_adapter_cvec"),
        ("graph_reserve", (1, 1, 1), "llama_graph_reserve"),
    ):
        with monkeypatch.context() as patch:
            call = Mock(name=native)
            patch.setattr(internals.llama_cpp, native, call)
            with pytest.raises(RuntimeError, match="closed"):
                getattr(runtime_context, method)(*args)
            assert call.call_count == 0, method


def test_graph_reserve_validation_failure_and_recovery(runtime_context, monkeypatch):
    context = runtime_context
    events, graph = [], object()
    reserve = Mock(side_effect=lambda *args: events.append(args) or graph)
    sync = Mock(side_effect=lambda _: events.append('sync'))
    monkeypatch.setattr(internals.llama_cpp, 'llama_synchronize', sync)
    monkeypatch.setattr(internals.llama_cpp, 'llama_graph_reserve', reserve)
    for dimensions, error in (
        ((0, 1, 1), ValueError), ((1, 0, 1), ValueError),
        ((1, 1, 0), ValueError), ((-1, 1, 1), ValueError),
        ((2**32, 1, 1), ValueError), ((1, 3, 1), ValueError),
        ((1, 1, 2), ValueError), ((2**31 - 1, 2, 1), ValueError),
        ((True, 1, 1), TypeError), ((1.5, 1, 1), TypeError),
    ):
        with pytest.raises(error):
            context.graph_reserve(*dimensions)
    reserve.assert_not_called()
    sync.assert_not_called()
    for failure, message in ((None, 'failed to reserve'),
                              (RuntimeError('missing symbol'), 'missing symbol')):
        reserve.side_effect = failure
        reserve.return_value = None
        with pytest.raises(RuntimeError, match=message):
            context.graph_reserve(1, 1, 1)
        assert context.ctx == 123
    events.clear()
    reserve.side_effect = lambda *args: events.append(args) or graph
    # Reservation synchronizes first and permits native sequence rounding.
    assert context.graph_reserve(3, 2, 4) is graph
    assert events == ['sync', (123, 3, 2, 4)]


def test_attached_lora_survives_gc_and_failed_replacement(runtime_context, monkeypatch):
    context = runtime_context
    native = Mock(return_value=0)
    monkeypatch.setattr(internals.llama_cpp, "llama_set_adapters_lora", native)
    with pytest.raises(RuntimeError, match="closed or invalid"):
        context.apply_loras([(SimpleNamespace(adapter=None), 1.0)])
    native.assert_not_called()
    original = MockLoraAdapter(1)
    reference = weakref.ref(original)
    context.apply_loras([(original, 1.0)])
    del original
    gc.collect()
    assert reference() is not None
    native.return_value = -1
    with pytest.raises(RuntimeError, match="Failed to set LoRA"):
        context.apply_loras([(MockLoraAdapter(2), 1.0)])
    with pytest.raises(RuntimeError, match="detach failed"):
        context.clear_loras()
    gc.collect()
    assert reference() is not None
    native.return_value = 0
    context.clear_loras()
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("failure", ["batch", "native"])
def test_context_close_attempts_all_resources_and_frees_once(runtime_context, monkeypatch, failure):
    context = runtime_context
    events = []

    def fail():
        events.append("batch")
        if failure == "batch":
            raise RuntimeError("batch cleanup failed")

    context._batch_ext_refs = [SimpleNamespace(close=fail)]
    context._checkpoint_caches = [SimpleNamespace(close=lambda: events.append("checkpoint"))]
    context._exit_stack = SimpleNamespace(close=lambda: events.append("exit"))
    adapter = MockLoraAdapter(1)
    reference = weakref.ref(adapter)
    context._lora_refs = (adapter,)
    del adapter

    def free(pointer):
        assert pointer == 123 and reference() is not None
        events.append("native")
        if failure == "native":
            raise RuntimeError("native cleanup failed")

    monkeypatch.setattr(internals.llama_cpp, "llama_free", free)
    with pytest.raises(RuntimeError, match=f"{failure} cleanup failed"):
        context.close()
    assert events == ["batch", "checkpoint", "native", "exit"]
    assert context.ctx is None and context.model is None and context.params is None
    gc.collect()
    assert reference() is None
    context._batch_ext_refs = []
    context.close()
    assert events.count("native") == 1


def test_device_row_ranges_reject_mixed_inputs_and_recover_after_native_failure(batch_runtime):
    r = batch_runtime
    r.batch.add_token(1, 0)
    r.batch.add_embd_row(7, (1, 2, 3, 0), seq_ids=(0, 1), output=True)
    r.batch.add_embd_row(9, (4, 5, 6, 0))
    for row in (-1, 2**31, True, 1.5):
        with pytest.raises((ValueError, TypeError), match="embd_row"):
            r.batch.add_embd_row(row, (7, 7, 7, 0))
    assert len(r.batch) == 3
    with pytest.raises(ValueError, match="Device rows cannot mix"):
        r.context.decode(r.batch)
    assert r.calls == r.rows == []
    r.state.fail = "embd_row"
    with pytest.raises(RuntimeError, match="Native batch add failed"):
        r.context.decode(r.batch, start=1, count=2)
    assert r.calls == r.rows == []
    r.state.fail = False
    assert r.context.decode(r.batch, start=1, count=2) == 0
    assert r.rows == [
        dict(token=None, seq_ids=[0, 1], embd_row=7, position=(1, 2, 3, 0), output=True),
        dict(token=None, seq_ids=[0], embd_row=9, position=(4, 5, 6, 0)),
    ]
    assert r.batch.submitted_indices == (1, 2) and r.batch.output_indices == (1,)


@pytest.mark.parametrize("status", [0, 1, -1])
def test_dflash_device_injection_uses_original_rows_across_chunks(batch_runtime, monkeypatch, status):
    from llama_cpp.llama_speculative import LlamaDFlashDecoding

    r = batch_runtime
    monkeypatch.setattr(internals.llama_cpp, "llama_n_ubatch", lambda _: 2)
    snapshots = []

    def process(*args):
        snapshots.append([dict(row) for row in r.rows])
        return status if len(snapshots) == 2 else 0

    monkeypatch.setattr(internals.llama_cpp, "llama_process", process)
    engine = object.__new__(LlamaDFlashDecoding)
    engine._use_dev_features, engine.is_mrope, engine.is_lilicorr = True, True, False
    engine.n_embd_enc = 6
    engine.draft_context, engine.inject_batch = r.context, r.batch
    engine._gather_target_features = Mock(side_effect=AssertionError("Unexpected host copy"))
    batch = SimpleNamespace(n_tokens=5, token=[1] * 5, embd=None, pos=list(range(11, 16)),
                            n_seq_id=[1] * 5, seq_id=[[0]] * 5)
    if status:
        message = "code -1" if status < 0 else "status 1 at feature row offset 2"
        with pytest.raises(RuntimeError, match=message):
            engine.process(batch)
    else:
        engine.process(batch)
        assert engine.verify_positions == batch.pos and engine.verify_features.shape == (0, 6)
    rows = [row for chunk in snapshots for row in chunk]
    count = 4 if status else 5
    assert [row["embd_row"] for row in rows] == list(range(count))
    assert [row["position"] for row in rows] == [(p, p, p, 0) for p in range(11, 11 + count)]
    assert all(row["token"] is None and "embedding" not in row and not row.get("output") for row in rows)


def test_interleaved_decode_range_limits_and_output_mapping(batch_runtime, monkeypatch):
    r = batch_runtime
    monkeypatch.setattr(internals.llama_cpp, "llama_n_ubatch", lambda _: 2)
    r.batch.add_token(1, 0)
    source = np.arange(8, dtype=np.float32).reshape(2, 4)
    r.batch.add_embeddings(source, positions=[(1, 2, 3, 0), (2, 3, 4, 0)], seq_ids=(0, 1))
    source[:] = -1  # logical inputs own the data, even before rendering
    r.batch.add_token(2, 3, output=True)
    assert len(r.batch) == 4 > r.batch.capacity()
    assert r.context.decode(r.batch, start=1, count=3) == 0
    assert [e["token"] for e in r.rows] == [None, None, 2]
    assert r.rows[0]["position"] == (1, 2, 3, 0)
    assert r.rows[0]["seq_ids"] == [0, 1]
    np.testing.assert_array_equal(r.rows[0]["embedding"], np.arange(4))
    assert r.batch.submitted_indices == (1, 2, 3)
    assert r.batch.output_indices == (3,)
    assert r.calls == [(123, internals.llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_DECODE, 456)]
    with pytest.raises(ValueError, match="exceeds"):
        r.context.decode(r.batch)

    monkeypatch.setattr(internals.llama_cpp, "llama_get_causal_attn", lambda _: False)
    with pytest.raises(ValueError, match=r"n_ubatch.*2 < 3"):
        r.context.decode(r.batch, start=1)
    assert len(r.calls) == 1
    assert r.context.decode(r.batch, start=1, count=2) == 0
    assert r.batch.submitted_indices == (1, 2)
    assert r.context.decode(r.batch, start=2) == 0
    assert r.batch.submitted_indices == (2, 3)


def test_packed_attention_scopes_survive_range_render_and_retry(batch_runtime, monkeypatch):
    r = batch_runtime
    r.batch.add_tokens([1, 2], positions=[0, 1], pool_spans=[0, 1])
    r.batch.add_token(3, 2, pool_span=2, attn_scope=1)
    r.batch.add_embeddings(
        [[1, 2]], positions=[(2, 2, 2, 0)], pool_spans=[7], attn_scopes=[2],
    )
    for span, role in ((1, 1), (2, 2), (7, 4)):
        r.batch.set_pool_span_type(span, role)
    for groups in ([1], [1, -1], [1, 2**31], [1, False]):
        with pytest.raises(ValueError, match="attn_scope"):
            r.batch.add_tokens([4, 5], positions=[3, 4], attn_scopes=groups)
    for spans in ([1], [1, -1], [1, 2**31], [1, False]):
        with pytest.raises(ValueError, match="pool_span"):
            r.batch.add_tokens([4, 5], positions=[3, 4], pool_spans=spans)
    assert [entry.attn_scope for entry in r.batch.entries] == [0, 0, 1, 2]

    lib = internals.llama_cpp
    roles, spans = Mock(return_value=True), Mock(return_value=True)
    groups = Mock(side_effect=[True, False])
    monkeypatch.setattr(lib, "llama_batch_ext_set_pool_span_type", roles)
    monkeypatch.setattr(lib, "llama_batch_ext_set_pool_span", spans)
    monkeypatch.setattr(lib, "llama_batch_ext_set_attn_scope", groups)
    with pytest.raises(RuntimeError, match="attention scope at logical entry 3"):
        r.context.encode(r.batch, start=1, count=3)
    assert not r.rows and not r.calls
    groups.reset_mock(side_effect=True)
    groups.return_value = True
    r.context.encode(r.batch, start=1, count=3)
    native = r.calls[0][2]
    assert [call.args for call in groups.call_args_list] == [(native, 1, 1), (native, 2, 2)]
    assert [call.args for call in spans.call_args_list] == [(native, 0, 1), (native, 1, 2), (native, 2, 7)]
    assert [call.args for call in roles.call_args_list] == [(native, 1, 1), (native, 2, 2), (native, 7, 4)]

    monkeypatch.setattr(lib, "llama_get_memory", lambda _: 123)
    groups.reset_mock()
    for submit in (r.context.encode, r.context.decode):
        with pytest.raises(ValueError, match="attn_scope.*without memory"):
            submit(r.batch, start=2, count=1)
    groups.assert_not_called()
    assert len(r.calls) == 1
    assert r.context.decode(r.batch, start=1, count=1) == 0


@pytest.mark.parametrize("failed_setter", ["set_pool_span", "set_pool_span_type"])
def test_pool_span_ids_and_roles_survive_partial_render_and_retry(batch_runtime, monkeypatch, failed_setter):
    r, lib = batch_runtime, internals.llama_cpp
    spans, roles, scopes = (Mock(return_value=True) for _ in range(3))
    for name, setter in (("set_pool_span", spans), ("set_pool_span_type", roles), ("set_attn_scope", scopes)):
        monkeypatch.setattr(lib, "llama_batch_ext_" + name, setter)
    r.batch.add_tokens([1, 2, 3, 4, 5], positions=range(5))
    for i, span in enumerate((13, 7, 7, 41, 0)):
        r.batch.set_pool_span(i, span)
    option = lib.llama_pool_span_type.LLAMA_POOL_SPAN_TYPE_DECISION_OPTION
    for span in (7, 13, 41):
        r.batch.set_pool_span_type(span, option)
    r.batch.set_attn_scope(2, 99)
    with monkeypatch.context() as patch:
        patch.setattr(lib, "llama_batch_ext_" + failed_setter, Mock(side_effect=[True, False]))
        with pytest.raises(RuntimeError, match="pool span"):
            r.context.decode(r.batch, start=1, count=3)
    assert not r.calls and not r.rows and not r.batch.submitted_indices
    for mock in (spans, roles, scopes):
        mock.reset_mock()
    assert r.context.decode(r.batch, start=1, count=3) == 0
    native = r.calls[0][2]
    assert [c.args for c in spans.call_args_list] == [(native, 0, 7), (native, 1, 7), (native, 2, 41)]
    assert [c.args for c in roles.call_args_list] == [(native, 7, option), (native, 41, option)]
    scopes.assert_called_once_with(native, 1, 99)

    r.batch.reset()
    r.batch.add_token(1, 0)
    r.batch.set_pool_span(0, 7)
    roles.reset_mock()
    assert r.context.decode(r.batch) == 0
    roles.assert_not_called()


def test_pool_span_layout_and_microbatch_limits_apply_to_selected_range(batch_runtime, monkeypatch):
    r, lib = batch_runtime, internals.llama_cpp
    monkeypatch.setattr(lib, "llama_batch_ext_set_pool_span", Mock(return_value=True))
    r.batch.add_tokens([1, 2], positions=[0, 1])
    r.batch.add_token(3, 2, seq_ids=(1,))
    for i in (0, 2):
        r.batch.set_pool_span(i, 12)
    with pytest.raises(ValueError, match="contiguous"):
        r.batch.render()
    r.batch.set_pool_span(1, 12)
    with pytest.raises(ValueError, match="sequence IDs"):
        r.batch.render()
    monkeypatch.setattr(lib, "llama_n_spans_max", lambda _: 1)
    r.batch.set_pool_span(2, 99)
    with pytest.raises(ValueError, match="n_spans_max=1"):
        r.context.decode(r.batch)
    assert not r.calls and not r.rows
    assert r.context.decode(r.batch, count=2) == 0
    r.batch.set_pool_span(1, 0)
    monkeypatch.setattr(lib, "llama_n_ubatch", lambda _: 2)
    with pytest.raises(ValueError, match="n_ubatch"):
        r.batch.render()
    assert r.context.decode(r.batch, count=2) == 0
    assert r.context.decode(r.batch, start=2) == 0


def test_batch_render_failure_clears_partial_rows_and_can_retry(batch_runtime, monkeypatch):
    r = batch_runtime
    invalidations = []
    r.context._invalidate_checkpoints = lambda: invalidations.append(True)
    for failure in ("embedding", "position", "state"):
        r.batch.reset()
        r.calls.clear()
        invalidations.clear()
        for i in range(2):
            r.batch.add_embedding([1, 2], (i, i, i, 0), state=[3, 4])
        symbol = "llama_batch_ext_set_embd_state" if failure == "state" else "llama_batch_ext_set_pos"
        with monkeypatch.context() as patch:
            if failure == "embedding":
                patch.setattr(r.state, "fail", "embedding")
            else:
                patch.setattr(internals.llama_cpp, symbol, lambda _, idx, value: idx == 0)
            message = "-2" if failure == "embedding" else f"{'state embedding' if failure == 'state' else failure} at logical entry 1"
            with pytest.raises(RuntimeError, match=message):
                r.context.decode(r.batch)
        assert r.rows == [] and r.calls == [], failure
        assert invalidations == [] and len(r.batch) == 2, failure
        assert r.batch.submitted_indices == r.batch.output_indices == (), failure
        assert r.context.decode(r.batch) == 0, failure


@pytest.mark.parametrize("kind", ["token", "embedding", "paired", "device"])
def test_extended_batch_keeps_input_embedding_and_hidden_state_separate(batch_runtime, kind, monkeypatch):
    r = batch_runtime
    scope = Mock(return_value=True)
    monkeypatch.setattr(internals.llama_cpp, "llama_batch_ext_set_attn_scope", scope)
    hidden = np.arange(6, dtype=np.float32).reshape(2, 3)
    embedding = np.arange(4, dtype=np.float32).reshape(2, 2)
    options = dict(seq_ids=(0, 1), output=True, state=hidden)
    row_position = (2, 3, 4, 0)
    if kind == "token":
        r.batch.add_token(1, 2, **options)
    elif kind == "embedding":
        r.batch.add_embedding(embedding, row_position, **options)
    elif kind == "device":
        r.batch.add_embd_row(7, row_position, **options)
    else:
        r.batch.add_token_embedding(1, embedding, 2, **options)
    r.batch.set_attn_scope(0, 4)
    hidden[:] = -1
    embedding[:] = -1
    assert r.context.decode(r.batch) == 0
    np.testing.assert_array_equal(r.rows[0]["state"], np.arange(6))
    if kind in ("token", "device"):
        assert "embedding" not in r.rows[0]
    else:
        np.testing.assert_array_equal(r.rows[0]["embedding"], np.arange(4))
    if kind == "device":
        assert r.rows[0]["embd_row"] == 7
    assert r.rows[0]["position"] == (row_position if kind in ("embedding", "device") else (2,))
    assert r.rows[0]["seq_ids"] == [0, 1]
    assert r.batch.output_indices == (0,)
    scope.assert_called_once_with(r.calls[0][2], 0, 4)
    if kind == "paired":
        r.batch.add_token(2, 3)
        with pytest.raises(ValueError, match="Paired"):
            r.context.decode(r.batch)
        assert len(r.calls) == 1


def test_lilicorr_draft_submits_separate_states_through_extended_batch(batch_runtime, monkeypatch):
    from llama_cpp.llama_speculative import LlamaDFlashDecoding, SpecConfig, SpeculativeType

    r = batch_runtime
    engine = object.__new__(LlamaDFlashDecoding)
    engine.config = SpecConfig(spec_type=SpeculativeType.DRAFT_DFLASH,
                               draft_model_path="lilicorr.gguf", draft_n_max=1)
    engine.is_lilicorr, engine.is_dflash2, engine.is_dspark = True, False, False
    engine.block_size, engine.draft_limit, engine.draft_min = 3, 1, 0
    engine.lilicorr_top_k, engine.n_embd_dec, engine.mask_token_id = 2, 6, 99
    anchor = np.arange(6, dtype=np.float32)
    engine._context_features = {6: anchor}
    engine.noise_batch, engine.draft_context = r.batch, r.context
    engine.checkpoint, engine.restore = Mock(return_value={"position": 6}), Mock()
    lattice = np.array([[0] * 6, [40, 41, 0, 3, 0, 3],
                        [50, 51, 0, 3, 0, 3]], dtype=np.float32)
    monkeypatch.setattr(internals.llama_cpp, "llama_get_embeddings_nextn",
                        lambda _: lattice.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    assert engine.draft([], n_past=7, id_last=42, n_max=1).tolist() == [41]
    assert [row["token"] for row in r.rows] == [42, 99, 99]
    assert [row["position"] for row in r.rows] == [(7,), (8,), (9,)]
    assert r.calls == [(123, internals.llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_DECODE, 456)]
    anchor.fill(-1)
    for row in r.rows:
        assert "embedding" not in row and not row.get("output", False)
        np.testing.assert_array_equal(row["state"], np.arange(6))
    assert r.batch.output_indices == ()
    engine.restore.assert_called_once_with({"position": 6}, 0)


@pytest.mark.parametrize("kind", ["tokens", "embeddings"])
def test_bulk_payload_validation_ownership_and_reset(batch_runtime, kind):
    r = batch_runtime
    states = np.arange(24, dtype=np.float32).reshape(4, 6)
    payloads = {"state": states}
    if kind == "tokens":
        append = partial(r.batch.add_tokens, [1, 2, 3, 4], positions=range(4))
    else:
        embeddings = states[:, :2].copy()
        payloads["embedding"] = embeddings
        append = partial(r.batch.add_embeddings, embeddings, positions=[(i, i, i, 0) for i in range(4)])
    r.batch.add_token(3, 0)
    for invalid in ([1, 2], [[1, 2]], np.ones((4, 1, 2)), np.empty((4, 0))):
        with pytest.raises(ValueError, match="states"):
            append(states=invalid)
        assert len(r.batch) == 1 and not r.calls
    r.batch.reset()
    append(states=states)
    snapshot = r.batch.entries
    owners = {field: weakref.ref(getattr(snapshot[0], field).base) for field in payloads}
    expected = {field: source[1:3].copy() for field, source in payloads.items()}
    for field, source in payloads.items():
        assert all(getattr(entry, field).base is owners[field]() for entry in snapshot)
        assert all(not getattr(entry, field).flags.writeable for entry in snapshot)
        source[:] = -1
    assert r.context.decode(r.batch, start=1, count=2) == 0
    for field, values in expected.items():
        np.testing.assert_array_equal([row[field] for row in r.rows], values)
    assert r.batch.submitted_indices == (1, 2)
    r.batch.reset()
    assert len(r.batch) == 0 and r.rows == []
    assert r.batch.output_indices == r.batch.submitted_indices == ()
    assert all(owner() is not None for owner in owners.values())
    del snapshot
    gc.collect()
    assert all(owner() is None for owner in owners.values())


@pytest.mark.parametrize("field,invalid,message", [
    ("state", None, "State embeddings"), ("state", [1, 2, 3], "state embeddings"),
    ("embedding", [1, 2, 3], "width"),
])
def test_payloads_are_validated_per_submitted_range(batch_runtime, field, invalid, message):
    r = batch_runtime
    for i, payload in enumerate(([1, 2], invalid)):
        if field == "state":
            r.batch.add_token(1, i, state=payload)
        else:
            r.batch.add_embedding(payload, (i, i, i, 0))
    with pytest.raises(ValueError, match=message):
        r.context.decode(r.batch)
    assert r.rows == [] and r.calls == []
    assert r.context.decode(r.batch, count=1) == 0


@pytest.mark.parametrize("extended", [False, True], ids=["legacy", "extended"])
def test_context_decode_status_and_checkpoint_invalidation(batch_runtime, monkeypatch, extended):
    r = batch_runtime
    invalidations = []
    r.context._invalidate_checkpoints = lambda: invalidations.append(True)
    lib = internals.llama_cpp
    if extended:
        r.batch.add_token(1, 0, state=[1, 2])
        decode = partial(r.context.process, r.batch, lib.llama_process_type.LLAMA_PROCESS_TYPE_DECODE)
    else:
        native_decode = Mock(side_effect=lambda *_: r.state.status)
        monkeypatch.setattr(lib, "llama_decode", native_decode)
        oversized = SimpleNamespace(batch=SimpleNamespace(n_tokens=r.context.n_batch() + 1))
        with pytest.raises(ValueError, match="n_batch"):
            r.context.decode(oversized)
        decode = partial(r.context.decode, SimpleNamespace(batch=SimpleNamespace(n_tokens=3)))
        monkeypatch.setattr(lib, "llama_n_ubatch", lambda _: 2)
        with monkeypatch.context() as patch:
            patch.setattr(lib, "llama_get_causal_attn", lambda _: False)
            with pytest.raises(ValueError, match=r"n_ubatch.*2 < 3"):
                decode()
        native_decode.assert_not_called()
        assert not invalidations
    for status in (0, 1, 2, -1, -2, 0):
        r.state.status = status
        invalidations.clear()
        if status in (0, 1):
            assert decode() == status
            assert invalidations == [], status
        else:
            error = internals.LlamaDecodeAbort if status == 2 else RuntimeError
            with pytest.raises(error):
                decode()
            assert invalidations == [True], status


def test_encode_context_binding_and_lifecycle(batch_runtime):
    r = batch_runtime
    r.batch.add_token(1, 0)
    kind = internals.llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_ENCODE
    assert r.context.process(r.batch, kind) == 0
    r.state.status = -1
    with pytest.raises(RuntimeError, match="encode returned"):
        r.context.encode(r.batch)
    with pytest.raises(ValueError, match="different context"):
        r.batch.render(object())
    with pytest.raises(ValueError, match="process type"):
        r.context.process(r.batch, 99)
    r.context.ctx = None
    with pytest.raises(RuntimeError, match="closed"):
        r.batch.render()
    r.batch.close()
    r.batch.close()
    assert r.freed == [456]
    with pytest.raises(RuntimeError, match="closed"):
        r.batch.add_token(1, 0)


def test_invalid_entries_leave_batch_intact(batch_runtime):
    r = batch_runtime
    for position in (0, (0, 0, 0), (0, 0, 0, 2**31)):
        with pytest.raises(ValueError, match="position"):
            r.batch.add_embedding([1, 2], position)
    for ids in ((), (-1,), (2,)):
        with pytest.raises(ValueError, match="seq_ids"):
            r.batch.add_token(1, 0, seq_ids=ids)
    with pytest.raises(ValueError, match="vocabulary"):
        r.batch.add_tokens([1, 100], positions=[0, 1])
    assert len(r.batch) == 0 and r.calls == []
    r.batch.add_token(np.int64(3), np.int32(1))
    assert r.context.decode(r.batch) == 0


@pytest.mark.parametrize("cleanup", ["close", "gc_cycle", "close_failure"])
def test_batch_cleanup_releases_payloads_context_and_native_handle(batch_runtime, monkeypatch, cleanup):
    r = batch_runtime
    context = internals.LlamaContext.__new__(internals.LlamaContext)
    context.__dict__.update({k: v for k, v in r.context.__dict__.items() if k != "_batch_ext_refs"})
    context_ref = weakref.ref(context)
    if cleanup == "close_failure":
        def fail(pointer):
            r.freed.append(pointer)
            raise RuntimeError("cleanup failed")
        monkeypatch.setattr(internals.llama_cpp, "llama_batch_ext_free", fail)
    batch = internals.LlamaBatchExt(context=context)
    batch.add_embedding([1, 2], (0, 0, 0, 0), state=[3, 4, 5])
    payload_refs = [weakref.ref(getattr(batch.entries[0], field)) for field in ("embedding", "state")]
    batch_ref = weakref.ref(batch)
    del context
    gc.collect()
    assert context_ref() is not None
    if cleanup == "gc_cycle":
        batch.cycle = batch
    else:
        if cleanup == "close_failure":
            with pytest.raises(RuntimeError, match="cleanup failed"):
                batch.close()
        else:
            batch.close()
        assert len(batch) == 0 and batch._context is None
        batch.close()
    del batch
    gc.collect()
    assert batch_ref() is None and context_ref() is None
    assert all(reference() is None for reference in payload_refs)
    assert r.freed == [456]
    gc.collect()
    assert r.freed == [456]


def test_context_close_releases_batches_before_native_context(batch_runtime, monkeypatch):
    r = batch_runtime
    r.batch.add_embedding([1, 2], (0, 0, 0, 0))
    storage = weakref.ref(r.batch.entries[0].embedding)

    def free_context(_):
        assert r.freed == [456]
        assert storage() is None

    monkeypatch.setattr(internals.llama_cpp, "llama_free", free_context)
    r.context.close()
    assert len(r.batch) == 0
    with pytest.raises(RuntimeError, match="closed"):
        r.batch.render()
    r.batch.close()
    assert r.freed == [456]


@pytest.mark.parametrize('resource', ['context', 'batch', 'batch_finalizer',
                                    'model_vocab', 'legacy_batch', 'sampler'])
def test_runtime_init_failure_releases_only_owned_native_handles(runtime_context, monkeypatch, resource):
    free = Mock()
    owned = None
    if resource == 'context':
        monkeypatch.setattr(internals.llama_cpp, 'llama_init_from_model', lambda *_: None)
        monkeypatch.setattr(internals.llama_cpp, 'llama_free', free)
        create = lambda: internals.LlamaContext(
            model=SimpleNamespace(model=123), params=internals.llama_cpp.llama_context_default_params())
        error, message = RuntimeError, 'Failed to create'
    elif resource in ('batch', 'batch_finalizer'):
        monkeypatch.setattr(internals.llama_cpp, 'llama_batch_ext_init', lambda _: 456 if resource == 'batch_finalizer' else None)
        monkeypatch.setattr(internals.llama_cpp, 'llama_batch_ext_free', free)
        if resource == 'batch_finalizer':
            monkeypatch.setattr(internals.weakref, 'finalize', Mock(side_effect=MemoryError('finalizer allocation failed')))
            owned = 456
        create = lambda: internals.LlamaBatchExt(context=runtime_context)
        error, message = MemoryError, 'finalizer allocation' if resource == 'batch_finalizer' else 'init failed'
    elif resource == 'model_vocab':
        owned = object()
        monkeypatch.setattr(internals.os.path, 'exists', lambda _: True)
        monkeypatch.setattr(internals.llama_cpp, 'llama_model_load_from_file', lambda *_: owned)
        monkeypatch.setattr(internals.llama_cpp, 'llama_model_get_vocab', lambda _: None)
        monkeypatch.setattr(internals.llama_cpp, 'llama_model_free', free)
        create = lambda: internals.LlamaModel(path_model='model.gguf', params=object(), verbose=False)
        error, message = ValueError, 'Failed to get vocab'
    elif resource == 'legacy_batch':
        owned = SimpleNamespace(token=object(), embd=object())
        monkeypatch.setattr(internals.llama_cpp, 'llama_batch_init', lambda *_: owned)
        monkeypatch.setattr(internals.llama_cpp, 'llama_batch_free', free)
        create = lambda: internals.LlamaBatch(n_tokens=1, embd=1, n_seq_max=1, mixed=True, verbose=False)
        error, message = RuntimeError, 'expected batch.token to be NULL'
    else:
        sampler = SimpleNamespace(close=free)
        candidates = Mock()
        monkeypatch.setattr(internals, 'LlamaTokenDataArray', candidates)
        monkeypatch.setattr(internals, 'LlamaSampler', lambda *, no_perf: sampler)
        monkeypatch.setattr(internals.llama_cpp, 'llama_model_get_vocab', lambda _: object())
        monkeypatch.setattr(internals.LlamaSamplingContext, '_build_sampler_chain', Mock(side_effect=RuntimeError('sampler chain build failed')))
        context = internals.LlamaSamplingContext.__new__(internals.LlamaSamplingContext)
        create = lambda: context.__init__(params=internals.LlamaSamplingParams(),
            model=SimpleNamespace(model=object(), verbose=False, n_vocab=lambda: 8))
        error, message = RuntimeError, 'sampler chain build failed'
    with pytest.raises(error, match=message):
        create()
    gc.collect()
    if resource == 'sampler':
        context.close()
        context.close()
        free.assert_called_once_with()
        candidates.assert_not_called()  # Vocabulary storage is lazy.
        assert context.model is context.params is context.vocab is None
    elif owned is not None:
        free.assert_called_once_with(owned)
    else:
        free.assert_not_called()


@pytest.mark.parametrize("entry", ["create_completion", "__call__", "create_chat_completion"])
def test_public_generation_options_reach_execution(entry):
    for present, expected in ((0.0, 1.5), (0.7, 0.7)):
        llm = object.__new__(llama_cpp.Llama)
        calls = []

        def completion(**kwargs):
            calls.append(kwargs)
            yield {"choices": [{"text": "", "finish_reason": "length"}]}

        def chat(**kwargs):
            calls.append(kwargs)
            return {"choices": [{"message": {"content": ""}}]}

        llm._create_completion = completion
        llm.chat_handler, llm._chat_handlers, llm.chat_format = chat, {}, None
        options = dict(present_penalty=present, presence_penalty=1.5)
        if entry == "create_chat_completion":
            llm.create_chat_completion(messages=[{"role": "user", "content": "Hello"}], **options)
        else:
            getattr(llm, entry)([1], ignore_eos=True, **options)
            assert calls[0]["ignore_eos"] is True
        assert calls[0]["present_penalty"] == expected
        assert "presence_penalty" not in calls[0]


@pytest.mark.parametrize(
    ("ignore_eos", "expected_text", "expected_finish_reason"),
    [(False, "", "stop"), (True, "<eog>", "length")],
)
def test_private_completion_respects_ignore_eos_at_eog_boundary(
    monkeypatch, ignore_eos, expected_text, expected_finish_reason
):
    llm = object.__new__(llama_cpp.Llama)
    forwarded = []

    def fake_generate(tokens, **kwargs):
        assert tokens == [1]
        forwarded.append(kwargs["ignore_eos"])
        yield 2

    llm.__dict__.update(
        _model=SimpleNamespace(
            vocab=object(), token_bos=lambda: 1, token_eos=lambda: 2,
            token_sep=lambda: -1, token_fim_pre=lambda: -1,
            token_fim_mid=lambda: -1, token_fim_suf=lambda: -1,
            get_add_sep=lambda: False,
        ),
        _abort_event=threading.Event(), metadata={}, spm_infill=False, verbose=False,
        _n_ctx=8, _logits_all=False, _seed=0, cache=None, model_path="fake.gguf",
        input_ids=np.zeros(8, dtype=np.intc), n_tokens=1, scores=np.zeros((1, 4), dtype=np.float32),
        generate=fake_generate,
    )
    llm.detokenize = (
        lambda tokens, prev_tokens=None, **kwargs: b"".join(
            b"<eog>" if token == 2 else b"x" for token in tokens
        )
    )
    monkeypatch.setattr(
        "llama_cpp.llama.llama_cpp_lib.llama_vocab_is_eog",
        lambda vocab, token: token == 2,
    )

    result = next(llm._create_completion(prompt=[1], max_tokens=1, ignore_eos=ignore_eos))
    assert forwarded == [ignore_eos]
    assert result["choices"][0]["text"] == expected_text
    assert result["choices"][0]["finish_reason"] == expected_finish_reason


def test_context_manages_borrowed_threadpool_and_abort_callback_lifetimes(runtime_context, monkeypatch):
    context, calls = runtime_context, []
    monkeypatch.setattr(internals.llama_cpp, 'llama_synchronize', lambda ctx: calls.append(('sync', ctx)))
    monkeypatch.setattr(internals.llama_cpp, 'llama_attach_threadpool',
                        lambda ctx, pool, batch_pool: calls.append(('attach', ctx, pool, batch_pool)))
    monkeypatch.setattr(internals.llama_cpp, 'llama_detach_threadpool', lambda ctx: calls.append(('detach', ctx)))
    monkeypatch.setattr(internals.llama_cpp, 'llama_set_abort_callback',
                        lambda ctx, callback, data: calls.append((ctx, callback, data)))
    pool, data = ctypes.c_void_p(1), ctypes.c_void_p(42)
    context.attach_threadpool(pool)
    assert context._threadpool_refs == (pool, pool)
    assert calls[-2:] == [('sync', context.ctx), ('attach', context.ctx, pool, None)]
    context.set_abort_callback(lambda user_data: user_data == data.value, data)
    callback = context._abort_callback_ref
    assert callback(data) is True and context._abort_callback_data_ref is data
    assert calls[-1] == (context.ctx, callback, data)
    context.set_abort_callback(None)
    assert context._abort_callback_ref is context._abort_callback_data_ref is None
    assert not calls[-1][1]
    context.detach_threadpool()
    assert context._threadpool_refs is None
    assert calls[-2:] == [('sync', context.ctx), ('detach', context.ctx)]


def test_decode_eval_batch_resets_and_preserves_native_abort(monkeypatch):
    llm = object.__new__(llama_cpp.Llama)
    llm._batch = SimpleNamespace(batch=SimpleNamespace(n_tokens=0))
    llm._ctx = SimpleNamespace(decode=Mock(side_effect=internals.LlamaDecodeAbort("native abort")))
    llm._active_speculative_phase_stats = None
    monkeypatch.setattr(llm, "reset", Mock())

    with pytest.raises(internals.LlamaDecodeAbort, match="native abort"):
        llm._decode_eval_batch([1, 2], 2)

    llm.reset.assert_called_once_with()


def test_high_level_abort_updates_python_and_native_flags():
    llm = object.__new__(llama_cpp.Llama)
    llm.verbose = False
    llm._abort_event = threading.Event()
    llm._native_abort_flag = ctypes.c_bool(False)
    data = ctypes.cast(ctypes.pointer(llm._native_abort_flag), ctypes.c_void_p)

    assert llama_cpp.llama._llama_native_abort_callback(data) is False
    llm.abort()
    assert llm._abort_event.is_set()
    assert llama_cpp.llama._llama_native_abort_callback(data) is True


@pytest.fixture(scope="module")
def vocabulary_model():
    with closing(llama_cpp.Llama(model_path=MODEL, vocab_only=True,
                                 n_gpu_layers=0, verbose=False)) as model:
        yield model


def test_llama_cpp_tokenization(vocabulary_model):
    llama = vocabulary_model
    for text, options, expected, skip in (
        (b"Hello World", {}, [llama.token_bos(), 15043, 2787], 1),
        (b"Hello World", {"add_bos": False}, [15043, 2787], 0),
        (b"Hello World</s>", {}, [1, 15043, 2787, 829, 29879, 29958], None),
        (b"Hello World</s>", {"special": True}, [1, 15043, 2787, llama.token_eos()], None),
        (b"", {"add_bos": True, "special": True}, [llama.token_bos()], 0),
    ):
        tokens = llama.tokenize(text, **options)
        assert tokens == expected, (text, options)
        if skip is not None:
            assert llama.detokenize(tokens)[skip:] == text, (text, options)

    lib, vocab = internals.llama_cpp, llama._model.vocab
    for special in (False, True):
        token = llama.token_eos()
        output = ctypes.create_string_buffer(128)
        count = lib.llama_detokenize(vocab, (lib.llama_token * 1)(token), 1,
                                     output, len(output), False, special)
        assert count >= 0
        assert llama.detokenize([token], special=special) == output[:count]
    for text in ("中文🙂 café".encode("utf-8"), b"a\0b"):
        tokens = llama.tokenize(text, add_bos=False)
        assert llama.detokenize(tokens) == text
        array = (lib.llama_token * len(tokens))(*tokens)
        needed = -lib.llama_detokenize(vocab, array, len(tokens), None, 0, False, False)
        assert needed == len(text)
        output = ctypes.create_string_buffer(b"#" * (needed + 3))
        assert lib.llama_detokenize(vocab, array, len(tokens), output, needed, False, False) == needed
        assert output.raw[:needed] == text and output.raw[needed:] == b"###\0"
    token = llama.tokenize(b"Hello", add_bos=False)[0]
    piece = llama._model.token_to_piece(token)
    assert piece
    output = ctypes.create_string_buffer(b"#" * (len(piece) + 3))
    assert lib.llama_token_to_piece(vocab, token, output, len(piece), 0, False) == len(piece)
    assert output.raw[:len(piece)] == piece and output.raw[len(piece):] == b"###\0"


@pytest.mark.parametrize("logprobs", [None, 2])
def test_streamed_completion_matches_token_prefixes(vocabulary_model, monkeypatch, logprobs):
    """Replay real SentencePiece tokens, including split UTF-8 and stop sequences."""
    llm = vocabulary_model
    prompt = [llm.token_bos()]
    text = "Hello  world!\n中文 日本語 한국어 🙂 END HERE"
    ids = llm.tokenize(text.encode(), add_bos=False)
    if logprobs is not None:
        scores = np.zeros((len(ids), llm.n_vocab()), dtype=np.single)
        scores[np.arange(len(ids)), ids] = np.arange(len(ids)) + 1
        monkeypatch.setattr(llm, "_logits_all", True)
        monkeypatch.setattr(llm, "scores", scores)
        monkeypatch.setattr(llm, "n_tokens", len(ids))
    decode = Mock(wraps=llm._model.detokenize)
    monkeypatch.setattr(llm._model, "detokenize", decode)
    monkeypatch.setattr(llm, "generate", lambda *a, **kw: iter(ids + [llm.token_eos()]))
    for stop in ([], [" END HERE"], ["orld"], [" END HERE!"], ["日本語", "日本"]):
        options = dict(stop=stop, logprobs=logprobs, max_tokens=100)
        full = llm.create_completion(prompt, **options)["choices"][0]
        decode.reset_mock()
        chunks = [r["choices"][0] for r in llm.create_completion(prompt, stream=True, **options)]
        expected = text.split(stop[0])[0] if stop else text
        assert "".join(c["text"] for c in chunks) == full["text"] == expected
        assert [c["finish_reason"] for c in chunks if c["finish_reason"]] == ["stop"]
        if logprobs is None:
            assert decode.call_count == 1
            continue
        for key, values in full["logprobs"].items():
            assert [v for c in chunks[:-1] for v in c["logprobs"][key]] == values
        offset = len(prompt)
        for c in chunks[:-1]:
            info = c["logprobs"]
            assert "".join(info["tokens"]) == c["text"]
            for i, piece in enumerate(info["tokens"]):
                assert info["text_offset"][i] == offset
                assert info["top_logprobs"][i][piece] == info["token_logprobs"][i]
                offset += len(piece)
        if not stop:
            actual = full["logprobs"]["token_logprobs"]
            np.testing.assert_allclose(actual, llm.logits_to_logprobs(scores)[np.arange(len(ids)), ids])


def test_completion_preserves_only_configured_reasoning_controls(monkeypatch):
    """Use two real control tokens as stand-ins for Qwen4's reasoning tags."""
    path = "./vendor/llama.cpp/models/ggml-vocab-phi-3.gguf"
    with closing(llama_cpp.Llama(model_path=path, vocab_only=True, n_gpu_layers=0, verbose=False)) as llm:
        start, end = "<|placeholder1|>", "<|placeholder2|>"
        ids = llm.tokenize(f"{start}Hello<|system|>{end} world".encode(), add_bos=False, special=True)
        monkeypatch.setattr(llm, "generate", lambda *a, **kw: iter(ids + [llm.token_eos()]))
        prompt = [llm.token_bos()]
        expected = f"{start} Hello{end} world"
        assert llm.detokenize(ids) == b" Hello world"
        llm._logits_all, llm.n_tokens = True, len(ids)
        llm.scores = np.zeros((len(ids), llm.n_vocab()), dtype=np.single)
        llm.scores[:, ids[-2]] = 1  # Include the closing tag in top alternatives.
        decode = Mock(wraps=llm._model.detokenize)
        monkeypatch.setattr(llm._model, "detokenize", decode)
        for stop, scores in (
            ([], None), ([end], None), (["absent"], None), ([""], None), ([f"lo{end} wo"], None), ([], 1),
        ):
            opts = dict(reasoning_start=start, reasoning_end=end, stop=stop, logprobs=scores)
            decode.reset_mock()
            full = llm.create_completion(prompt, **opts)["choices"][0]
            if scores is None:
                assert decode.call_count == 1
            decode.reset_mock()
            chunks = [c["choices"][0] for c in llm.create_completion(prompt, stream=True, **opts)]
            text = "".join(c["text"] for c in chunks)
            offset = expected.find(stop[0]) if stop else -1
            assert text == full["text"] == (expected[:offset] if offset >= 0 else expected)
            if scores:
                assert end in full["logprobs"]["top_logprobs"][0]
                assert end in [t for c in chunks[:-1] for t in c["logprobs"]["tokens"]]
            else:
                assert decode.call_count == 1
        assert llm.create_completion(prompt)["choices"][0]["text"] == " Hello world"


def test_stream_custom_tokenizer_and_interrupts(vocabulary_model, monkeypatch):
    """Keep custom prefix decoding, cleanup and pending bytes local to one request."""
    llm = vocabulary_model
    prompt = [llm.token_bos()]
    parts = [b"Hello ", b", ", b"world", b" END", b" HERE"]
    closed = []

    def decode(tokens, prev_tokens, special):
        assert prev_tokens == prompt and not special
        return b"".join(parts[t - 10] for t in tokens).replace(b" ,", b",")

    def generate(*args, **kwargs):
        try:
            yield from range(10, 15)
        finally:
            closed.append(True)

    monkeypatch.setattr(llm, "tokenizer_", SimpleNamespace(detokenize=decode))
    monkeypatch.setattr(llm._model, "token_to_piece", Mock(side_effect=AssertionError))
    monkeypatch.setattr(llm, "generate", generate)
    monkeypatch.setattr(llm, "n_tokens", 1)
    monkeypatch.setattr(llm, "reset", Mock())
    for action in ("abort", "abort-close", "close", "retry"):
        stream = llm.create_completion(prompt, stream=True, stop=[" END HERE"])
        assert next(stream)["choices"][0]["text"] == "Hello"
        if action.startswith("abort"):
            llm.abort()
        if action.endswith("close"):
            stream.close()
        elif action == "abort":
            chunks = [c["choices"][0] for c in stream]
            assert chunks[-1]["finish_reason"] == "abort"
            assert "".join(c["text"] for c in chunks) == " "
        else:
            assert "".join(c["choices"][0]["text"] for c in stream) == ", world"
    assert len(closed) == 4 and llm.reset.call_count == 2


def test_tokenization_overflow_does_not_allocate_retry_buffer(monkeypatch):
    lib, allocations = internals.llama_cpp, []

    class TokenAllocator:
        def __mul__(self, count):
            allocations.append(count)
            assert count <= 16, "Overflow must not become a retry allocation"
            return ctypes.c_int32 * count

    tokenize = Mock(return_value=-(1 << 31))
    monkeypatch.setattr(lib, "llama_token", TokenAllocator())
    monkeypatch.setattr(lib, "llama_tokenize", tokenize)
    with pytest.raises(RuntimeError, match="int32_t capacity"):
        internals.LlamaModel.tokenize(SimpleNamespace(vocab=123), b"x", False, False)
    assert allocations == [3]
    tokenize.assert_called_once()


@pytest.mark.parametrize("retry", [False, True])
def test_detokenize_overflow_does_not_allocate_retry_buffer(monkeypatch, retry):
    overflow = -(1 << 31)
    detokenize = Mock(side_effect=[-160, overflow] if retry else [overflow])
    monkeypatch.setattr(internals.llama_cpp, "llama_detokenize", detokenize)
    allocations = []

    def allocate(size):
        assert size == 160, "Overflow must not become a retry allocation"
        allocations.append(size)
        return ctypes.create_string_buffer(size)

    monkeypatch.setattr(internals, "ctypes", SimpleNamespace(create_string_buffer=allocate))
    with pytest.raises(OverflowError, match="int32_t capacity"):
        internals.LlamaModel.detokenize(SimpleNamespace(vocab=123), [1])
    assert allocations == ([160] if retry else [])
    assert detokenize.call_count == (2 if retry else 1)


@pytest.mark.parametrize("fail_retry", [False, True])
def test_detokenize_retries_with_required_byte_count(monkeypatch, fail_retry):
    expected = b"a\0" * 80
    sizes = []

    def detokenize(vocab, tokens, count, buffer, size, remove_special, unparse_special):
        sizes.append(size)
        assert len(sizes) <= 2
        if size < len(expected):
            return -len(expected)
        if fail_retry:
            return -(size + 1)
        buffer[:len(expected)] = expected
        return len(expected)

    monkeypatch.setattr(internals.llama_cpp, "llama_detokenize", detokenize)
    model = SimpleNamespace(vocab=123)
    if fail_retry:
        with pytest.raises(RuntimeError, match="Failed to detokenize"):
            internals.LlamaModel.detokenize(model, [1])
    else:
        assert internals.LlamaModel.detokenize(model, [1]) == expected
    assert len(sizes) == 2
    assert sizes[0] < len(expected) and sizes[1] == len(expected)


@pytest.mark.parametrize('kind', ['sequence', 'mixed', 'mrope'])
def test_legacy_batch_input_validation_and_native_layout(kind):
    with closing(internals.LlamaBatch(n_tokens=3, embd=0 if kind == 'sequence' else 2,
                                      n_seq_max=1, mixed=kind == 'mixed', verbose=False)) as batch:
        if kind == 'sequence':
            with pytest.raises(ValueError, match='n_seq_max'):
                batch.add_sequence([1], [0], [1], [True])
            assert batch.batch.n_tokens == 0
        elif kind == 'mixed':
            features = np.arange(1, 5, dtype=np.float32).reshape(2, 2)
            for i, row in enumerate(features):
                batch.add_token_embedding(10 + i, row, i, [0], i == 1)
            features[:] = -1
            np.testing.assert_array_equal(np.ctypeslib.as_array(batch.batch.embd, shape=(4,)), [1, 2, 3, 4])
            assert list(batch.batch.token[:2]) == [10, 11]
        else:
            original_pos = ctypes.cast(batch.batch.pos, ctypes.c_void_p).value
            batch.enable_mrope_positions()
            assert ctypes.cast(batch.batch.pos, ctypes.c_void_p).value != original_pos
            batch.add_embeddings_mrope([1, 2, 3, 4], pos_array=[[4, 5]] * 3 + [[0, 0]],
                                        seq_ids=[0], logits_array=[False, True])
            assert list(batch.batch.pos[:8]) == [4, 5, 4, 5, 4, 5, 0, 0]
        if kind != 'sequence':
            assert batch.batch.n_tokens == 2
            assert list(batch.batch.logits[:2]) == [0, 1]


@pytest.fixture(scope="module")
def llama_cpp_model_path():
    return _required_model_path("LLAMA_TEST_TRANSFORMER_MODEL")


@pytest.fixture(scope="module")
def shared_completion_model(llama_cpp_model_path):
    """Load the common completion model once for independent feature tests."""
    with closing(llama_cpp.Llama(
        llama_cpp_model_path,
        n_gpu_layers=int(os.environ.get("LLAMA_TEST_N_GPU_LAYERS", "0")),
        n_ctx=64, n_batch=32, n_ubatch=32, verbose=False,
        n_threads=multiprocessing.cpu_count(), n_threads_batch=multiprocessing.cpu_count(),
        logits_all=False, swa_full=True, kv_unified=True,
    )) as model:
        yield model


@pytest.fixture
def completion_model(shared_completion_model):
    """Give each feature test a clean context without reloading model weights."""
    shared_completion_model.reset()
    try:
        yield shared_completion_model
    finally:
        shared_completion_model.reset()


@pytest.fixture(scope="module")
def completion_logits_reference(shared_completion_model):
    model = shared_completion_model
    model.reset()
    try:
        tokens = model.tokenize(b"Hello", add_bos=True)
        model.eval(tokens)
        logits = _last_logits(model).copy()
        logits.flags.writeable = False
        return tokens, logits
    finally:
        model.reset()


@pytest.mark.parametrize("unified", [False, True], ids=["partitioned", "unified"])
def test_single_sequence_budget_matches_native_capacity(llama_cpp_model_path, unified, monkeypatch):
    with closing(llama_cpp.Llama(model_path=llama_cpp_model_path, n_ctx=512, n_batch=512,
                                n_ubatch=512, n_seq_max=2, kv_unified=unified,
                                embeddings=True, pooling_type=llama_cpp.LLAMA_POOLING_TYPE_NONE,
                                n_gpu_layers=int(os.environ.get("LLAMA_TEST_N_GPU_LAYERS", "0")),
                                verbose=False)) as model:
        capacity = model._ctx.n_ctx_seq()
        assert model.n_ctx() == model._ctx.n_ctx() == 512
        assert capacity == (512 if unified else 256)
        assert model._n_ctx == model.n_ctx_seq() == len(model.input_ids) == capacity
        token = model.tokenize(b" hello", add_bos=False)[0]
        # Reject oversized prompts before decoding, then fill and shift a valid sequence.
        with pytest.raises(ValueError, match=f"exceed context window of {capacity}"):
            model.create_completion([token] * capacity, max_tokens=1)
        with pytest.raises(RuntimeError, match="larger than the entire context window"):
            model.eval([token] * (capacity + 1))
        model.eval([token] * capacity)
        model.eval([token])
        assert model.n_tokens <= capacity
        assert model.create_completion([token] * 8, max_tokens=1, temperature=0)["choices"]
        decode = Mock(wraps=model._ctx.decode)
        monkeypatch.setattr(model._ctx, "decode", decode)
        with pytest.raises(ValueError, match="exceed"):
            model.embed([[token] * (capacity + 1)], truncate=False)
        decode.assert_not_called()
        length = capacity * 3 // 5
        rows, count = model.embed([[token] * length] * 2, truncate=False, return_count=True)
        assert count == 2 * length and [len(row) for row in rows] == [length, length]
        assert decode.call_count == (2 if unified else 1)
        assert all(np.isfinite(row).all() for row in rows)


def test_backend_sampling_with_varying_extended_batch_outputs(completion_model):
    model = completion_model
    params = type(model.context_params).from_buffer_copy(model.context_params)
    params.n_seq_max = 2
    params.n_outputs_max = params.n_outputs_max_per_seq = 4
    params.embeddings = False
    context = internals.LlamaContext(model=model._model, params=params, verbose=False)
    sampler = internals.LlamaSampler()
    sampler.add_greedy()
    try:
        if not context.set_sampler(0, sampler):
            pytest.skip("Backend greedy sampling is unsupported by this library")
        # Attachment can succeed even when greedy falls back to CPU sampling.
        sampler_name = llama_cpp.llama_sampler_name(sampler.samplers[0])
        if sampler_name == b"-greedy":
            pytest.skip("Greedy backend sampling is unsupported by the output device")
        token = model.tokenize(b"Hello", add_bos=True)[0]
        with internals.LlamaBatchExt(context=context) as batch:
            # Keep four input entries while changing active sampling rows.
            # Sequence 1 has no sampler: padding chains must not publish tokens.
            for seq_id, outputs in ((0, 1), (0, 3), (0, 2), (0, 0), (1, 2), (0, 4)):
                context.memory_clear(True)
                sampler.reset()
                batch.reset()
                batch.add_tokens([token] * 4, positions=range(4), seq_ids=(seq_id,),
                                 outputs=[i < outputs for i in range(4)])
                assert context.decode(batch) == 0
                context.synchronize()
                assert batch.output_indices == tuple(range(outputs))
                for i in range(outputs):
                    sampled = context.get_sampled_token_ith(i)
                    if seq_id == 0:
                        assert 0 <= sampled < model.n_vocab(), (
                            f"seq_id={seq_id}, outputs={outputs}, row={i}, "
                            f"sampled={sampled}, sampler={sampler_name!r}"
                        )
                    else:
                        assert sampled == llama_cpp.LLAMA_TOKEN_NULL
    finally:
        context.close()
        sampler.close()


def test_context_graph_reserve_preserves_decode_results(completion_model, completion_logits_reference):
    model = completion_model
    tokens, expected = completion_logits_reference
    with internals.LlamaBatchExt(context=model._ctx) as batch:
        batch.add_tokens(tokens, positions=range(len(tokens)),
                         outputs=[False] * (len(tokens) - 1) + [True])
        assert model._ctx.decode(batch) == 0
        # decode is asynchronous; reservation must wait before resetting
        # its scheduler. Sequence memory must survive the reservation.
        position = model._ctx.memory_seq_pos_max(0)
        assert model._ctx.graph_reserve(len(tokens), 1, 1)
        assert model._ctx.memory_seq_pos_max(0) == position
        actual = _last_logits(model)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
        batch.reset()
        batch.add_token(tokens[-1], len(tokens), output=True)
        assert model._ctx.decode(batch) == 0
        assert np.isfinite(_last_logits(model)).all()


def test_high_level_interleaved_batch_matches_native_submission(completion_model):
    model = completion_model
    ctx = model._ctx
    token = model.tokenize(b"Hello", add_bos=True)[0]
    width = model.n_embd_inp()
    embedding = np.zeros(width, dtype=np.float32)
    use_mrope = _uses_mrope(model)
    # Compare identical submission shapes: quantized/hybrid models need
    # not produce identical logits for joint vs separate decode calls.
    with _native_batch(ctx.ctx) as native:
        embd = llama_cpp.llama_embd(embedding.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, width)
        for i in range(3):
            idx = (
                llama_cpp.llama_batch_ext_add_embd(native, 0, embd) if i == 1
                else llama_cpp.llama_batch_ext_add_token(native, 0, token)
            )
            assert idx == i
            pos = (llama_cpp.llama_pos * 4)(i, i, i, 0)
            assert llama_cpp.llama_batch_ext_set_pos(native, idx, pos)
            assert llama_cpp.llama_batch_ext_set_output_logits(native, idx, i == 2)
        assert llama_cpp.llama_process(ctx.ctx, llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_DECODE, native) == 0
        expected = _last_logits(model, ctx).copy()
    model.reset()
    with internals.LlamaBatchExt(context=ctx) as batch:
        batch.add_token(token, 0)
        batch.add_embedding(embedding, (1, 1, 1, 0) if use_mrope else 1)
        batch.add_token(token, 2, output=True)
        assert ctx.decode(batch) == 0
        actual = _last_logits(model, ctx)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.fixture(scope="module")
def shared_mtp_runtime():
    model_path = _required_model_path("LLAMA_TEST_HYBRID_MODEL")
    with closing(llama_cpp.Llama(
        model_path, load_mtp=True, n_ctx=64, n_batch=32, n_ubatch=32,
        n_gpu_layers=int(os.environ.get("LLAMA_TEST_N_GPU_LAYERS", "0")),
        verbose=False,
    )) as model:
        if model._model.n_layer_nextn() == 0:
            pytest.fail("Configured hybrid model must have MTP heads")
        params = type(model.context_params).from_buffer_copy(model.context_params)
        params.ctx_type = llama_cpp.llama_context_type.LLAMA_CONTEXT_TYPE_MTP
        params.ctx_other = model._ctx.ctx
        params.n_outputs_max = params.n_outputs_max_per_seq = 1
        with closing(internals.LlamaContext(model=model._model, params=params, verbose=False)) as draft:
            yield model, draft


@pytest.fixture
def mtp_runtime(shared_mtp_runtime):
    model, draft = shared_mtp_runtime
    draft.memory_clear(True)
    try:
        yield model, draft
    finally:
        draft.memory_clear(True)
        model.reset()


def test_recurrent_rollback_tail_must_fit_microbatch(mtp_runtime):
    model, _ = mtp_runtime
    params = type(model.context_params).from_buffer_copy(model.context_params)
    params.n_rs_seq, params.n_ubatch = 4, 5
    with pytest.raises(ValueError, match="n_ubatch > n_rs_seq"):
        internals.LlamaContext(model=model._model, params=params, verbose=False)


@pytest.mark.parametrize("input_kind", ["token", "embedding"])
def test_extended_state_batch_matches_native_mtp(mtp_runtime, input_kind):
    model, draft = mtp_runtime
    width = model.n_embd_nextn()
    rng = np.random.default_rng(42)
    hidden = rng.normal(0, 0.1, width).astype(np.float32)
    token = model.tokenize(b"Hello", add_bos=True)[0]
    embedding = rng.normal(0, 0.1, model._model.n_embd_inp()).astype(np.float32)
    mrope = _uses_mrope(model)
    position = (0, 1, 2, 0) if mrope else 0
    if input_kind == "token":
        with closing(internals.LlamaBatch(n_tokens=1, embd=width, n_seq_max=1, mixed=True)) as old:
            old.add_token_embedding(token, hidden, 0, [0], True)
            assert draft.decode(old) == 0
    else:
        with _native_batch(draft.ctx) as native:
            embd = llama_cpp.llama_embd(embedding.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, embedding.size)
            state = llama_cpp.llama_embd(hidden.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, hidden.size)
            idx = llama_cpp.llama_batch_ext_add_embd(native, 0, embd)
            assert idx == 0
            assert llama_cpp.llama_batch_ext_set_embd_state(native, idx, state)
            pos = (llama_cpp.llama_pos * 4)(*(position if mrope else (position,)))
            assert llama_cpp.llama_batch_ext_set_pos(native, idx, pos)
            assert llama_cpp.llama_batch_ext_set_output_logits(native, idx, True)
            assert llama_cpp.llama_process(draft.ctx, llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_DECODE, native) == 0
    expected = _last_logits(model, draft).copy()
    draft.memory_clear(True)
    with internals.LlamaBatchExt(context=draft) as batch:
        if input_kind == "token":
            batch.add_token(token, 0, output=True, state=hidden)
        else:
            batch.add_embedding(embedding, position, output=True, state=hidden)
        assert draft.decode(batch) == 0
        actual = _last_logits(model, draft)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_extended_batch_native_gc_and_context_cleanup(completion_model, monkeypatch):
    model = completion_model
    free = internals.llama_cpp.llama_batch_ext_free
    released = []

    def release(pointer):
        free(pointer)
        released.append(pointer)

    monkeypatch.setattr(internals.llama_cpp, "llama_batch_ext_free", release)
    data = np.zeros((2, model.n_embd_inp()), dtype=np.float32)
    mrope = _uses_mrope(model)
    positions = [(0, 0, 0, 0), (1, 1, 1, 0)] if mrope else [0, 1]
    for _ in range(3):
        batch = internals.LlamaBatchExt(context=model._ctx)
        batch.add_embeddings(data, positions=positions)
        batch.render()
        batch.cycle = batch
        reference = weakref.ref(batch)
        del batch
        gc.collect()
        assert reference() is None
    assert len(released) == 3
    context = internals.LlamaContext(model=model._model, params=model.context_params, verbose=False)
    try:
        batch = internals.LlamaBatchExt(context=context)
        batch.add_embeddings(data, positions=positions)
        batch.render()
        storage = weakref.ref(batch.entries[0].embedding.base)
        context.close()
        assert storage() is None
        assert len(released) == 4
        batch.close()
        assert len(released) == 4
    finally:
        context.close()


def test_device_capture_rejects_row_decode_on_regular_context(completion_model):
    model = completion_model
    ctx = model._ctx
    names = ("llama_set_embeddings_layer_inp_dev", "llama_supports_embd_row", "llama_batch_ext_add_embd_row")
    if any(getattr(getattr(internals.llama_cpp, name), "__ctypes_optional__", False) for name in names):
        pytest.skip("Native llama.cpp lacks device feature extensions")
    model.reset()
    try:
        ctx.set_embeddings_layer_inp(0, True)
        ctx.set_embeddings_layer_inp_dev(True)
        assert not ctx.supports_embd_row()
        with _native_batch(ctx.ctx) as batch:
            assert llama_cpp.llama_batch_ext_add_embd_row(batch, 0, -1) == -2
            llama_cpp.llama_batch_ext_clear(batch)
            assert llama_cpp.llama_batch_ext_add_embd_row(batch, 0, 0) == 0
            positions = (llama_cpp.llama_pos * 4)(0, 0, 0, 0)
            assert llama_cpp.llama_batch_ext_set_pos(batch, 0, positions)
            assert llama_cpp.llama_process(ctx.ctx, llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_DECODE, batch) == -1
    finally:
        ctx.set_embeddings_layer_inp_dev(False)
        ctx.set_embeddings_layer_inp(0, False)
        model.reset()


def test_extended_batch_matches_legacy_decode(completion_model, completion_logits_reference, tmp_path):
    model = completion_model
    tokens, expected = completion_logits_reference
    with _native_batch(model._ctx.ctx) as batch:
        for pos, token in enumerate(tokens):
            idx = llama_cpp.llama_batch_ext_add_token(batch, 0, token)
            assert idx == pos
            assert llama_cpp.llama_batch_ext_set_pos(batch, idx, ctypes.byref(llama_cpp.llama_pos(pos)))
            assert llama_cpp.llama_batch_ext_set_output_logits(batch, idx, pos == len(tokens) - 1)
        assert llama_cpp.llama_process(model._ctx.ctx, llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_DECODE, batch) == 0
        actual = _last_logits(model)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
        assert llama_cpp.llama_state_seq_get_size(model._ctx.ctx, 0) == llama_cpp.llama_state_seq_get_size_ext(
            model._ctx.ctx, 0, llama_cpp.LLAMA_STATE_SEQ_FLAGS_NONE
        )

        session_path = os.fsencode(tmp_path / "session.bin")
        token_array = (llama_cpp.llama_token * len(tokens))(*tokens)
        assert llama_cpp.llama_state_save_file(model._ctx.ctx, session_path, token_array, len(tokens)) is True
        sequence_path = tmp_path / "sequence.bin"
        assert llama_cpp.llama_state_seq_save_file(
            model._ctx.ctx, os.fsencode(sequence_path), 0, token_array, len(tokens)
        ) > 0
        for path, magic, version in (
            (tmp_path / "session.bin", llama_cpp.LLAMA_SESSION_MAGIC, llama_cpp.LLAMA_SESSION_VERSION),
            (sequence_path, llama_cpp.LLAMA_STATE_SEQ_MAGIC, llama_cpp.LLAMA_STATE_SEQ_VERSION),
        ):
            with path.open("rb") as saved:
                header = (ctypes.c_uint32 * 2).from_buffer_copy(saved.read(8))
            assert tuple(header) == (magic, version)
        model.reset()
        restored = (llama_cpp.llama_token * len(tokens))()
        count = ctypes.c_size_t()
        assert llama_cpp.llama_state_load_file(
            model._ctx.ctx, session_path, restored, len(tokens), ctypes.byref(count)
        ) is True
        assert count.value == len(tokens)
        assert list(restored) == tokens
        assert llama_cpp.llama_state_load_file(
            model._ctx.ctx, os.fsencode(tmp_path / "missing.bin"), restored, len(tokens), ctypes.byref(count)
        ) is False

        # Compare embedding input and the by-value llama_embd setters.
        model.reset()
        width = model.n_embd_inp()
        zeros = (ctypes.c_float * width)()
        embd = llama_cpp.llama_embd(zeros, 1, width)
        use_mrope = _uses_mrope(model)
        legacy = internals.LlamaBatch(n_tokens=2, embd=width, n_seq_max=1)
        try:
            embedding_data = np.zeros(2 * width, dtype=np.float32)
            if use_mrope:
                legacy.add_embeddings_mrope(
                    embedding_data, pos_array=[[0, 1]] * 3 + [[0, 0]],
                    seq_ids=[0], logits_array=[False, True],
                )
            else:
                legacy.add_embeddings(
                    embedding_data, pos_array=[0, 1],
                    seq_ids=[0], logits_array=[False, True],
                )
            assert model._ctx.decode(legacy) == 0
            expected = _last_logits(model).copy()
        finally:
            legacy.close()
        model.reset()
        llama_cpp.llama_batch_ext_clear(batch)
        assert llama_cpp.llama_batch_ext_add_embd(batch, 0, embd) == 0
        assert llama_cpp.llama_batch_ext_add(batch, 0) == 1
        assert llama_cpp.llama_batch_ext_set_embd_token(batch, 1, embd)
        assert not llama_cpp.llama_batch_ext_set_embd_state(batch, 1, embd)
        for pos in range(2):
            positions = (llama_cpp.llama_pos * 4)(pos, pos, pos, 0)
            assert llama_cpp.llama_batch_ext_set_pos(batch, pos, positions)
            assert llama_cpp.llama_batch_ext_set_output_embd(batch, pos, pos == 1)
        assert llama_cpp.llama_process(model._ctx.ctx, llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_DECODE, batch) == 0
        actual = _last_logits(model)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_native_sampler_chain_decode(completion_model):
    model = completion_model
    assert model.tokenize(b'Hello, world!', special=True) == [9707, 11, 1879, 0]
    tokens = model.tokenize(b'The quick brown fox jumps', special=True)
    with closing(internals.LlamaBatch(n_tokens=len(tokens), embd=0, n_seq_max=1)) as batch, \
            closing(internals.LlamaSampler()) as sampler:
        sampler.add_top_k(50)
        sampler.add_top_p(0.9, 1)
        sampler.add_temp(0.8)
        sampler.add_dist(1337)
        batch.add_sequence(tokens, list(range(len(tokens))), [0],
                           [False] * (len(tokens) - 1) + [True])
        assert model._ctx.decode(batch) == 0
        for pos in range(len(tokens), len(tokens) + 4):
            token = sampler.sample(model._ctx, -1)
            assert 0 <= token < model.n_vocab()
            batch.reset()
            batch.add_token(token, pos, [0], True)
            assert model._ctx.decode(batch) == 0
        assert model._ctx.memory_seq_pos_max(0) == len(tokens) + 3


def test_sampling_history_windows_use_runtime_context(completion_model, monkeypatch):
    model = completion_model
    calls = []
    native_context = internals.LlamaSamplingContext
    native_init = llama_cpp.llama_sampler_chain_init
    timings = []

    def init_chain(params):
        timings.append(params.no_perf)
        return native_init(params)

    monkeypatch.setattr(internals.llama_cpp, "llama_sampler_chain_init", init_chain)

    def record(params, native_model):
        calls.append((params.penalty_last_n, params.dry_penalty_last_n))
        return native_context(params, native_model)

    monkeypatch.setattr("llama_cpp.llama.LlamaSamplingContext", record)
    tokens = model.tokenize(b"Repeat this word")
    if model._sampling_ctx is not None:
        model._sampling_ctx.close()
        model._sampling_ctx = None
    model.eval(tokens)
    for window in (0, -1):
        monkeypatch.setattr(model.context_params, "no_perf", window == -1)
        options = dict(penalty_last_n=window, dry_penalty_last_n=window,
                       repeat_penalty=1.2, dry_multiplier=0.4, dry_seq_breakers=[])
        assert 0 <= model.sample(**options) < model.n_vocab()
        with closing(model.generate(tokens, **options)) as generation:
            token = next(generation)
            assert 0 <= token < model.n_vocab()
            sampler = model._sampling_ctx
            assert sampler._cur_p is None and list(sampler.prev) == [token]
            assert llama_cpp.llama_perf_sampler(sampler.sampler_chain.sampler).n_sample == 1
        model._sampling_ctx.close()
        model._sampling_ctx = None
    assert timings == [False, False, True, True]
    assert calls == [(0, 0), (0, 0), (model.n_ctx_seq(), model.n_ctx_seq()),
                     (model.n_ctx_seq(), model.n_ctx_seq())]


@pytest.mark.parametrize("stream", [False, True])
def test_native_decode_abort_finishes_and_resets_context(
    completion_model, monkeypatch, stream
):
    """A native decode abort must be a normal, reusable completion boundary."""

    class RecordingCache:
        def __init__(self):
            self.writes = []

        def __getitem__(self, _key):
            raise KeyError

        def __setitem__(self, key, value):
            self.writes.append((key, value))

    cache = RecordingCache()
    monkeypatch.setattr(completion_model._ctx, "decode", Mock(side_effect=internals.LlamaDecodeAbort("native abort")))
    monkeypatch.setattr(completion_model, "cache", cache)

    output = completion_model.create_completion(
        "Abort this request during prompt evaluation", max_tokens=4, stream=stream,
    )
    result = list(output)[-1] if stream else output

    assert result["choices"][0]["finish_reason"] == "abort"
    assert completion_model.n_tokens == 0
    assert completion_model._ctx.memory_seq_pos_min(0) == -1
    assert completion_model._ctx.memory_seq_pos_max(0) == -1
    assert cache.writes == []


@pytest.mark.parametrize("rollback", [False, True], ids=["append", "rollback"])
def test_real_transformer_prefix_and_state(completion_model, rollback):
    model = completion_model
    assert not model.is_hybrid
    tokens = model.tokenize(b"The capital of France is")
    def complete():
        return model.create_completion(tokens, max_tokens=4, temperature=0,
                                       seed=42)["choices"][0]["text"]
    reference = complete()
    model.reset()
    model.eval(tokens[:-1])
    if rollback:
        model.eval(tokens[-1:])
    assert complete() == reference
    state = model.save_state()
    model.eval(tokens[-1:])
    model.load_state(state)
    assert model.n_tokens == state.n_tokens
    np.testing.assert_array_equal(model._restored_logits, state.last_logits)


@pytest.mark.parametrize('control', ['grammar', 'logit_bias', 'processor'])
def test_sampling_constraints_reach_generated_output(completion_model, control):
    model = completion_model
    if control == 'grammar':
        grammar = llama_cpp.LlamaGrammar.from_string(
            'root ::= "{" [ ]? "\\\"age\\\"" ":" [ ]? [0-9]+ "}"')
        result = model.create_completion('Generate a JSON with age:', max_tokens=20,
                                         grammar=grammar, temperature=0)
        parsed = json.loads(result['choices'][0]['text'])
        assert len(parsed) == 1 and isinstance(parsed['age'], int)
    else:
        token = model.tokenize(b' banana', add_bos=False)[0]
        options = {'logit_bias': {token: 100.0}}
        if control == 'processor':
            def force_token(input_ids, scores):
                assert len(input_ids) > 0
                forced = np.full_like(scores, -np.inf)
                forced[token] = 0
                return forced
            options = {'logits_processor': llama_cpp.LogitsProcessorList([force_token])}
        result = model.create_completion('I like to eat', max_tokens=1,
                                         temperature=0, **options)
        assert result['choices'][0]['text'] == model.detokenize([token]).decode()


@pytest.mark.parametrize("model_class,n_seq_max", [(llama_cpp.Llama, 2), (LlamaEmbedding, 1)])
def test_real_llama_base_embedding_api(llama_cpp_model_path, model_class, n_seq_max):
    with closing(model_class(
        model_path=llama_cpp_model_path,
        n_gpu_layers=int(os.environ.get("LLAMA_TEST_N_GPU_LAYERS", "0")),
        embeddings=True, n_ctx=32, n_batch=32, n_ubatch=32, n_seq_max=n_seq_max,
        kv_unified=True, pooling_type=LLAMA_POOLING_TYPE_NONE, verbose=False,
    )) as model:
        token_inputs = [model.tokenize(text) for text in (b"Hello", b"world")]
        embeddings, token_count = model.embed(token_inputs, normalize=True, return_count=True)
        assert len(embeddings) == len(token_inputs)
        assert token_count == sum(map(len, token_inputs))
        assert len(embeddings[0]) == len(token_inputs[0])
        assert np.linalg.norm(embeddings[0][0]) == pytest.approx(1.0)

        split_embeddings = model.embed("Hello\nworld", separator="\n", normalize=False)
        assert len(split_embeddings) == 2

        response = model.create_embedding(["Hello", "world"], normalize=2)
        assert response["object"] == "list"
        assert len(response["data"]) == 2
        assert response["usage"]["prompt_tokens"] > 0
        assert response["usage"]["total_tokens"] == response["usage"]["prompt_tokens"]
