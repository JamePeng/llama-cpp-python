from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import io
import math
import os
import re
import sys
import threading
import wave

from collections import Counter
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing_extensions import Self
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    Protocol,
    TYPE_CHECKING,
    cast,
)

import urllib.request
import numpy as np
from urllib.error import URLError, HTTPError

import llama_cpp.llama_cpp as llama_cpp_lib
import llama_cpp.llama_types as llama_types
import llama_cpp.llama_grammar as llama_grammar

if TYPE_CHECKING:
    import llama_cpp.llama as llama_core
    import llama_cpp.mtmd_cpp as mtmd_cpp

from ._logger import ggml_log_callback
from ._ggml import GGMLType

from llama_cpp.llama_chat_format import (
    _convert_completion_to_chat,
    _convert_completion_to_chat_function,
    _grammar_for_response_format,
    _chat_completion_options,
    _reasoning_parser,
    _validate_chat_template_kwargs,
    _split_assistant_prefill,
    ImmutableSandboxedEnvironment,
    Jinja2ChatFormatter,
)

# Mirror the decoder limits in tools/mtmd/mtmd-helper.cpp for error messages.
_MTMD_MAX_IMAGE_PIXELS = 64 * 1024 * 1024
_MTMD_MAX_AUDIO_SECONDS = 3600


@dataclass(frozen=True)
class MTMDEncodedChunk:
    """Owned text tokens or projected features, with absolute decoder positions."""

    kind: int
    tokens: Tuple[int, ...]
    embeddings: Optional[np.ndarray]
    positions: Tuple[Any, ...]
    n_pos: int
    use_non_causal: bool


class MTMDInputChunks:
    """Request-scoped native chunks; encode() returns independently owned data."""

    def __init__(self, handler, chunks):
        """Track the native chunks and their token and position counts for this request."""
        self._handler = handler
        self._chunks = chunks
        self.n_tokens = handler._mtmd_cpp.mtmd_helper_get_n_tokens(chunks)
        self.n_pos = handler._mtmd_cpp.mtmd_helper_get_n_pos(chunks)

    def encode(self) -> Tuple[MTMDEncodedChunk, ...]:
        """Copy tokens, media features and positions before native resources expire."""
        if self._handler is None:
            raise RuntimeError("MTMD chunks are outside their owning request")
        return self._handler.encode(self)


class MTMDBaseHandler:
    """Shared MTMD configuration, media processing, and native resource management."""

    def __init__(
        self,
        mmproj_path: Optional[str] = None,
        verbose: bool = True,
        use_gpu: bool = True,
        image_min_tokens: int = -1,
        image_max_tokens: int = -1,
        batch_max_tokens: int = 1024,
        mtmd_helper_init_opt: Optional[Any] = None,
        video_fps_target: Optional[float] = None,
        video_ffmpeg_bin_dir: Optional[Union[str, os.PathLike[str]]] = None,
        video_timestamp_interval_ms: Optional[int] = None,
        flash_attn: Optional[bool] = None,
        video_no_soundtrack: Optional[bool] = None,
        video_decoder: Optional[mtmd_cpp.mtmd_helper_video_decoder] = None,
        **kwargs
    ):
        """Configure the projector and media decoders for lazy initialization."""

        self.log_prefix = self.__class__.__name__
        self.verbose = verbose

        # Backward compatibility: `clip_model_path` was the old name for `mmproj_path`.
        # Accept it for existing user code, warn during initialization, and normalize
        # all internal usage to `mmproj_path`.
        clip_model_path = kwargs.pop("clip_model_path", None)
        if mmproj_path is None and clip_model_path is not None:
            mmproj_path = clip_model_path
            if self.verbose:
                print(
                    f"{self.log_prefix}(__init__): `clip_model_path` is deprecated; "
                    "please use `mmproj_path` instead.",
                    file=sys.stderr,
                )

        if kwargs:
            unexpected_args = ", ".join(f"'{k}'" for k in kwargs.keys())
            raise TypeError(
                f"Initialization Error in {self.log_prefix}: Received unexpected keyword argument(s) {unexpected_args}.\n"
                f"If you are passing model-specific parameters, ensure they are supported by {self.log_prefix}."
            )

        if mmproj_path is None:
            raise ValueError(
                f"{self.log_prefix}(__init__): `mmproj_path` is required. "
                "`clip_model_path` is accepted only as a deprecated compatibility alias."
            )

        self.mmproj_path = mmproj_path
        if not os.path.exists(self.mmproj_path):
            raise ValueError(
                f"{self.log_prefix}(__init__): mmproj path does not exist: {self.mmproj_path}"
            )

        self.image_min_tokens = image_min_tokens
        self.image_max_tokens = image_max_tokens
        self.batch_max_tokens = batch_max_tokens
        self.use_gpu = use_gpu
        if flash_attn is not None and not isinstance(flash_attn, bool):
            raise TypeError("flash_attn must be bool or None")
        self.flash_attn = flash_attn
        if video_no_soundtrack is not None and not isinstance(video_no_soundtrack, bool):
            raise TypeError("video_no_soundtrack must be bool or None")

        import llama_cpp.mtmd_cpp as mtmd_cpp
        self._mtmd_cpp = mtmd_cpp
        self.mtmd_ctx: Optional[mtmd_cpp.mtmd_context_p] = None

        video_overrides = (
            video_fps_target,
            video_ffmpeg_bin_dir,
            video_timestamp_interval_ms,
            video_no_soundtrack,
            video_decoder,
        )
        if mtmd_helper_init_opt is not None and any(
            value is not None for value in video_overrides
        ):
            raise ValueError(
                f"{self.log_prefix}(__init__): `mtmd_helper_init_opt` cannot be "
                "combined with individual `video_*` options."
            )

        if mtmd_helper_init_opt is not None:
            if not isinstance(mtmd_helper_init_opt, mtmd_cpp.mtmd_helper_init_opt):
                raise TypeError(
                    f"{self.log_prefix}(__init__): `mtmd_helper_init_opt` must be "
                    "an instance of mtmd_cpp.mtmd_helper_init_opt."
                )
            self._mtmd_helper_init_opt = mtmd_helper_init_opt
            self._video_ffmpeg_bin_dir_bytes: Optional[bytes] = None
        else:
            self._mtmd_helper_init_opt = mtmd_cpp.mtmd_helper_init_opt_default()
            self._video_ffmpeg_bin_dir_bytes = None
            if video_no_soundtrack is not None:
                self._mtmd_helper_init_opt.video_params.no_soundtrack = video_no_soundtrack
            if video_fps_target is not None:
                self._mtmd_helper_init_opt.video_params.fps_target = video_fps_target
            if video_ffmpeg_bin_dir is not None:
                ffmpeg_bin_dir = os.path.abspath(
                    os.fspath(video_ffmpeg_bin_dir)
                )
                if not os.path.isdir(ffmpeg_bin_dir):
                    raise ValueError(
                        f"{self.log_prefix}(__init__): `video_ffmpeg_bin_dir` "
                        f"is not an existing directory: {ffmpeg_bin_dir}"
                    )

                executable_suffix = ".exe" if os.name == "nt" else ""
                invalid_executables = []
                for executable_name in ("ffmpeg", "ffprobe"):
                    executable_path = os.path.join(
                        ffmpeg_bin_dir,
                        executable_name + executable_suffix,
                    )
                    is_valid = os.path.isfile(executable_path)
                    if os.name != "nt":
                        is_valid = is_valid and os.access(executable_path, os.X_OK)
                    if not is_valid:
                        invalid_executables.append(executable_path)

                if invalid_executables:
                    raise ValueError(
                        f"{self.log_prefix}(__init__): `video_ffmpeg_bin_dir` must "
                        "contain usable ffmpeg and ffprobe executables; missing or "
                        f"not executable: {', '.join(invalid_executables)}"
                    )

                self._video_ffmpeg_bin_dir_bytes = os.fsencode(
                    ffmpeg_bin_dir
                )
                self._mtmd_helper_init_opt.video_params.ffmpeg_bin_dir = (
                    self._video_ffmpeg_bin_dir_bytes
                )
            if video_timestamp_interval_ms is not None:
                self._mtmd_helper_init_opt.video_params.timestamp_interval_ms = (
                    video_timestamp_interval_ms
                )

        # Keep decoder/callback owners alive until native child cleanup finishes.
        # Callbacks may run concurrently; do not mutate the table while open.
        self._video_decoder = None
        if video_decoder is not None:
            if not isinstance(video_decoder, mtmd_cpp.mtmd_helper_video_decoder):
                raise TypeError("video_decoder must be an mtmd_helper_video_decoder instance")
            self._mtmd_helper_init_opt.video_params.decoder = ctypes.pointer(video_decoder)
        decoder_ptr = self._mtmd_helper_init_opt.video_params.decoder
        if decoder_ptr:
            decoder = decoder_ptr.contents
            if not all((decoder.open, decoder.read_frame, decoder.close)):
                raise ValueError("video_decoder requires open, read_frame and close callbacks")
            self._video_decoder = video_decoder if video_decoder is not None else decoder
        # Distinguish decoder output across handlers without invalidating repeated requests.
        self._video_decoder_cache_key = os.urandom(16).hex() if decoder_ptr else None

        self.is_support_vision = False
        self.is_support_audio = False
        self.is_support_video = False
        # Shared capability snapshot, populated when the projector is initialized.
        self.capabilities: Optional[mtmd_cpp.mtmd_helper_cap] = None

        self._exit_stack = ExitStack()
        self._mtmd_lock = threading.RLock()
        self._active_requests = 0
        self._closed = False
        self._bound_model = None

    def _init_mtmd_context(self, llama_model: llama_core.Llama):
        """Bind the projector after initialization succeeds and reuse it for the same Llama instance."""
        with self._mtmd_lock:
            self._require_model_open(llama_model)
            if self._closed:
                raise RuntimeError("MTMD handler is closed")
            if self.mtmd_ctx is not None:
                if self._bound_model is not llama_model:
                    raise ValueError("MTMD handler is bound to a different Llama model")
                return
            try:
                self._open_mtmd_context(llama_model)
            except BaseException:
                self._release_projector()
                raise
            self._bound_model = llama_model

    def _open_mtmd_context(self, llama_model: llama_core.Llama):
        """Load the projector for this model and query its media capabilities."""
        self._mtmd_cpp.mtmd_helper_log_set(ggml_log_callback, ctypes.c_void_p(0))

        # Get default parameters
        self.mctx_params = self._mtmd_cpp.mtmd_context_params_default()
        self.mctx_params.use_gpu = self.use_gpu
        self.mctx_params.device = None
        self.mctx_params.print_timings = self.verbose
        self.mctx_params.n_threads = llama_model.n_threads
        flash_types = llama_cpp_lib.llama_flash_attn_type
        self.mctx_params.flash_attn_type = (
            flash_types.LLAMA_FLASH_ATTN_TYPE_AUTO if self.flash_attn is None else
            flash_types.LLAMA_FLASH_ATTN_TYPE_ENABLED if self.flash_attn else
            flash_types.LLAMA_FLASH_ATTN_TYPE_DISABLED
        )
        self.mctx_params.warmup = True
        if self.image_min_tokens > 0:
            self.mctx_params.image_min_tokens = self.image_min_tokens
        if self.image_max_tokens > 0:
            self.mctx_params.image_max_tokens = self.image_max_tokens
        if (self.image_max_tokens < self.image_min_tokens) and self.image_max_tokens > 0:
            raise ValueError(f"{self.log_prefix}(_init_mtmd_context): Configuration Error! image_max_tokens ({self.image_max_tokens}) "
                                f"cannot be less than image_min_tokens ({self.image_min_tokens}).")
        self.mctx_params.batch_max_tokens = self.batch_max_tokens

        # Initialize mtmd context
        self.mtmd_ctx = self._mtmd_cpp.mtmd_init_from_file(
            self.mmproj_path.encode(),
            llama_model.model,
            self.mctx_params
        )

        if self.mtmd_ctx is None:
            raise ValueError(
                f"{self.log_prefix}(_init_mtmd_context): Failed to load mtmd context from: {self.mmproj_path}. "
                "Check the model/projector pairing and native logs for invalid preprocessing settings "
                "such as image tile limits."
            )
        self.media_marker = self._mtmd_cpp.mtmd_get_marker(self.mtmd_ctx).decode("utf-8")
        self.capabilities = self._query_capabilities(llama_model)

        # Check if vision is supported
        self.is_support_vision = self.capabilities.vision
        if self.is_support_vision:
            if self.verbose:
                print(f"{self.log_prefix}(_init_mtmd_context): Vision support detected.", file=sys.stderr)
        else:
            if self.verbose:
                print(f"{self.log_prefix}(_init_mtmd_context): Vision is NOT supported by this mmproj model backend.", file=sys.stderr)

        # Check if audio is supported
        self.is_support_audio = self.capabilities.audio
        if self.is_support_audio:
            if self.verbose:
                print(f"{self.log_prefix}(_init_mtmd_context): Audio support detected.", file=sys.stderr)
        else:
            if self.verbose:
                print(f"{self.log_prefix}(_init_mtmd_context): Audio is NOT supported by this mmproj model backend.", file=sys.stderr)

        # Check if video is supported
        self.is_support_video = bool(self.capabilities.video or
                                     (self.capabilities.vision and self._video_decoder is not None))
        if self.is_support_video:
            if self.verbose:
                print(f"{self.log_prefix}(_init_mtmd_context): Video support detected.", file=sys.stderr)
        else:
            if self.verbose:
                print(f"{self.log_prefix}(_init_mtmd_context): Video support is NOT available in this build.", file=sys.stderr)

    def _query_capabilities(self, llama_model: llama_core.Llama):
        """Read the native capability report or assemble it from legacy queries."""
        mtmd = self._mtmd_cpp
        query = getattr(mtmd, "mtmd_helper_get_capabilities", None)
        if query is not None and not getattr(query, "__ctypes_optional__", False):
            return query(llama_model.model, self.mtmd_ctx)

        # Older DLLs expose separate queries; match the unified helper's semantics.
        audio_type = mtmd.mtmd_gen_audio_get_info(self.mtmd_ctx).type
        types = mtmd.mtmd_gen_audio_type
        audio_gen = audio_type != types.MTMD_GEN_AUDIO_TYPE_NONE
        text_gen = not audio_gen or llama_cpp_lib.llama_model_chat_template(llama_model.model, None) is not None
        chat = text_gen and mtmd.mtmd_helper_model_can_chat(llama_model._ctx.ctx, self.mtmd_ctx)
        delay_query = llama_cpp_lib.llama_model_n_tokens_delay
        if chat and not getattr(delay_query, "__ctypes_optional__", False):
            chat = delay_query(llama_model.model) == 0
        stream_query = getattr(mtmd, "mtmd_support_audio_stream", None)
        audio_stream = (
            bool(stream_query(self.mtmd_ctx))
            if stream_query is not None and not getattr(stream_query, "__ctypes_optional__", False)
            else False
        )
        return mtmd.mtmd_helper_cap(
            chat=chat,
            vision=mtmd.mtmd_support_vision(self.mtmd_ctx),
            audio=mtmd.mtmd_support_audio(self.mtmd_ctx),
            video=mtmd.mtmd_helper_support_video(self.mtmd_ctx),
            audio_stream=audio_stream,
            audio_duplex=audio_stream and audio_type == types.MTMD_GEN_AUDIO_TYPE_MOSHI,
            text_gen=text_gen,
            audio_gen=audio_gen,
            audio_gen_spk_ref=audio_type in (
                types.MTMD_GEN_AUDIO_TYPE_QWEN3TTS, types.MTMD_GEN_AUDIO_TYPE_POCKETTTS,
            ),
        )

    def close(self) -> None:
        """Explicitly free the shared mtmd resources."""
        # A decoder worker must not wait on the lock held by its requesting thread.
        if getattr(self, "_active_requests", 0):
            raise RuntimeError("Cannot close MTMD handler inside an active request")
        with getattr(self, "_mtmd_lock", ExitStack()):
            if getattr(self, "_active_requests", 0):
                raise RuntimeError("Cannot close MTMD handler inside an active request")
            self._close_resources()

    def _close_resources(self) -> None:
        """Close dependent resources and the projector before releasing decoder callbacks."""
        cleanup = getattr(self, "_exit_stack", None)
        self._exit_stack = None
        self._closed = True
        try:
            # Dependent resources must be freed before the mtmd context.
            if cleanup is not None:
                cleanup.close()
        finally:
            try:
                self._release_projector()
            finally:
                # Native video close callbacks must finish before dropping these owners.
                self._video_decoder = None
                self._mtmd_helper_init_opt = None

    def _release_projector(self):
        """Release the native projector and clear its model binding and capabilities."""
        ctx = getattr(self, "mtmd_ctx", None)
        self.mtmd_ctx = self._bound_model = self.mctx_params = self.capabilities = None
        self.media_marker = None
        self.is_support_vision = self.is_support_audio = self.is_support_video = False
        if ctx is not None:
            self._mtmd_cpp.mtmd_free(ctx)

    @staticmethod
    def _require_model_open(model) -> None:
        """Raise if the Llama instance has already released its context."""
        if hasattr(model, "_ctx") and (model._ctx is None or not model._ctx.ctx):
            raise RuntimeError("Llama model is closed")

    def __del__(self) -> None:
        """Attempt to close native resources during finalization."""
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> Self:
        """Return this handler; initialization remains lazy."""
        if self._closed:
            raise RuntimeError("MTMD handler is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Release the projector and its dependent resources."""
        self.close()

    def _validate_mtmd_inputs(
        self,
        *,
        text: str,
        bitmaps: Optional[List[Any]] = None,
    ) -> None:
        """Check the context, text and one-to-one media marker mapping."""
        if self.mtmd_ctx is None:
            raise ValueError(
                f"{self.log_prefix}(_validate_mtmd_inputs): mtmd context not initialized."
            )

        if not isinstance(text, str):
            raise TypeError(
                f"{self.log_prefix}(_validate_mtmd_inputs): text must be str, "
                f"got {type(text).__name__}."
            )

        if not self.media_marker:
            raise ValueError(
                f"{self.log_prefix}(_validate_mtmd_inputs): media marker must not be empty."
            )

        if bitmaps is None:
            bitmaps = []

        marker_count = text.count(self.media_marker)
        bitmap_count = len(bitmaps)

        if marker_count != bitmap_count:
            raise ValueError(
                f"{self.log_prefix}(_validate_mtmd_inputs): media marker mismatch\n"
                f"- marker_count={marker_count}\n"
                f"- bitmap_count={bitmap_count}\n"
                f"- media_marker={self.media_marker!r}\n"
                "The rendered prompt must contain exactly one media marker per decoded media input."
            )

        for i, bitmap in enumerate(bitmaps):
            if bitmap is None:
                raise ValueError(
                    f"{self.log_prefix}(_validate_mtmd_inputs): bitmap[{i}] is None."
                )

    @staticmethod
    def _tokenization_error_hint(status: int, *, from_parts: bool = False) -> str:
        """Explain native tokenization failures for marker and ordered-part inputs."""
        if status == 1:
            if from_parts:
                return "Each input part must contain either text or a bitmap."
            return "Media marker count mismatch. Use one marker per media item."
        if status == 2:
            return ("Media preprocessing failed. Check that audio is long enough, images or video frames "
                    "are valid, and the projector supports the input.")
        return "Check the native MTMD logs for details."

    def tokenize_parts(self, model: llama_core.Llama, parts: Sequence[Union[str, bytes]],
                       *, add_special: bool = True, parse_special: bool = True,
                       allow_video: bool = False, video_no_soundtrack: Optional[bool] = None,
                       video_no_pixel_aspect: Optional[bool] = None, audio_resample_sinc: Optional[bool] = None):
        """Tokenize ordered str/bytes parts without manually inserting media markers."""
        return self.tokenize(model, None, parts=parts, add_special=add_special,
                             parse_special=parse_special, allow_video=allow_video,
                             video_no_soundtrack=video_no_soundtrack,
                             video_no_pixel_aspect=video_no_pixel_aspect, audio_resample_sinc=audio_resample_sinc)

    @contextmanager
    def tokenize(self, model: llama_core.Llama, prompt: Optional[str],
                 media: Sequence[bytes] = (), *, parts: Optional[Sequence[Union[str, bytes]]] = None,
                 add_special: bool = True, parse_special: bool = True,
                 allow_video: bool = False, video_no_soundtrack: Optional[bool] = None,
                 video_no_pixel_aspect: Optional[bool] = None, audio_resample_sinc: Optional[bool] = None):
        """Yield scoped chunks from text/ordered media bytes, or explicit str/bytes parts.

        Text prompts need one native media marker per payload. Special-token flags
        apply to text. Set allow_video to accept encoded video on a compatible
        projector. video_no_soundtrack skips video audio, video_no_pixel_aspect
        uses stored dimensions, and audio_resample_sinc enables windowed sinc
        resampling. Each override applies to this request only. None inherits
        the handler setting.
        The model and handler must stay open and must not be used concurrently.
        """
        if not isinstance(allow_video, bool):
            raise TypeError("allow_video must be bool")
        overrides = {}
        for name, value in (("video_no_soundtrack", video_no_soundtrack),
                            ("video_no_pixel_aspect", video_no_pixel_aspect),
                            ("audio_resample_sinc", audio_resample_sinc)):
            if value is not None:
                if not isinstance(value, bool):
                    raise TypeError(f"{name} must be bool or None")
                overrides[name] = value
        with self._mtmd_lock:
            self._init_mtmd_context(model)
            if parts is not None and (prompt is not None or media):
                raise ValueError("Use either prompt/media or parts")
            self._active_requests += 1
            request = None
            try:
                with ExitStack() as cleanup:
                    native = self._mtmd_cpp

                    def bitmap(payload):
                        """Keep decoded bitmaps and their lazy video readers alive during tokenization."""
                        image, video = self._create_bitmap_from_bytes(payload, **overrides)
                        if video:
                            cleanup.callback(native.mtmd_helper_video_free, video)
                        if image:
                            cleanup.callback(native.mtmd_bitmap_free, image)
                        if video:
                            if not allow_video:
                                raise ValueError("Video bytes require allow_video=True")
                            if not self.is_support_video:
                                raise ValueError("MTMD handler does not support video input")
                            return image
                        is_audio = native.mtmd_bitmap_is_audio(image)
                        if is_audio and not self.is_support_audio:
                            raise ValueError("MTMD projector does not support audio input")
                        if not is_audio and not self.is_support_vision:
                            raise ValueError("MTMD projector does not support image input")
                        return image

                    texts, native_parts, bitmaps = [], [], []
                    if parts is not None:
                        for part in parts:
                            if isinstance(part, str):
                                encoded = part.encode("utf-8")
                                text = native.mtmd_input_text(encoded, len(encoded), False, parse_special)
                                texts.append(text)
                                native_parts.append(native.mtmd_input_part(ctypes.pointer(text), None))
                            elif isinstance(part, bytes):
                                native_parts.append(native.mtmd_input_part(None, bitmap(part)))
                            else:
                                raise TypeError("parts must contain text strings or media bytes")
                    else:
                        bitmaps = [bitmap(payload) for payload in media]
                    chunks = native.mtmd_input_chunks_init()
                    if not chunks:
                        raise MemoryError("Cannot allocate MTMD chunks")
                    cleanup.callback(native.mtmd_input_chunks_free, chunks)
                    if parts is not None:
                        pointers = (native.mtmd_input_part_p_ctypes * len(native_parts))(
                            *(ctypes.pointer(part) for part in native_parts))
                        status = native.mtmd_tokenize_from_parts(self.mtmd_ctx, chunks, pointers,
                                                                 len(native_parts), add_special)
                    else:
                        if not isinstance(prompt, str):
                            raise TypeError("prompt must be a text string")
                        self._validate_mtmd_inputs(text=prompt, bitmaps=bitmaps)
                        encoded = prompt.encode("utf-8")
                        text = native.mtmd_input_text(encoded, len(encoded), add_special, parse_special)
                        pointers = (native.mtmd_bitmap_p_ctypes * len(bitmaps))(*bitmaps)
                        status = native.mtmd_tokenize(self.mtmd_ctx, chunks, ctypes.byref(text),
                                                      pointers, len(bitmaps))
                    if status != 0:
                        hint = self._tokenization_error_hint(status, from_parts=parts is not None)
                        raise ValueError(f"MTMD tokenization failed (code {status}). {hint}")
                    request = MTMDInputChunks(self, chunks)
                    yield request
            finally:
                if request is not None:
                    request._chunks = None
                    request._handler = None
                self._active_requests -= 1

    def encode(self, request: MTMDInputChunks) -> Tuple[MTMDEncodedChunk, ...]:
        """Encode compatible media batches and copy results in original chunk order."""
        with self._mtmd_lock:
            if request._handler is not self or request._chunks is None or self._closed:
                raise RuntimeError("MTMD chunks are outside their owning request")
            self._require_model_open(self._bound_model)
            native = self._mtmd_cpp
            chunks = [native.mtmd_input_chunks_get(request._chunks, i)
                      for i in range(native.mtmd_input_chunks_size(request._chunks))]
            result, pending = {}, []
            position = 0
            mrope = native.mtmd_decode_use_mrope(self.mtmd_ctx)
            with ExitStack() as cleanup:
                batch = None

                def flush():
                    """Encode pending chunks and copy their features before releasing the batch."""
                    nonlocal batch
                    if not pending:
                        return
                    if native.mtmd_batch_encode(batch) != 0:
                        raise RuntimeError("MTMD media batch encoding failed")
                    width = self._bound_model.n_embd_inp()
                    for index, chunk in pending:
                        ptr = native.mtmd_batch_get_output_embd(batch, chunk)
                        if not ptr:
                            raise RuntimeError("MTMD returned no projected features")
                        count = native.mtmd_input_chunk_get_n_tokens(chunk)
                        features = np.ctypeslib.as_array(ptr, shape=(count * width,)).reshape(count, width).copy()
                        features.setflags(write=False)
                        kind, positions, n_pos, non_causal = result[index]
                        result[index] = MTMDEncodedChunk(kind, (), features, positions, n_pos, non_causal)
                    pending.clear()
                    cleanup.pop_all().close()
                    batch = None

                for index, chunk in enumerate(chunks):
                    kind = native.mtmd_input_chunk_get_type(chunk)
                    count = native.mtmd_input_chunk_get_n_tokens(chunk)
                    n_pos = native.mtmd_input_chunk_get_n_pos(chunk)
                    non_causal = native.mtmd_decode_use_non_causal(self.mtmd_ctx, chunk)
                    positions = tuple(range(position, position + count))
                    # Native batch_ext token entries take one scalar position,
                    # including M-RoPE models; only media entries carry axes.
                    if mrope and not self._is_text_chunk(kind):
                        if self._is_image_chunk(kind):
                            image = native.mtmd_input_chunk_get_tokens_image(chunk)
                            coords = [native.mtmd_image_tokens_get_decoder_pos(image, position, i)
                                      for i in range(count)]
                            positions = tuple((p.t, p.y, p.x, p.z) for p in coords)
                        else:
                            positions = tuple((p, p, p, p) for p in positions)
                    if self._is_text_chunk(kind):
                        length = ctypes.c_size_t()
                        tokens = native.mtmd_input_chunk_get_tokens_text(chunk, ctypes.byref(length))
                        result[index] = MTMDEncodedChunk(kind, tuple(tokens[:length.value]), None, positions, n_pos, non_causal)
                    else:
                        result[index] = (kind, positions, n_pos, non_causal)
                        if batch is None:
                            batch = native.mtmd_batch_init(self.mtmd_ctx)
                            if not batch:
                                raise MemoryError("Cannot allocate MTMD media batch")
                            cleanup.callback(native.mtmd_batch_free, batch)
                        status = native.mtmd_batch_add_chunk(batch, chunk)
                        if status in (2, 3) and pending:
                            flush()
                            batch = native.mtmd_batch_init(self.mtmd_ctx)
                            if not batch:
                                raise MemoryError("Cannot allocate MTMD media batch")
                            cleanup.callback(native.mtmd_batch_free, batch)
                            status = native.mtmd_batch_add_chunk(batch, chunk)
                        if status != 0:
                            raise RuntimeError(f"MTMD media batch insertion failed: {status}")
                        pending.append((index, chunk))
                    position += n_pos
                flush()
            return tuple(result[i] for i in range(len(chunks)))

    def _create_bitmap_from_bytes(self, media_bytes: bytes, video_no_soundtrack: Optional[bool] = None,
                                  *, video_no_pixel_aspect: Optional[bool] = None,
                                  audio_resample_sinc: Optional[bool] = None):
        """
        Constructs an mtmd_bitmap structure from a raw byte buffer containing media data.

        Supported formats:
          - Images: JPEG, PNG, GIF, BMP, TGA and binary PPM/PGM via Wuffs. WebP uses the video decoder.
          - Audio (via miniaudio): WAV, MP3, FLAC up to one hour per clip.
          - Video: uses a custom decoder, or MTMD_VIDEO with ffmpeg/ffprobe.

        Note:
          - Media types (Image vs. Audio) are auto-detected by the C++ backend using magic bytes.
          - The underlying C++ helper function is thread-safe, making it suitable for concurrent preprocessing.

        Args:
            media_bytes (bytes): The raw byte content of the media file.

        Returns:
            bitmap: mtmd_bitmap *
            video_ctx: mtmd_helper_video * or NULL
        """
        if self.mtmd_ctx is None:
            raise ValueError(f"{self.log_prefix}(_create_bitmap_from_bytes): mtmd context not initialized.")

        if not media_bytes:
            raise ValueError(f"{self.log_prefix}(_create_bitmap_from_bytes): empty media bytes.")

        buf = (ctypes.c_uint8 * len(media_bytes)).from_buffer_copy(media_bytes)

        options = self._mtmd_helper_init_opt
        if any(v is not None for v in (video_no_soundtrack, video_no_pixel_aspect, audio_resample_sinc)):
            # Keep the handler's decoder and defaults intact across requests.
            options = type(options).from_buffer_copy(options)
            if video_no_soundtrack is not None:
                options.video_params.no_soundtrack = video_no_soundtrack
            if video_no_pixel_aspect is not None:
                options.video_params.no_pixel_aspect = video_no_pixel_aspect
            if audio_resample_sinc is not None:
                options.audio_resample_sinc = audio_resample_sinc
        wrapper = self._mtmd_cpp.mtmd_helper_bitmap_init_from_buf(
            self.mtmd_ctx,
            buf,
            len(media_bytes),
            False,
            options,
        )

        if not wrapper.bitmap:
            if wrapper.video_ctx:
                self._mtmd_cpp.mtmd_helper_video_free(wrapper.video_ctx)

            message = (
                f"{self.log_prefix}(_create_bitmap_from_bytes): Failed to load media from bytes "
                "(unsupported media format, corrupted data, or missing helper support)."
            )
            # A null bitmap carries no failure reason. Only suggest the limit
            # for recognized audio, including TTS speaker references.
            try:
                audio_format = self.detect_audio_format(media_bytes)
            except ValueError:
                audio_format = None
            if audio_format:
                message += (
                    f" Check the {audio_format.upper()} clip duration. The MTMD helper accepts "
                    f"up to {_MTMD_MAX_AUDIO_SECONDS} seconds (1 hour) per audio clip."
                )
            elif self.is_support_vision or self.is_support_video:
                message += (
                    " Check the source dimensions. The MTMD helper accepts at most "
                    f"{_MTMD_MAX_IMAGE_PIXELS:,} pixels per image or video frame."
                )
                if self.is_support_vision:
                    message += " For images, try JPEG, PNG, GIF, BMP, TGA or binary PPM/PGM. WebP requires a video decoder."
            raise ValueError(message)

        return wrapper.bitmap, wrapper.video_ctx

    def _is_text_chunk(self, chunk_type: int) -> bool:
        """Return True if `chunk_type` is the MTMD text chunk type enum value."""
        return (
            chunk_type
            == self._mtmd_cpp.mtmd_input_chunk_type.MTMD_INPUT_CHUNK_TYPE_TEXT
        )

    def _is_image_chunk(self, chunk_type: int) -> bool:
        """Return True if `chunk_type` is the MTMD image chunk type enum value."""
        return (
            chunk_type
            == self._mtmd_cpp.mtmd_input_chunk_type.MTMD_INPUT_CHUNK_TYPE_IMAGE
        )

    def _is_audio_chunk(self, chunk_type: int) -> bool:
        """Return True if `chunk_type` is the MTMD audio chunk type enum value."""
        return (
            chunk_type
            == self._mtmd_cpp.mtmd_input_chunk_type.MTMD_INPUT_CHUNK_TYPE_AUDIO
        )

    def _free_mtmd_resources(self, chunks=None, bitmaps=None, videos=None):
        """Release all owned resources, even if an individual free raises."""
        with ExitStack() as cleanup:
            # Callbacks run in reverse order: chunks, bitmaps, then videos.
            for resources, free in (
                (videos, self._mtmd_cpp.mtmd_helper_video_free),
                (bitmaps, self._mtmd_cpp.mtmd_bitmap_free),
            ):
                if resources:
                    for resource in reversed(resources):
                        cleanup.callback(free, resource)
                    # Transfer ownership before freeing so outer cleanup cannot retry these pointers.
                    resources.clear()
            if chunks is not None:
                cleanup.callback(self._mtmd_cpp.mtmd_input_chunks_free, chunks)

    def load_media(self, media_url: str, media_type: str) -> bytes:
        """
        Unified dispatcher for loading media payloads.
        Routes the URL/URI to the specific image, audio, or video processor based on the media_type.
        """
        if media_type == "image":
            return self._load_image(media_url)

        elif media_type == "audio":
            audio_bytes = self._load_bytes(media_url, timeout=15, kind="audio")
            try:
                self.detect_audio_format(audio_bytes)
            except ValueError as e:
                raise ValueError(f"{self.log_prefix}(load_media): {e}")
            return audio_bytes

        elif media_type == "video":
            return self._load_bytes(media_url, timeout=30, kind="video")

        else:
            raise ValueError(f"{self.log_prefix}(load_media): Unknown media type '{media_type}'")

    @staticmethod
    def detect_audio_format(audio_bytes: bytes) -> str:
        """
        Pure utility function: Detects the audio format from magic bytes.
        Strictly translated from llama.cpp's `is_audio_file` to ensure 100% compatibility
        and avoid false positives (e.g., AVI files disguised as RIFF).
        """
        length = len(audio_bytes)

        if length < 12:
            raise ValueError("Audio data is corrupted or too small (less than 12 bytes).")

        # RIFF & WAVE magic bytes verification
        is_wav = audio_bytes.startswith(b"RIFF") and audio_bytes[8:12] == b"WAVE"

        # ID3 metadata or MPEG sync word verification
        is_mp3 = length >= 3 and (
            audio_bytes.startswith(b"ID3") or
            (audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0)
        )

        # FLAC magic bytes verification
        is_flac = audio_bytes.startswith(b"fLaC")

        if is_wav:
            return "wav"
        elif is_mp3:
            return "mp3"
        elif is_flac:
            return "flac"
        else:
            raise ValueError(
                "Unsupported audio format detected via magic bytes. "
                "The underlying C++ miniaudio backend ONLY supports WAV, MP3, and FLAC."
            )

    DEFAULT_HTTP_HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/152.0.0.0 Safari/537.36"
        ),
    }

    @classmethod
    def _load_bytes(cls, media_url: str, timeout: int = 15, kind: str = "media") -> bytes:
        """
        Load raw bytes from a data URI, local file path, or remote HTTP/HTTPS URL.
        """
        media_bytes = b""

        # 1. Handle data URI
        if media_url.strip().startswith("data:"):
            comma_pos = media_url.find(",")
            if comma_pos == -1:
                raise ValueError("Invalid data URI: missing comma separator")

            base64_data = media_url[comma_pos + 1:]
            media_bytes = base64.b64decode(base64_data)

        # 2. Handle local file path
        elif os.path.exists(media_url):
            with open(media_url, "rb") as f:
                media_bytes = f.read()

        # 3. Handle remote URL via HTTP/HTTPS
        else:
            req = urllib.request.Request(
                media_url,
                headers=cls.DEFAULT_HTTP_HEADERS,
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as f:
                    media_bytes = f.read()
            except (URLError, HTTPError) as e:
                raise ConnectionError(f"Failed to download {kind} from {media_url}: {e}")

        if not media_bytes:
            raise ValueError(f"Empty {kind} data received")

        return media_bytes

    @classmethod
    def _load_image(cls, image_url: str) -> bytes:
        """
        Load an image from either a URL or a data URI and return it as JPEG bytes.

        Supports:
        - Remote images via HTTP/HTTPS (with proper User-Agent)
        - Data URIs (base64-encoded, e.g., data:image/png;base64,...)
        - Images with alpha channel (PNG, WebP, etc.) → automatically composites on white/black background
        - Any format that Pillow can open. See: https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html

        Returns:
            JPEG-encoded bytes (quality=95) in RGB mode, suitable for most vision models.
        """
        # 1. Load image bytes from image_url
        image_bytes = cls._load_bytes(
            image_url,
            timeout=15,
            kind="image",
        )

        # 2. Check if image_bytes is empty.
        if not image_bytes:
            raise ValueError("Empty image data received")

        # 3. Open image with Pillow
        try:
            from PIL import Image, ImageStat
        except ImportError:
            raise ImportError("Pillow is required for image processing. Install with: pip install pillow")

        import io
        image = Image.open(io.BytesIO(image_bytes))
        # Check the header before Pillow expands pixels for compositing or JPEG encoding.
        width, height = image.size
        if width * height > _MTMD_MAX_IMAGE_PIXELS:
            image.close()
            raise ValueError(
                f"Image dimensions {width} x {height} exceed the MTMD limit of "
                f"{_MTMD_MAX_IMAGE_PIXELS:,} pixels. Resize the source image."
            )

        # 4. Handle transparency (RGBA, LA, P with transparency, etc.)
        if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
            # Use alpha channel as mask
            if image.mode == "P":
                image = image.convert("RGBA")

            alpha = image.split()[-1]  # Last channel is alpha
            # Compute average brightness of visible (non-transparent) pixels
            stat = ImageStat.Stat(image.convert("L"), mask=alpha)

            # Choose background: white for dark content, black for bright content
            bg_color = (255, 255, 255)  # white
            if stat.count[0] > 0 and stat.mean[0] > 127:
                bg_color = (0, 0, 0)  # black

            background = Image.new("RGB", image.size, bg_color)
            background.paste(image, mask=alpha)
            image = background

        # 5. Ensure RGB mode for formats like CMYK, palette, etc.
        elif image.mode != "RGB":
            image = image.convert("RGB")

        # 6. Save as high-quality JPEG, suitable for most vision models.
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=95, optimize=True, progressive=True)
        return output.getvalue()

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        filename: Optional[str],
        local_dir: Optional[Union[str, os.PathLike[str]]] = None,
        local_dir_use_symlinks: Union[bool, Literal["auto"]] = "auto",
        cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
        **kwargs: Any,
    ) -> Self:
        """Create a handler from a matching projector file on the Hugging Face Hub."""
        import fnmatch
        from pathlib import Path

        try:
            from huggingface_hub import hf_hub_download, HfFileSystem  # type: ignore
            from huggingface_hub.utils import validate_repo_id  # type: ignore
        except ImportError:
            raise ImportError(
                "Llama.from_pretrained requires the huggingface_hub package. "
                "You can install it with `pip install --upgrade huggingface_hub`."
            )

        validate_repo_id(repo_id)

        hffs = HfFileSystem()

        files = [
            file["name"] if isinstance(file, dict) else file
            for file in hffs.ls(repo_id)  # type: ignore
        ]

        # split each file into repo_id, subfolder, filename
        file_list: List[str] = []
        for file in files:
            rel_path = Path(file).relative_to(repo_id)
            file_list.append(str(rel_path))

        matching_files = [file for file in file_list if fnmatch.fnmatch(file, filename)]  # type: ignore

        if len(matching_files) == 0:
            raise ValueError(
                f"No file found in {repo_id} that match {filename}\n\n"
                f"Available Files:\n{json.dumps(file_list)}"
            )

        if len(matching_files) > 1:
            raise ValueError(
                f"Multiple files found in {repo_id} matching {filename}\n\n"
                f"Available Files:\n{json.dumps(files)}"
            )

        (matching_file,) = matching_files

        subfolder = str(Path(matching_file).parent)
        filename = Path(matching_file).name

        # download the file
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            subfolder=subfolder,
            local_dir=cast(Union[str, Path, None], local_dir),
            local_dir_use_symlinks=local_dir_use_symlinks,
            cache_dir=cast(Union[str, Path, None], cache_dir),
        )

        if local_dir is None:
            model_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                subfolder=subfolder,
                local_dir=local_dir,
                local_dir_use_symlinks=local_dir_use_symlinks,
                cache_dir=cast(Union[str, Path, None], cache_dir),
                local_files_only=True,
            )
        else:
            model_path = os.path.join(local_dir, filename)

        return cls(
            mmproj_path=model_path,
            **kwargs,
        )



class MTMDEmbeddingHandler(MTMDBaseHandler):
    """Pool text/image/audio without chat templates or generation state.

    Preserves the model's attention mode and requires MEAN, CLS or LAST pooling.
    The whole input must fit one decoder microbatch; media encoding batches are
    separate. Chunk-local bidirectional attention in a causal model is unsupported.
    """

    def embed(self, model: llama_core.Llama, prompt: Optional[str] = None,
              media: Sequence[bytes] = (), *, parts: Optional[Sequence[Union[str, bytes]]] = None,
              normalize: Union[bool, int] = 2, return_count: bool = False):
        """Return a pooled vector, optionally with token count.

        prompt (str): Text with one native marker per image/audio in media (bytes).
        parts (sequence[str/bytes]): Ordered input instead of prompt/media.
        normalize (bool/int): llama.cpp normalization mode, default L2 (2).
        return_count (bool): Include the total text and media token count.
        The projector initializes lazily; unavailable backends or unsupported
        models/media raise before encoding or decoding.
        """
        from ._internals import LlamaBatchExt
        from ._utils import normalize_embedding

        if getattr(self, "_closed", True):
            raise RuntimeError("MTMD embedding handler is not initialized or has been closed")
        with self._mtmd_lock:
            ctx = getattr(model, "_ctx", None)
            if ctx is None or not ctx.ctx:
                raise RuntimeError("Llama model is not initialized or has been closed")
            params = getattr(model, "context_params", None)
            if (params is None or not params.embeddings
                    or ctx.pooling_type() not in (llama_cpp_lib.LLAMA_POOLING_TYPE_MEAN,
                                                 llama_cpp_lib.LLAMA_POOLING_TYPE_CLS,
                                                 llama_cpp_lib.LLAMA_POOLING_TYPE_LAST)):
                raise ValueError("Use an embedding model with MEAN, CLS or LAST pooling")
            if not isinstance(normalize, int):
                raise TypeError("normalize must be a bool or int")
            # Native symbols are checked when importing MTMD; initialization checks binding.
            self._init_mtmd_context(model)
            if not (self.is_support_vision or self.is_support_audio):
                raise ValueError("MTMD projector does not support image or audio embeddings")
            with self.tokenize(model, prompt, media, parts=parts) as request:
                limit = min(model.n_ctx_seq(), model._ctx.n_batch(), model._ctx.n_ubatch())
                if not 0 < request.n_tokens <= limit or request.n_pos > model.n_ctx_seq():
                    raise ValueError(f"Full multimodal input ({request.n_tokens} tokens) must fit one microbatch ({limit})")
                model.reset()
                try:
                    # No native getter exists for this mutable mode; ensure output is enabled.
                    model._ctx.set_embeddings(True)
                    encoded = request.encode()
                    if ctx.get_causal_attn() and any(
                        chunk.embeddings is not None and chunk.use_non_causal
                        for chunk in encoded
                    ):
                        # The native media helper switches attention per chunk.
                        # Splitting this decode would change pooled MEAN/CLS
                        # semantics; disabling causal attention globally would
                        # also change the text model's semantics.
                        raise NotImplementedError(
                            "Pooled multimodal embeddings do not support media requiring "
                            "chunk-local non-causal attention in a causal model"
                        )
                    with LlamaBatchExt(context=model._ctx) as batch:
                        for chunk in encoded:
                            if chunk.embeddings is None:
                                batch.add_tokens(chunk.tokens, positions=chunk.positions,
                                                 outputs=[True] * len(chunk.tokens))
                            else:
                                batch.add_embeddings(chunk.embeddings, positions=chunk.positions,
                                                     outputs=[True] * len(chunk.embeddings))
                        if model._ctx.decode(batch) != 0:
                            raise RuntimeError("Multimodal embedding decode failed")
                        ptr = model._ctx.get_embeddings_seq(0)
                        if not ptr:
                            raise RuntimeError("Model returned no pooled embedding")
                        vector = np.ctypeslib.as_array(ptr, shape=(model.n_embd_out(),)).copy()
                        if not np.isfinite(vector).all():
                            raise RuntimeError("Model returned a non-finite embedding")
                        values = normalize_embedding(vector.tolist(), normalize)
                        return (values, request.n_tokens) if return_count else values
                finally:
                    model.reset()


@dataclass(frozen=True)
class GeneratedAudio:
    """Owned audio; n_samples is per channel, raw PCM is interleaved native float32."""

    data: bytes
    sample_rate: int
    n_samples: int
    format: Literal["wav", "pcm_f32"]
    finish_reason: Literal["stop", "length"]
    channels: int = 1

    @property
    def duration(self) -> float:
        """Return the duration of the generated audio in seconds."""
        return self.n_samples / self.sample_rate

    def save(self, path: Union[str, os.PathLike[str]]) -> None:
        """Write the existing bytes without converting the audio format."""
        with open(path, "wb") as output:
            output.write(self.data)


class _TTSTemplateEnvironment(ImmutableSandboxedEnvironment):
    def is_safe_attribute(self, obj, attr, value):
        """Allow list.append in TTS templates and apply sandbox rules to other attributes."""
        # Kokoro appends candidate pronunciations to lists created by its template.
        if type(obj) is list and attr == "append":
            return True
        return super().is_safe_attribute(obj, attr, value)


class MTMDAudioGenerator(MTMDBaseHandler):
    """Non-streaming audio generation using the vendor helper.

    Use a dedicated Llama with embeddings=True and pooling_type=NONE. Requests
    clear its KV and Python token state. Do not use or close that Llama from
    another thread during synthesis. Close this generator before the Llama.

    flash_attn controls mmproj attention independently of the Llama backbone:
    None selects AUTO (default), True enables it, and False disables it.
    """

    def __init__(self, *args, flash_attn: Optional[bool] = None, **kwargs):
        """Prepare the projector and request lock for speech synthesis."""
        self._request_lock = threading.Lock()
        self._audio_ctx = None
        super().__init__(*args, flash_attn=flash_attn, **kwargs)

    def __enter__(self) -> Self:
        """Return the open generator for a managed synthesis session."""
        if self._closed:
            raise RuntimeError("Audio generator is closed")
        return self

    def close(self) -> None:
        """Release synthesis resources when the generator is idle."""
        lock = getattr(self, "_request_lock", None)
        if lock is None:
            super().close()
            return
        if not lock.acquire(blocking=False):
            raise RuntimeError("Cannot close audio generator during synthesis")
        try:
            super().close()
        finally:
            if getattr(self, "_closed", False):
                self._audio_ctx = None
            lock.release()

    def _create_audio_sampler(self, llama, *, seed, temperature, top_k, top_p, min_p, repeat_penalty):
        """Build the backbone token sampler for the current speech request."""
        from ._internals import LlamaSamplingContext, LlamaSamplingParams

        return LlamaSamplingContext(
            params=LlamaSamplingParams(
                seed=seed, temp=temperature, top_k=top_k, top_p=top_p,
                min_p=min_p, penalty_repeat=repeat_penalty,
                penalty_last_n=llama.n_ctx_seq(),
            ),
            model=llama._model,
        )

    def _tts_g2p(self, word: str) -> Optional[str]:
        """Look up an unknown word with the projector, as in llama-tts."""
        if not isinstance(word, str) or "\x00" in word:
            raise ValueError("tts_g2p expects a string without NUL characters")
        buf = ctypes.create_string_buffer(512)
        size = self._mtmd_cpp.mtmd_gen_audio_g2p(self.mtmd_ctx, word.encode("utf-8"), buf, len(buf))
        return buf.value.decode("utf-8") if size > 0 else None

    def _render_tts_prompt(self, llama, text, language, voice, *, template_optional=False):
        """Render the model's named TTS template, including native-compatible normalization."""
        from ._utils import make_tts_dict, tts_norm_scan, tts_norm_sub

        if not hasattr(self, "_tts_template"):
            source = llama._model.model_chat_template(b"tts")
            if not source:
                if template_optional:
                    return text
                raise ValueError("This audio model requires a named 'tts' template in the backbone GGUF")
            # Model dictionaries contain string keys and JSON values; match native skip rules.
            model, lib = llama._model.model, llama_cpp_lib
            dictionaries = {}
            for index in range(lib.llama_model_meta_arr_n(model, b"tokenizer.tts_dicts")):
                name = lib.llama_model_meta_arr_str(model, b"tokenizer.tts_dicts", index)
                if name is None:
                    continue
                prefix = b"tokenizer.tts_dict." + name
                count = lib.llama_model_meta_arr_n(model, prefix + b".keys")
                if count < 0 or lib.llama_model_meta_arr_n(model, prefix + b".values") != count:
                    continue
                arrays = [[lib.llama_model_meta_arr_str(model, prefix + suffix, i)
                           for i in range(count)] for suffix in (b".keys", b".values")]
                if any(value is None for values in arrays for value in values):
                    continue
                dictionaries[name.decode("utf-8")] = {
                    label: [value.decode("utf-8") for value in values]
                    for label, values in zip(("keys", "values"), arrays)
                }
            environment = _TTSTemplateEnvironment(trim_blocks=True, lstrip_blocks=True)
            environment.globals.update(tts_norm_scan=tts_norm_scan, tts_norm_sub=tts_norm_sub,
                                       tts_dict=make_tts_dict(dictionaries),
                                       raise_exception=Jinja2ChatFormatter.raise_exception)
            self._tts_template = environment.from_string(source)
        prompt = self._tts_template.render(messages=[{"role": "user", "content": text}],
                                           language=language or "", voice=voice or "", tts_g2p=self._tts_g2p)
        if not prompt.strip() or "\x00" in prompt:
            raise ValueError("TTS template returned empty or invalid text")
        return prompt

    @staticmethod
    def _validate_audio(data: bytes, response_format: str, rate: int, samples: int, channels: int = 1) -> None:
        """Reject malformed buffers and clearly invalid signals, not low volume speech."""
        import numpy as np

        if rate <= 0 or channels <= 0:
            raise RuntimeError("TTS returned invalid sample rate or channel count")
        if samples <= 0:
            raise RuntimeError("TTS returned empty audio")
        if response_format == "wav":
            try:
                with wave.open(io.BytesIO(data), "rb") as wav:
                    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (channels, 2, rate, samples):
                        raise RuntimeError("TTS WAV metadata does not match the output metadata")
                    payload = wav.readframes(samples)
                if len(payload) != samples * channels * 2:
                    raise RuntimeError("TTS returned truncated WAV samples")
                signal = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
            except (wave.Error, EOFError) as exc:
                raise RuntimeError("TTS returned malformed WAV data") from exc
        else:
            if len(data) != samples * channels * 4:
                raise RuntimeError("TTS PCM byte length does not match the sample count")
            signal = np.frombuffer(data, dtype=np.float32)
        signal = signal.reshape(samples, channels)
        if not np.isfinite(signal).all():
            raise RuntimeError("TTS returned non-finite audio samples (NaN or infinity)")
        if np.max(np.abs(signal)) > 1.0:
            raise RuntimeError("TTS returned out-of-range PCM samples")
        if np.all(signal == signal[0]) or np.mean(np.abs(signal) >= 0.999) >= 0.99:
            raise RuntimeError(
                "TTS returned invalid audio: constant signal or >=99% full-scale clipping. "
                "Check the model files and native backend build."
            )

    @staticmethod
    def _check_audio_abort(llama: llama_core.Llama) -> None:
        """Raise InterruptedError when the caller cancels synthesis."""
        if llama._abort_event.is_set():
            raise InterruptedError("Speech synthesis aborted")

    def _check_audio_result(
        self, llama: llama_core.Llama, result: int, stage: str, *,
        inp: Optional[mtmd_cpp.mtmd_helper_gen_audio_inp] = None,
    ) -> None:
        """Translate cancellation and native TTS status codes into Python exceptions."""
        self._check_audio_abort(llama)
        if stage == "set_input" and result == 2:
            raise ValueError("TTS input is invalid for this model (code 2); check model-specific input and delivery settings")
        if result != 0:
            message = f"TTS {stage} failed (code {result})"
            # Qwen3-TTS uses the same status for language, speaker and setup errors.
            if result == 1 and inp is not None:
                message += ". Check the Qwen3-TTS native log."
                if inp.lang:
                    message += " Use a supported lowercase language code such as 'en' or 'zh'."
                if inp.speaker_ref:
                    message += " Check speaker_reference format and duration. Speaker encoding needs at least 5 mel frames."
            raise RuntimeError(message)

    def _decode_audio(self, llama: llama_core.Llama, n_batch: int, sampler, max_frames: int) -> Literal["stop", "length"]:
        """Evaluate the speech prompt and generate frames until the model stops or the limit is reached."""
        mtmd = self._mtmd_cpp
        while True:
            self._check_audio_abort(llama)
            remaining = mtmd.mtmd_helper_gen_audio_step_prompt(self._audio_ctx, n_batch)
            self._check_audio_abort(llama)
            if remaining < 0:
                raise RuntimeError(f"TTS step_prompt failed (code {remaining})")
            if remaining == 0:
                break
        hidden = llama_cpp_lib.llama_get_embeddings_ith(llama._ctx.ctx, -1)
        if not hidden:
            raise RuntimeError("TTS prompt returned no hidden state")

        for _ in range(max_frames):
            self._check_audio_abort(llama)
            token = llama_cpp_lib.LLAMA_TOKEN_NULL
            if sampler is not None:
                token = sampler.sample(llama._ctx, idx=-1)
                sampler.accept(token, accept_grammar=False)
            next_hidden = ctypes.POINTER(ctypes.c_float)()
            stop = ctypes.c_bool(False)
            self._check_audio_result(llama, mtmd.mtmd_helper_gen_audio_step_gen(
                self._audio_ctx, token, hidden, ctypes.byref(next_hidden), ctypes.byref(stop),
            ), "step_gen")
            if stop.value:
                return "stop"
            if not next_hidden:
                raise RuntimeError("TTS step_gen returned no hidden state without stopping")
            hidden = next_hidden

        return "length"

    def _get_audio_output(
        self, llama: llama_core.Llama, response_format: Literal["wav", "pcm_f32"],
        finish_reason: Literal["stop", "length"],
    ) -> GeneratedAudio:
        """Copy and validate the native audio buffer and return it with its metadata."""
        mtmd = self._mtmd_cpp
        rate, data, size, samples = ctypes.c_int32(), ctypes.c_char_p(), ctypes.c_size_t(), ctypes.c_int64()
        self._check_audio_result(llama, mtmd.mtmd_helper_gen_audio_get_output(
            self._audio_ctx, ctypes.byref(rate), ctypes.byref(data), ctypes.byref(size), ctypes.byref(samples),
        ), "get_output")
        if rate.value <= 0 or samples.value < 0 or (size.value and not data):
            raise RuntimeError("TTS returned invalid audio metadata or buffer")
        audio_data = ctypes.string_at(data, size.value) if size.value else b""
        channels = mtmd.mtmd_gen_audio_get_info(self.mtmd_ctx).n_channels
        self._validate_audio(audio_data, response_format, rate.value, samples.value, channels)
        return GeneratedAudio(
            data=audio_data,
            sample_rate=rate.value, n_samples=samples.value,
            format=response_format, finish_reason=finish_reason, channels=channels,
        )

    def create_speech(
        self,
        *,
        llama: llama_core.Llama,
        text: str,
        language: Optional[str] = None,
        speaker_reference: Optional[Union[str, os.PathLike[str], bytes]] = None,
        voice: Optional[str] = None,
        response_format: Literal["wav", "pcm_f32"] = "wav",
        max_frames: Optional[int] = 512,
        seed: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: int = 40,
        top_p: float = 0.95,
        min_p: float = 0.05,
        repeat_penalty: float = 1.05,
        speed: float = 1.0,
        loudness: float = 0.0,
        cfg_scale: float = 0.0,
        flow_steps: int = 0,
        speaker_ref_text: Optional[str] = None,
        raw_prompt: bool = False,
    ) -> GeneratedAudio:
        """Synthesize complete audio and return a Python-owned result.

        Set raw_prompt=True to skip TTS template rendering and pass text directly
        to the native helper, for example to supply Kokoro or tiny-voca phonemes.

        Qwen3-TTS uses the sampling options; top_k/top_p also reach its code
        predictor (top_k <= 0 selects the helper default for that stage).
        Pass speaker_ref_text with a Qwen reference clip for transcript-conditioned
        cloning. The helper falls back to the speaker embedding if codes are unavailable.
        Pocket TTS requires speaker_reference or a predefined voice and selects
        language from its weights. It uses temperature as the flow noise scale
        (0 disables noise) and ignores token sampling options except seed.
        Phonon uses predefined voices. Pass language="ja" for Japanese spacing
        on multilingual weights. Older GGUFs without a TTS template pass text through.
        temperature=None uses 0.8 for backbone sampling and the native model
        default for Pocket and VoxCPM2; an explicit value overrides the relevant stage.
        Soprano uses token sampling and a fixed English voice; omit language
        and speaker_reference, and allow at least two generated frames.
        Chatterbox uses token sampling and a reference or predefined voice.
        Its multilingual variant requires a CFG-enabled backbone,
        n_seq_max >= 2 and kv_unified=True; sequence capacity is not changed.
        Drama 3 samples inside the helper. Put speaker tags in text and omit
        language and voice. For cloning, pass speaker_reference and optionally
        speaker_ref_text with an mmproj that includes the reference encoder.
        Zonos3 supports voice/reference audio, native frame temperature, speed
        (> 0) and loudness (negative LUFS, or 0 for the model default). Its
        named TTS template normalizes text using language; other sampling
        options follow the native helper. Kokoro and tiny-voca also accept speed
        and predefined voices. Supply phonemes when the GGUF has no TTS template.
        VoxCPM2 generates 48 kHz mono audio with optional reference audio.
        It uses the language and any voice description from text. temperature
        scales flow noise, cfg_scale controls latent guidance, and flow_steps
        accepts 2–32 or 0 for the native default.
        YuE2 generates 48 kHz stereo songs from [Tags]/[Lyrics] text. voice
        selects full/melody/off planning; cfg_scale and flow_steps default to
        native settings. Use the model's training context and F16 KV; guided
        requests need a CFG-enabled backbone and two sequences with unified KV.
        References accept encoded audio bytes, local paths, URLs or data URIs.
        max_frames limits helper steps, not text tokens or seconds. None uses
        the native model limit; zero lets the pipeline stop at EOS or its own limits.
        Llama.abort() interrupts synthesis with InterruptedError.
        """
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("Audio generator is already synthesizing speech")
        try:
            if self._closed:
                raise RuntimeError("Audio generator is closed")
            if not isinstance(text, str) or not text.strip() or "\x00" in text:
                raise ValueError("text must be a non-empty string without NUL characters")
            if not isinstance(raw_prompt, bool):
                raise ValueError("raw_prompt must be a bool")
            if language is not None and (
                not isinstance(language, str) or not language.strip() or "\x00" in language
            ):
                raise ValueError("language must be a non-empty string without NUL characters")
            if voice is not None and (not isinstance(voice, str) or not voice.strip() or "\x00" in voice):
                raise ValueError("voice must be a non-empty string without NUL characters")
            if voice is not None and speaker_reference is not None:
                raise ValueError("voice and speaker_reference are mutually exclusive")
            if speaker_ref_text is not None:
                if not isinstance(speaker_ref_text, str) or not speaker_ref_text.strip() or "\x00" in speaker_ref_text:
                    raise ValueError("speaker_ref_text must be a non-empty string without NUL characters")
                if speaker_reference is None:
                    raise ValueError("speaker_ref_text requires speaker_reference")
            if response_format not in ("wav", "pcm_f32"):
                raise ValueError("response_format must be 'wav' or 'pcm_f32'")
            if max_frames is not None and (
                isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames <= 0
            ):
                raise ValueError("max_frames must be a positive integer or None")
            if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 0xFFFFFFFF):
                raise ValueError("seed must be a uint32 integer or None")
            if not isinstance(top_k, int) or isinstance(top_k, bool) or not -(2**31) <= top_k < 2**31:
                raise ValueError("top_k must be an int32 integer")
            if not all(math.isfinite(v) for v in (top_p, min_p, repeat_penalty)):
                raise ValueError("Sampling values must be finite")
            if temperature is not None and (
                not math.isfinite(temperature) or not 0 <= temperature <= 3.4028234663852886e38
            ):
                raise ValueError("temperature must be a finite nonnegative float32 value or None")
            if not 0 < top_p <= 1 or not 0 <= min_p <= 1 or repeat_penalty <= 0:
                raise ValueError("Invalid top_p, min_p or repeat_penalty")
            if (isinstance(speed, bool) or not isinstance(speed, (int, float)) or
                not math.isfinite(speed) or not 0 < speed <= 3.4028234663852886e38 or ctypes.c_float(speed).value == 0):
                raise ValueError("speed must be a finite positive float32 value")
            if (isinstance(loudness, bool) or not isinstance(loudness, (int, float)) or
                not math.isfinite(loudness) or not -3.4028234663852886e38 <= loudness <= 0):
                raise ValueError("loudness must be finite negative LUFS, or 0 for the model default")
            if (isinstance(cfg_scale, bool) or not isinstance(cfg_scale, (int, float)) or
                not math.isfinite(cfg_scale) or not 0 <= cfg_scale <= 3.4028234663852886e38 or
                (cfg_scale > 0 and ctypes.c_float(cfg_scale).value == 0)):
                raise ValueError("cfg_scale must be a finite nonnegative float32 value")
            if isinstance(flow_steps, bool) or not isinstance(flow_steps, int) or not 0 <= flow_steps <= 1024:
                raise ValueError("flow_steps must be an integer in [0, 1024]")
            if not getattr(llama._ctx, "ctx", None) or llama.context_params is None:
                raise RuntimeError("Llama is closed")
            if not llama.context_params.embeddings or llama._ctx.pooling_type() != llama_cpp_lib.LLAMA_POOLING_TYPE_NONE:
                raise ValueError("TTS requires Llama(embeddings=True, pooling_type=LLAMA_POOLING_TYPE_NONE)")
            n_batch = min(llama._ctx.n_batch(), self.batch_max_tokens)
            if n_batch <= 0:
                raise ValueError("TTS batch size must be positive")

            self._init_mtmd_context(llama)
            mtmd = self._mtmd_cpp
            info = mtmd.mtmd_gen_audio_get_info(self.mtmd_ctx)
            types = mtmd.mtmd_gen_audio_type
            is_qwen = info.type == types.MTMD_GEN_AUDIO_TYPE_QWEN3TTS
            is_pocket = info.type == types.MTMD_GEN_AUDIO_TYPE_POCKETTTS
            is_phonon = is_pocket and info.model_variant == b"phonon"
            is_soprano = info.type == types.MTMD_GEN_AUDIO_TYPE_SOPRANO
            is_chatterbox = info.type == types.MTMD_GEN_AUDIO_TYPE_CHATTERBOX
            is_drama = info.type == types.MTMD_GEN_AUDIO_TYPE_DRAMA3
            is_zonos = info.type == types.MTMD_GEN_AUDIO_TYPE_ZONOS3
            is_yue2 = info.type == types.MTMD_GEN_AUDIO_TYPE_YUE2
            is_voxcpm2 = info.type == types.MTMD_GEN_AUDIO_TYPE_VOXCPM2
            is_phoneme_model = info.type in (types.MTMD_GEN_AUDIO_TYPE_KOKORO, types.MTMD_GEN_AUDIO_TYPE_TINY_VOCA)
            if info.type not in (
                types.MTMD_GEN_AUDIO_TYPE_QWEN3TTS,
                types.MTMD_GEN_AUDIO_TYPE_POCKETTTS,
                types.MTMD_GEN_AUDIO_TYPE_SOPRANO,
                types.MTMD_GEN_AUDIO_TYPE_CHATTERBOX,
                types.MTMD_GEN_AUDIO_TYPE_DRAMA3,
                types.MTMD_GEN_AUDIO_TYPE_ZONOS3,
                types.MTMD_GEN_AUDIO_TYPE_YUE2,
                types.MTMD_GEN_AUDIO_TYPE_KOKORO,
                types.MTMD_GEN_AUDIO_TYPE_TINY_VOCA,
                types.MTMD_GEN_AUDIO_TYPE_VOXCPM2,
            ):
                raise ValueError("mmproj does not provide a supported TTS pipeline")
            if speaker_ref_text is not None and not (is_qwen or is_drama):
                raise ValueError("speaker_ref_text is supported only for Qwen3-TTS Base and Drama 3")
            if loudness != 0.0 and not is_zonos:
                raise ValueError("Non-default loudness requires Zonos3")
            if speed != 1.0 and not (is_zonos or is_phoneme_model):
                raise ValueError("Non-default speed requires Zonos3, Kokoro or tiny-voca")
            if is_phoneme_model and speaker_reference is not None:
                raise ValueError("Kokoro and tiny-voca use predefined voices; omit speaker_reference")
            if info.type == types.MTMD_GEN_AUDIO_TYPE_TINY_VOCA and not 0.25 <= ctypes.c_float(speed).value <= 4:
                raise ValueError("tiny-voca speed must be between 0.25 and 4")
            if not (is_yue2 or is_voxcpm2) and (cfg_scale != 0.0 or flow_steps != 0):
                raise ValueError("Non-default cfg_scale and flow_steps require YuE2 or VoxCPM2")
            if is_voxcpm2:
                if language is not None:
                    raise ValueError("VoxCPM2 determines language from text; omit language")
                if flow_steps and not 2 <= flow_steps <= 32:
                    raise ValueError("VoxCPM2 flow_steps must be between 2 and 32, or 0 for the default")
            if is_yue2:
                if speaker_reference is not None:
                    raise ValueError("YuE2 does not support speaker_reference")
                if language is not None:
                    raise ValueError("YuE2 determines language from lyrics; omit language")
                if voice is not None and voice.lower() not in ("full", "melody", "off"):
                    raise ValueError("YuE2 voice must be full, melody or off (score planning mode)")
                required = llama._model.n_ctx_train()
                if llama._ctx.n_ctx_seq() < required:
                    raise ValueError(f"YuE2 requires at least {required} context positions per sequence; use n_ctx=0, kv_unified=True")
                if any(value != GGMLType.GGML_TYPE_F16 for value in (llama.context_params.type_k, llama.context_params.type_v)):
                    raise ValueError("YuE2 requires an F16 KV cache for both type_k and type_v")
                guidance = ctypes.c_float(cfg_scale).value or (1.01 if voice is not None and voice.lower() == "off" else 1.0)
                if guidance != 1.0 and (
                    not llama._model.classifier_free_guidance() or
                    llama._ctx.n_seq_max() < 2 or not llama.context_params.kv_unified
                ):
                    raise ValueError("YuE2 guidance requires a CFG-enabled backbone and Llama(n_seq_max=2, kv_unified=True); use cfg_scale=1 to disable guidance")
            if is_drama:
                if language is not None:
                    raise ValueError("Drama 3 determines language from text; omit language")
                if voice is not None:
                    raise ValueError("Drama 3 uses speaker tags in text; omit voice")
            has_voice_presets = is_pocket or is_chatterbox or is_zonos or is_phoneme_model
            if voice is not None and not (has_voice_presets or is_yue2):
                raise ValueError("voice is supported only for models with predefined voices or YuE2 planning")
            if has_voice_presets and voice is None and speaker_reference is None and info.n_voices > 0:
                name = mtmd.mtmd_gen_audio_voice_name(self.mtmd_ctx, 0)
                if not name:
                    raise RuntimeError("TTS reports predefined voices but returned no default voice")
                voice = name.decode("utf-8")
            if is_pocket and speaker_reference is None and voice is None:
                raise ValueError("Pocket TTS requires speaker_reference or voice")
            if is_chatterbox:
                if voice is None and speaker_reference is None:
                    raise ValueError("Chatterbox requires speaker_reference or a predefined voice")
                # The multilingual helper pairs conditioned/unconditioned CFG sequences.
                multilingual = mtmd.mtmd_gen_audio_read_tensor(self.mtmd_ctx, b"a.gen.t3.text_pos_emb", None, 0) > 0
                if multilingual:
                    if not llama._model.classifier_free_guidance():
                        raise ValueError(
                            "Chatterbox multilingual requires a backbone GGUF with "
                            "<architecture>.classifier_free_guidance=true. Reconvert the "
                            "backbone with the current vendor Chatterbox converter and "
                            "use matching multilingual projector weights."
                        )
                    # Capacity is already physical: seq_id=0 pairs with n_seq_max // 2.
                    if llama._ctx.n_seq_max() < 2 or not llama.context_params.kv_unified:
                        raise ValueError("Chatterbox multilingual requires Llama(n_seq_max=2, kv_unified=True)")
            if is_phonon and speaker_reference is not None:
                raise ValueError("Phonon uses predefined voices; omit speaker_reference")
            if is_pocket and not is_phonon and language is not None:
                raise ValueError("Pocket TTS language is determined by its weights")
            if is_soprano:
                if speaker_reference is not None:
                    raise ValueError("Soprano uses a fixed voice and does not support speaker_reference")
                if language is not None:
                    raise ValueError("Soprano uses English text; omit language")
                if max_frames is not None and max_frames < 2:
                    raise ValueError("Soprano requires max_frames >= 2 for audio decoding")

            with self._mtmd_lock, ExitStack() as rollback, ExitStack() as cleanup:
                speaker = None
                if voice is not None and not is_yue2:
                    speaker = mtmd.mtmd_gen_audio_get_voice(self.mtmd_ctx, voice.encode("utf-8"))
                    if not speaker:
                        raise ValueError(f"Unknown predefined voice: {voice}")
                    cleanup.callback(mtmd.mtmd_bitmap_free, speaker)
                if speaker_reference is not None:
                    # Voice-reference support is distinct from general audio input.
                    supports_reference = (
                        self.capabilities.audio_gen_spk_ref
                        if self.capabilities is not None else self.is_support_audio
                    )
                    # Native capability reporting omits these supported reference encoders.
                    supports_reference = (
                        supports_reference or is_chatterbox or is_zonos
                        or ((is_voxcpm2 or is_drama) and self.is_support_audio)
                    )
                    if not supports_reference:
                        raise ValueError("mmproj does not support reference audio input")
                    payload = speaker_reference if isinstance(speaker_reference, bytes) else self.load_media(os.fspath(speaker_reference), "audio")
                    self.detect_audio_format(payload)
                    speaker, video = self._create_bitmap_from_bytes(payload)
                    cleanup.callback(self._free_mtmd_resources, bitmaps=[speaker], videos=[video] if video else [])
                    if video or not mtmd.mtmd_bitmap_is_audio(speaker):
                        raise ValueError("speaker_reference must contain audio")

                if self._audio_ctx is None:
                    # Bitmap cleanup runs before rollback. An active request still owns its projector.
                    if not self._active_requests:
                        rollback.callback(self._release_projector)
                    audio_ctx = mtmd.mtmd_helper_gen_audio_init(llama._ctx.ctx, self.mtmd_ctx)
                    if not audio_ctx:
                        raise RuntimeError("Failed to initialize TTS helper; check model support and context capacity")
                    self._audio_ctx = audio_ctx
                    self._exit_stack.callback(mtmd.mtmd_helper_gen_audio_free, audio_ctx)
                    rollback.pop_all()

                frame_limit = max_frames
                if frame_limit is None:
                    frame_limit = mtmd.mtmd_helper_gen_audio_max_frames(self._audio_ctx)
                    if frame_limit < 0:
                        raise RuntimeError("TTS returned an invalid model frame limit")
                    frame_limit = frame_limit or (2**31 - 1)
                actual_seed = llama_cpp_lib.LLAMA_DEFAULT_SEED if seed is None else seed
                sampler = None
                if is_qwen or is_soprano or is_chatterbox:
                    sampler = self._create_audio_sampler(
                        llama, seed=actual_seed, temperature=0.8 if temperature is None else temperature, top_k=top_k,
                        top_p=top_p, min_p=min_p, repeat_penalty=repeat_penalty,
                    )
                    cleanup.callback(sampler.close)

                llama._native_abort_flag.value = False
                llama._abort_event.clear()
                cleanup.callback(llama.reset)
                cleanup.callback(mtmd.mtmd_helper_gen_audio_reset, self._audio_ctx)
                llama.reset()
                template_optional = is_phonon or is_phoneme_model
                if not raw_prompt and (is_zonos or is_yue2 or template_optional):
                    text = self._render_tts_prompt(llama, text, language, voice, template_optional=template_optional)
                prompt = text.encode("utf-8")
                inp = mtmd.mtmd_helper_gen_audio_inp(
                    stream=False, seq_id=0, prompt=prompt, prompt_len=len(prompt), speaker_ref=speaker,
                    speaker_ref_text=speaker_ref_text.encode("utf-8") if speaker_ref_text is not None else None,
                    lang=language.encode("utf-8") if language is not None else None,
                    top_k=top_k, top_p=top_p, seed=actual_seed,
                    temp=-1.0 if temperature is None else temperature,
                    speed=speed, loudness=loudness, cfg_scale=cfg_scale, flow_steps=flow_steps,
                    out_type=(mtmd.mtmd_helper_gen_audio_outtype.MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV
                              if response_format == "wav" else mtmd.mtmd_helper_gen_audio_outtype.MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM),
                )
                status = mtmd.mtmd_helper_gen_audio_set_input(self._audio_ctx, ctypes.byref(inp))
                self._check_audio_result(llama, status, "set_input", inp=inp if is_qwen else None)
                finish_reason = self._decode_audio(llama, n_batch, sampler, frame_limit)
                return self._get_audio_output(llama, response_format, finish_reason)
        finally:
            self._request_lock.release()


_QWEN3_ASR_TEXT_SEPARATOR = "<asr_text>"
_QWEN3_ASR_LANGUAGE_PREFIX = "language "


def _split_qwen3_asr_chunks(
    chunks: Iterator[llama_types.ChatCompletionChunk],
) -> Iterator[llama_types.ChatCompletionChunk]:
    """Buffer the language header until its delimiter arrives or the text ends."""
    pending = []
    text = ""
    for chunk in chunks:
        choice = chunk["choices"][0]
        piece = choice["delta"].get("content")
        if not piece:
            if choice["finish_reason"] is not None:
                yield from pending
                yield chunk
                yield from chunks
                return
            if pending:
                pending.append(chunk)
            else:
                yield chunk
            continue

        pending.append(chunk)
        text += piece
        if _QWEN3_ASR_LANGUAGE_PREFIX.startswith(text):
            continue
        if not text.startswith(_QWEN3_ASR_LANGUAGE_PREFIX):
            yield from pending
            yield from chunks
            return

        separator = text.find(_QWEN3_ASR_TEXT_SEPARATOR)
        if separator < 0:
            continue
        transcript_start = separator + len(_QWEN3_ASR_TEXT_SEPARATOR)
        # Keep chunk metadata and log probabilities associated with their tokens.
        offset = 0
        for buffered in pending:
            delta = buffered["choices"][0]["delta"]
            content = delta.pop("content", None) or ""
            language = content[:max(0, separator - offset)]
            transcript = content[max(0, transcript_start - offset):]
            if language:
                delta["reasoning_content"] = language
            if transcript:
                delta["content"] = transcript
            offset += len(content)
            yield buffered
        yield from chunks
        return
    yield from pending


class MTMDChatHandler(MTMDBaseHandler):
    _uses_qwen3_asr_output = False
    DEFAULT_SYSTEM_MESSAGE: Optional[str] = (
"You are an exceptionally capable, precise, and helpful multimodal AI assistant that excels at deeply understanding and richly describing images, charts, diagrams, text in images, scenes, and any visual content, "
"while also answering every question accurately, clearly, and step-by-step when appropriate — always responding in the same language as the user's question, remaining polite, professional, and maximally helpful."
    )

    CHAT_FORMAT = (
        "{{ bos_token if bos_token is defined else '' }}"
        "{% for message in messages %}"
            "{% if message.role == 'system' %}"
                "{{ message.content }}"
            "{% elif message.role == 'user' %}"
                "USER: "
                "{% if message.content is string %}"
                    "{{ message.content }}"
                "{% elif message.content is iterable %}"
                    "{% for content in message.content %}"
                        "{% if content.type == 'image_url' %}"
                            "{{ content.image_url if content.image_url is string else content.image_url.url }}"
                        "{% elif content.type == 'audio_url' %}"
                            "{{ content.audio_url if content.audio_url is string else content.audio_url.url }}"
                        "{% elif content.type == 'input_audio' %}"
                            "{% if content.input_audio is string %}"
                                "{{ content.input_audio }}"
                            "{% else %}"
                                "data:audio/{{ content.input_audio.format }};base64,{{ content.input_audio.data }}"
                            "{% endif %}"
                        "{% elif content.type == 'video_url' %}"
                            "{{ content.video_url if content.video_url is string else content.video_url.url }}"
                        "{% elif content.type == 'video' %}"
                            "{{ content.video if content.video is string else content.video.url }}"
                        "{% elif content.type == 'text' %}"
                            "{{ content.text }}"
                        "{% endif %}"
                    "{% endfor %}"
                "{% endif %}"

            "{% elif message.role == 'assistant' and message.content is not none %}"
                "ASSISTANT: {{ message.content }}"
            "{% endif %}"
            "{{ \"\n\" }}"
        "{% endfor %}"

        "{% if eos_token is defined %}"
            "{{ eos_token }}"
        "{% endif %}"

        "{% if add_generation_prompt %}"
            "ASSISTANT: "
        "{% endif %}"
    )

    KNOWN_MEDIA_TAGS: List[str] = []

    def __init__(
        self,
        mmproj_path: Optional[str] = None,
        verbose: bool = True,
        use_gpu: bool = True,
        image_min_tokens: int = -1,
        image_max_tokens: int = -1,
        chat_template_override: Optional[str] = None,
        batch_max_tokens: int = 1024,
        extra_template_arguments: Optional[Dict[str, Any]] = None,
        mtmd_helper_init_opt: Optional[Any] = None,
        video_fps_target: Optional[float] = None,
        video_ffmpeg_bin_dir: Optional[Union[str, os.PathLike[str]]] = None,
        video_timestamp_interval_ms: Optional[int] = None,
        video_no_soundtrack: Optional[bool] = None,
        **kwargs
    ):
        """Configure the chat template and initialize media cache identities."""

        super().__init__(
            mmproj_path=mmproj_path,
            verbose=verbose,
            use_gpu=use_gpu,
            image_min_tokens=image_min_tokens,
            image_max_tokens=image_max_tokens,
            batch_max_tokens=batch_max_tokens,
            mtmd_helper_init_opt=mtmd_helper_init_opt,
            video_fps_target=video_fps_target,
            video_ffmpeg_bin_dir=video_ffmpeg_bin_dir,
            video_timestamp_interval_ms=video_timestamp_interval_ms,
            video_no_soundtrack=video_no_soundtrack,
            **kwargs,
        )

        if extra_template_arguments is not None and not isinstance(extra_template_arguments, dict):
            raise TypeError(
                f"{self.log_prefix}(__init__): `extra_template_arguments` must be a dict."
            )

        # Preserve subclass attributes
        if not hasattr(self, "chat_format"):
            self.chat_format = None

        self.chat_format_override = chat_template_override
        self.extra_template_arguments: dict[str, Any] = dict(extra_template_arguments or {})

        self.chat_template = None
        self._chat_format_parser_tags = []
        self._template_initialized = False
        # Keep media identity mappings across requests for input_ids prefix matching;
        # these store bookkeeping only, not embeddings or KV state, and clear on close().
        # Serialized full chunk identity -> stable negative int32 placeholder token.
        self._media_cache_ids: Dict[bytes, int] = {}
        # Reverse lookup detects hash collisions before assigning a token to a new identity.
        self._media_cache_keys: Dict[int, bytes] = {}

        # Pre-compile Jinja template
        if self.chat_format is None:
            if self.chat_format_override is not None:
                self.chat_format = self.chat_format_override
            else:
                self.chat_format = self.CHAT_FORMAT

        self._change_chat_template(self.chat_format)

    def _change_chat_template(self, new_template: str):
        """Compile the Jinja template with the chat helper functions."""
        environment = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=[Jinja2ChatFormatter.IgnoreGenerationTags, "jinja2.ext.loopcontrols"],
        )
        environment.filters["tojson"] = Jinja2ChatFormatter.tojson
        environment.globals["raise_exception"] = Jinja2ChatFormatter.raise_exception
        environment.globals["strftime_now"] = Jinja2ChatFormatter.strftime_now
        self.chat_template = environment.from_string(new_template)

    def _open_mtmd_context(self, llama_model: llama_core.Llama):
        """Open the projector and store the model's BOS and EOS text for template rendering."""
        # Default detokenization hides control tokens; templates need their actual text.
        bos, eos = llama_model.token_bos(), llama_model.token_eos()
        bos_text = llama_model._model.token_get_text(bos) if bos != -1 else ""
        eos_text = llama_model._model.token_get_text(eos) if eos != -1 else ""

        super()._open_mtmd_context(llama_model)
        self.mtmd_bos_token, self.mtmd_eos_token = bos_text, eos_text

    def close(self) -> None:
        """Clear chat template and cache state and release shared MTMD resources."""
        self.chat_format = None
        self.chat_template = None
        self.chat_template_override = None
        self._template_initialized = False
        self._chat_format_parser_tags = []
        self._media_cache_ids.clear()
        self._media_cache_keys.clear()
        super().close()

    def _get_media_url(
        self,
        content: Dict[str, Any],
        keys: Tuple[str, ...],
        media_type: str,
    ) -> str:
        """Read a URL or inline payload from the first matching key in priority order."""
        value = None
        for key in keys:
            if key in content:
                value = content[key]
                break

        # String payloads may already be URLs, local paths, or data URIs.
        if isinstance(value, str):
            return value

        if isinstance(value, dict):
            # Common OpenAI-style shape:
            # {"image_url": {"url": "..."}}
            if "url" in value:
                return value["url"]

            # Forward-compatible inline media shape:
            # {"audio": {"data": "...", "format": "wav"}}
            #
            # Convert it to a data URI so downstream media loading does not need
            # separate branches for raw base64 payloads.
            if "data" in value and "format" in value:
                media_format = value.get("format", "")
                media_data = value.get("data", "")
                if media_format and media_data:
                    return f"data:{media_type}/{media_format};base64,{media_data}"

        return ""

    def _media_kind(self, part: dict) -> Optional[str]:
        """Recognize typed and key-only media parts, rejecting ambiguous inputs."""
        part_type = part.get("type")
        found = None
        for kind, keys in (
            ("image", ("image", "image_url")),
            ("audio", ("audio", "audio_url", "input_audio")),
            ("video", ("video", "video_url")),
        ):
            if part_type in keys or any(key in part for key in keys):
                if found is not None:
                    raise ValueError(f"{self.log_prefix}: content item contains multiple media types; "
                                     "each content item must contain only one of image, audio, or video.")
                found = kind
        return found

    def _media_item(self, part: dict, kind: str) -> Dict[str, str]:
        """Validate projector support and extract the URL or inline data for one media part."""
        if kind == "image" and not self.is_support_vision:
            raise ValueError(f"{self.log_prefix}: This mmproj model instance does not support image inputs.")
        if kind == "audio" and not self.is_support_audio:
            raise ValueError(f"{self.log_prefix}: This mmproj model instance does not support audio inputs.")
        if kind == "video" and not self.is_support_video:
            raise ValueError(f"{self.log_prefix}: This libmtmd build does not support video inputs.")

        if kind == "audio" and (part.get("type") == "input_audio" or "input_audio" in part):
            audio = part.get("input_audio")
            if isinstance(audio, dict) and "data" in audio:
                if audio.get("format") not in ("wav", "mp3"):
                    raise ValueError(f"{self.log_prefix}: input_audio.format must be either 'wav' or 'mp3'")
                url = f"data:audio/{audio['format']};base64,{audio['data']}"
            else:
                url = audio if isinstance(audio, str) else ""
        else:
            url = self._get_media_url(part, (kind, kind + "_url"), kind)
        if not url:
            raise ValueError(f"{self.log_prefix}: missing {kind} url/data.")
        return {"type": kind, "url": url}

    # ASR string templates need the source parts even when a subclass rewrites the returned URLs.
    _media_part_sources: ContextVar = ContextVar("mtmd_media_part_sources", default=None)

    def _get_media_items(
        self, messages: List[llama_types.ChatCompletionRequestMessage],
    ) -> List[Dict[str, Any]]:
        """Collect media in prompt order. Preserve _mtmd_source when copying ASR descriptors."""
        media_items = []
        capture = self._media_part_sources.get()
        sources = capture[2] if capture and capture[0] is self else None
        original_slots = None
        if sources is not None and messages is not capture[1]:
            # An override may pass a filtered list to super(). Locate reused parts by identity.
            original_slots = {}
            for index, message in enumerate(capture[1]):
                content = message.get("content")
                if isinstance(content, list):
                    for offset, part in enumerate(content):
                        key = id(part)
                        original_slots[key] = (index, offset) if key not in original_slots else None
        for index, message in enumerate(messages):
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for offset, part in enumerate(content):
                if not isinstance(part, dict):
                    continue
                kind = self._media_kind(part)
                item = self._media_item(part, kind) if kind else None
                if item is not None:
                    if sources is not None:
                        position = (index, offset) if original_slots is None else original_slots.get(id(part))
                        if position is not None:
                            sources[position] = item
                            item = {**item, "_mtmd_source": position}
                    media_items.append(item)
                elif self.verbose and "text" not in part and part.get("type") != "text":
                    print(f"{self.log_prefix}: ignored unknown content type '{part.get('type', '')}'.",
                          file=sys.stderr)
        return media_items

    def _prepare_media_messages(self, messages, *, llama=None, flatten=False):
        """Collect media through the subclass hook and prepare string content when needed."""
        if not flatten:
            return messages, self._get_media_items(messages)

        sources = {}
        token = self._media_part_sources.set((self, messages, sources))
        try:
            media_items = self._get_media_items(messages)
        finally:
            self._media_part_sources.reset(token)

        # Keep source positions across URL rewrites, including copies made by overrides.
        positions = set()
        untracked = []
        payloads = []
        for item in media_items:
            if "_mtmd_source" in item:
                item = item.copy()
                position = item.pop("_mtmd_source")
                if (not isinstance(position, tuple) or len(position) != 2
                        or not all(type(i) is int for i in position) or position in positions):
                    raise ValueError("Each _mtmd_source must be a unique (message_index, part_index) pair.")
                positions.add(position)
            else:
                untracked.append(item)
            payloads.append(item)

        prepared = list(messages)
        string_parts = {}
        known_slots = []
        custom_slots = []
        for index, message in enumerate(messages):
            content = message.get("content")
            if not isinstance(content, list):
                continue
            pieces = []
            for offset, part in enumerate(content):
                if not isinstance(part, dict):
                    continue
                position = (index, offset)
                if position in positions:
                    positions.remove(position)
                    pieces.append(self.media_marker)
                    continue
                if position not in sources and ("text" in part or part.get("type") == "text"):
                    pieces.append(part.get("text", ""))
                    continue
                if untracked:
                    if position in sources:
                        known_slots.append((pieces, len(pieces), sources[position]))
                    else:
                        custom_slots.append((pieces, len(pieces), part))
                    pieces.append("")
            string_parts[index] = pieces

        if positions:
            raise ValueError("_mtmd_source must identify an existing message content part.")
        # Older collectors can return plain descriptors. Match their remaining slots as before.
        if len(untracked) == len(known_slots):
            slots = known_slots
        elif len(untracked) == len(known_slots) + len(custom_slots):
            slots = known_slots + custom_slots
        else:
            # A filtering override may retain only some of the original descriptors.
            retained = Counter((item["type"], item["url"]) for item in untracked)
            slots = []
            for pieces, offset, source in known_slots:
                key = (source["type"], source["url"])
                if retained[key]:
                    retained[key] -= 1
                    slots.append((pieces, offset, source))
            # A custom collector may return a URL from its own content key.
            for pieces, offset, part in custom_slots:
                values = [value.get("url") if isinstance(value, dict) else value for value in part.values()]
                match = next((key for key, count in retained.items() if count and key[1] in values), None)
                if match is not None:
                    retained[match] -= 1
                    slots.append((pieces, offset, part))
        for pieces, offset, _ in slots:
            pieces[offset] = self.media_marker
        for index, pieces in string_parts.items():
            prepared[index] = {**messages[index], "content": "".join(pieces)}
        return prepared, payloads

    def _render_mtmd_prompt(
        self,
        messages: List[llama_types.ChatCompletionRequestMessage],
        functions: Optional[List[llama_types.ChatCompletionFunction]] = None,
        function_call: Optional[llama_types.ChatCompletionRequestFunctionCall] = None,
        tools: Optional[List[llama_types.ChatCompletionTool]] = None,
        tool_choice: Optional[llama_types.ChatCompletionToolChoiceOption] = None,
        add_generation_prompt: bool = True,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Render the chat template into plain prompt text.

        This stage only renders the Jinja template. It does not normalize media
        placeholders or replace media URLs with the MTMD runtime marker.
        """
        _validate_chat_template_kwargs(chat_template_kwargs)
        options = getattr(self, "extra_template_arguments", {})
        if chat_template_kwargs:
            options = {**options, **chat_template_kwargs}
        return self.chat_template.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            eos_token=self.mtmd_eos_token,
            bos_token=self.mtmd_bos_token,
            functions=functions,
            function_call=function_call,
            tools=tools,
            tool_choice=tool_choice,
            **options,
        )

    def _replace_media_placeholders(
        self,
        text: str,
        media_items: List[Dict[str, str]],
    ) -> str:
        """
        Normalize rendered media placeholders and media URLs into the MTMD runtime marker.

        llama.cpp MTMD tokenization recognizes the canonical media marker, usually
        `<__media__>`. Model chat templates may render media as model-specific tags
        such as `<image>`, `<|image|>`, `[IMG]`, `<|image_pad|>`, or as the original
        URL/data URI. This stage converts those rendered forms into the canonical
        MTMD marker and validates that the final marker count matches the number of
        media payloads.
        """
        media_marker = self.media_marker
        if not media_marker:
            raise ValueError(
                f"{self.log_prefix}(_replace_media_placeholders): media marker must not be empty."
            )

        # 1. Replace known template-specific media tags first.
        #
        # This handles templates that render placeholders such as:
        #   <image>, <|image|>, [IMG], <|image_pad|>, <|media_pad|>, etc.
        for tag in self._chat_format_parser_tags:
            if tag in text:
                text = text.replace(tag, media_marker)

        # 2. Replace rendered media URLs/data URIs.
        #
        # This handles templates that directly render the original image/audio/video
        # URL or data URI instead of a symbolic placeholder.
        for item in media_items:
            url = item.get("url", "")
            if url and url in text:
                text = text.replace(url, media_marker, 1)

        # 3. Validate after all normalization is complete.
        marker_count = text.count(media_marker)
        media_count = len(media_items)

        if marker_count != media_count:
            asr_hint = ""
            if marker_count < media_count and getattr(self, "_uses_qwen3_asr_output", False):
                asr_hint = (" If _get_media_items() filters and rewrites ASR inputs, retain "
                            "_mtmd_source from super() or supply (message_index, part_index).")
            raise ValueError(
                f"{self.log_prefix}(_replace_media_placeholders): media marker mismatch\n"
                f"- marker_count={marker_count}\n"
                f"- media_count={media_count}\n"
                f"- media_marker={media_marker!r}\n"
                "Each media item must render to exactly one MTMD media marker. "
                "Check whether the chat template rendered both a media tag and the "
                f"original URL/data URI, or failed to render a media placeholder.{asr_hint}"
            )

        return text

    def _render_and_replace_media(
        self,
        messages: List[llama_types.ChatCompletionRequestMessage],
        media_items: List[Dict[str, str]],
        functions: Optional[List[llama_types.ChatCompletionFunction]] = None,
        function_call: Optional[llama_types.ChatCompletionRequestFunctionCall] = None,
        tools: Optional[List[llama_types.ChatCompletionTool]] = None,
        tool_choice: Optional[llama_types.ChatCompletionToolChoiceOption] = None,
        add_generation_prompt: bool = True,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Render chat messages and normalize rendered media placeholders into MTMD markers.
        """
        text = self._render_mtmd_prompt(
            messages=messages,
            functions=functions,
            function_call=function_call,
            tools=tools,
            tool_choice=tool_choice,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=chat_template_kwargs,
        )

        return self._replace_media_placeholders(
            text=text,
            media_items=media_items,
        )

    def _mtmd_tokenize(
        self,
        llama: "llama_core.Llama",
        text: str,
        bitmaps: Optional[List[Any]] = None,
        chunks: Optional[Any] = None,
    ) -> Any:
        """
        Tokenize text and media into native MTMD chunks.

        This function isolates the llama.cpp mtmd_tokenize call
        so that prompt construction logic is decoupled from runtime execution.

        Validates marker/bitmap alignment before calling the native tokenizer.
        Allocated chunks are freed on failure; caller-provided chunks are borrowed.

        Pure text input is valid:
            bitmaps is None or []
            marker_count == 0
        """
        if bitmaps is None:
            bitmaps = []

        self._validate_mtmd_inputs(
            text=text,
            bitmaps=bitmaps,
        )

        # MTMD adds vocabulary-configured boundaries without deduplicating template output.
        # Remove only the outer copy; preserve turn-ending tokens inside the conversation.
        bos, eos = self.mtmd_bos_token, self.mtmd_eos_token
        if bos and llama._model.get_add_bos() and text.lstrip().startswith(bos):
            start = len(text) - len(text.lstrip())
            text = text[:start] + text[start + len(bos):]
        if eos and llama._model.get_add_eos() and text.rstrip().endswith(eos):
            end = len(text.rstrip())
            text = text[:end - len(eos)] + text[end:]

        with ExitStack() as cleanup:
            if chunks is None:
                chunks = self._mtmd_cpp.mtmd_input_chunks_init()
                if chunks is None:
                    raise ValueError(
                        f"{self.log_prefix}(_mtmd_tokenize): failed to init mtmd_input_chunks"
                    )

                cleanup.callback(self._mtmd_cpp.mtmd_input_chunks_free, chunks)

            input_text = self._mtmd_cpp.mtmd_input_text()
            encoded_text = text.encode("utf-8")
            input_text.text = ctypes.c_char_p(encoded_text)
            input_text.text_len = len(encoded_text)
            # Tokenize the full chat with stable special tokens, independent of cached history.
            input_text.add_special = True
            input_text.parse_special = True

            n_bitmaps = len(bitmaps)

            if n_bitmaps > 0:
                bitmap_array = (
                    self._mtmd_cpp.mtmd_bitmap_p_ctypes * n_bitmaps
                )(*bitmaps)
            else:
                bitmap_array = None

            result = self._mtmd_cpp.mtmd_tokenize(
                self.mtmd_ctx,
                chunks,
                ctypes.byref(input_text),
                bitmap_array,
                n_bitmaps,
            )

            if result != 0:
                marker_count = text.count(self.media_marker)
                raise ValueError(
                    f"{self.log_prefix}(_mtmd_tokenize): mtmd_tokenize failed\n"
                    f"- result={result}\n"
                    f"- text_len={len(text)}\n"
                    f"- marker_count={marker_count}\n"
                    f"- n_bitmaps={n_bitmaps}\n"
                    f"- supports_vision={self.is_support_vision}\n"
                    f"- supports_audio={self.is_support_audio}\n"
                    f"- supports_video={self.is_support_video}\n"
                    f"{self._tokenization_error_hint(result)}"
                )

            # Transfer ownership only after success; caller-provided chunks are borrowed.
            cleanup.pop_all()
            return chunks

    def _media_cache_token(self, identity: tuple) -> int:
        """Map a full chunk identity to an int32 ledger token, checking collisions."""
        # Negative media vocabulary IDs for prefix caching, designed by JamePeng.
        key = json.dumps(identity, separators=(",", ":")).encode("utf-8")
        if key in self._media_cache_ids:
            return self._media_cache_ids[key]
        # Stay in the negative int32 range, separate from vocabulary token IDs.
        token = -100 - int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % (2**31 - 100)
        # Probe for an unused ID without changing any previously assigned mapping.
        while token in self._media_cache_keys and self._media_cache_keys[token] != key:
            token = token - 1 if token > -(2**31) + 1 else -100
        self._media_cache_ids[key] = token
        self._media_cache_keys[token] = key
        return token

    def _get_media_checkpoint_cache(self, llama: llama_core.Llama):
        """Optional cache for templates that rewrite text after the media prefix."""
        return None

    def _save_media_checkpoint(self, llama, cache):
        """Save sequence zero and its evaluated prompt prefix in the checkpoint cache."""
        return cache.save_checkpoint(llama.n_tokens, llama.input_ids[:llama.n_tokens].tolist(), seq_id=0)

    def _process_mtmd_prompt(self, *args, **kwargs):
        """Keep the handler open while preparing the multimodal prompt."""
        # Decoders may call back into Python; reject reentrant close until video cleanup finishes.
        with self._mtmd_lock:
            if self._closed:
                raise RuntimeError("MTMD handler is closed")
            self._active_requests += 1
            try:
                return self._process_mtmd_prompt_impl(*args, **kwargs)
            finally:
                self._active_requests -= 1

    def _process_mtmd_prompt_impl(
        self,
        llama: llama_core.Llama,
        messages: List[llama_types.ChatCompletionRequestMessage],
        media_items: List[Dict[str, str]],
        functions: Optional[List[llama_types.ChatCompletionFunction]] = None,
        function_call: Optional[llama_types.ChatCompletionRequestFunctionCall] = None,
        tools: Optional[List[llama_types.ChatCompletionTool]] = None,
        tool_choice: Optional[llama_types.ChatCompletionToolChoiceOption] = None,
        add_generation_prompt: bool = True,
        assistant_prefix: str = "",
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[int], List[tuple], Any, List[Any]]:
        """
        Render prepared messages and tokenize their ordered media into native chunks.
        Negative IDs track media positions for prefix matching. On failure, release
        all chunks, bitmaps and video contexts allocated for the request.

        Returns:
            full_prompt_ids: Position ledger of text tokens and negative media IDs for prefix matching.
            chunk_token_spans: Tuples of (start_pos, end_pos, chunk_ptr, chunk_type, media_id).
            chunks: Allocated C++ mtmd_input_chunks pointer (must be freed by the caller).
            bitmap_cleanup: List of C++ bitmap pointers to be freed after evaluation.
        """
        # 1. Render the template and normalize its media placeholders.
        text = self._render_and_replace_media(
            messages=messages,
            media_items=media_items,
            functions=functions,
            function_call=function_call,
            tools=tools,
            tool_choice=tool_choice,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=chat_template_kwargs,
        )
        text += assistant_prefix

        if self.verbose:
            print(
                f"{self.log_prefix}(_process_mtmd_prompt): "
                f"Rendered prompt length: {len(text)} chars, Media count: {len(media_items)}.\n"
                f"Rendered prompt: {text}",
                file=sys.stderr,
            )

        # 2. Decode media concurrently and store each bitmap at its input index.
        bitmaps = [None] * len(media_items)
        bitmap_cleanup = []
        video_cleanup = []
        chunks = None

        try:
            import concurrent.futures
            from threading import Lock
            if media_items:
                # Serialize cleanup registration only; media loading/decoding stays parallel.
                cleanup_lock = Lock()

                def _create_bitmap_func(idx: int, item: dict):
                    """Decode one media item and return its bitmap with the original input index."""
                    # Each task loads and decodes one media item independently.
                    media_bytes = self.load_media(item["url"], item["type"])
                    bitmap, video_ctx = self._create_bitmap_from_bytes(media_bytes)
                    # Register ownership here: the caller may never reach this future's result.
                    with cleanup_lock:
                        bitmap_cleanup.append(bitmap)
                        if video_ctx:
                            video_cleanup.append(video_ctx)
                    return idx, bitmap
                # Bound concurrency by the configured thread count and available media items.
                max_workers = min(llama.n_threads, len(media_items))
                # Context exit joins workers before outer error cleanup, even if submit() fails.
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    # Submit all items first so loading and decoding can overlap.
                    futures = [executor.submit(_create_bitmap_func, i, item) for i, item in enumerate(media_items)]
                    
                    # Consume completed tasks without waiting for earlier, slower inputs.
                    for future in concurrent.futures.as_completed(futures):
                        # Re-raise worker errors here; executor exit waits for remaining tasks
                        # to finish registering resources before the outer cleanup runs.
                        idx, bitmap = future.result()
                        # Only this thread writes bitmaps; restore input order for tokenization.
                        bitmaps[idx] = bitmap

                # All workers have finished; verify every input has a bitmap before tokenization.
                if any(b is None for b in bitmaps):
                    raise RuntimeError(f"{self.log_prefix}(_create_bitmap_func): Failed to decode one or more media files.")
                else:
                    if self.verbose:
                        print(f"{self.log_prefix}(_create_bitmap_func with {max_workers} threads): {len(media_items)} bitmaps were successfully created.")
            else:
                # Text-only requests have no media bitmaps.
                bitmaps = []

            # 3. Tokenize the rendered text and ordered bitmaps into native chunks.
            chunks = self._mtmd_tokenize(
                llama=llama,
                text=text,
                bitmaps=bitmaps,
                chunks=None,
            )

            # Video helper contexts only need to stay alive until mtmd_tokenize() completes.
            self._free_mtmd_resources(videos=video_cleanup)

            # 4. Record chunk spans and position IDs for prefix matching.
            full_prompt_ids = []
            chunk_token_spans = []
            current_idx = 0
            n_chunks = self._mtmd_cpp.mtmd_input_chunks_size(chunks)

            # Source media can expand into multiple frame/tile/audio chunks.
            # Native IDs describe those chunks after expansion, unlike input URLs.
            media_occurrences: Dict[bytes, int] = {}
            # Missing native IDs must not produce cache hits across requests.
            request_nonce = os.urandom(16).hex()
            video_params = self._mtmd_helper_init_opt.video_params
            projector_stat = os.stat(self.mmproj_path)
            # Separate identities when the projector or preprocessing settings change.
            media_namespace = (
                os.path.realpath(self.mmproj_path), projector_stat.st_size, projector_stat.st_mtime_ns,
                self.image_min_tokens, self.image_max_tokens,
                float(video_params.fps_target), int(video_params.timestamp_interval_ms),
                bool(video_params.no_soundtrack), bool(video_params.no_pixel_aspect),
                bool(self._mtmd_helper_init_opt.audio_resample_sinc), self._video_decoder_cache_key,
            )

            for i in range(n_chunks):
                chunk = self._mtmd_cpp.mtmd_input_chunks_get(chunks, i)
                if chunk is None: continue
                chunk_type = self._mtmd_cpp.mtmd_input_chunk_get_type(chunk)

                if self._is_text_chunk(chunk_type):
                    # Extract standard text token IDs
                    n_tokens_out = ctypes.c_size_t()
                    tokens_ptr = self._mtmd_cpp.mtmd_input_chunk_get_tokens_text(chunk, ctypes.byref(n_tokens_out))
                    if tokens_ptr and n_tokens_out.value > 0:
                        tokens = [tokens_ptr[j] for j in range(n_tokens_out.value)]
                        chunk_token_spans.append((current_idx, current_idx + len(tokens), chunk, chunk_type, None))
                        full_prompt_ids.extend(tokens)
                        current_idx += len(tokens)
                elif self._is_image_chunk(chunk_type) or self._is_audio_chunk(chunk_type):
                    chunk_n_tokens = self._mtmd_cpp.mtmd_input_chunk_get_n_tokens(chunk)
                    chunk_n_pos = self._mtmd_cpp.mtmd_input_chunk_get_n_pos(chunk)

                    native_id = self._mtmd_cpp.mtmd_input_chunk_get_id(chunk) or b""
                    # Distinguish repeated chunks that share the same native content ID.
                    occurrence = media_occurrences.get(native_id, 0)
                    media_occurrences[native_id] = occurrence + 1
                    media_id = self._media_cache_token((
                        media_namespace, chunk_type, native_id.hex(), occurrence,
                        chunk_n_tokens, chunk_n_pos,
                        request_nonce if not native_id else None,
                    ))

                    if self.verbose:
                        print(f"{self.log_prefix}(mtmd_input_chunk_media_id): chunk_n_tokens: {chunk_n_tokens}, media_id: {media_id}, ")

                    chunk_token_spans.append((current_idx, current_idx + chunk_n_pos, chunk, chunk_type, media_id))

                    # Match native sequence positions, not embedding rows or KV cells.
                    full_prompt_ids.extend([media_id] * chunk_n_pos)
                    current_idx += chunk_n_pos
                else:
                    raise TypeError(f"{self.log_prefix}(mtmd_input_chunk_get_type): Invalid chunk type, chunk_type = {chunk_type}.")

            # Transfer chunks and bitmaps to __call__ for cleanup after prompt evaluation.
            return full_prompt_ids, chunk_token_spans, chunks, bitmap_cleanup

        except BaseException:
            # Include cancellation and KeyboardInterrupt in failure cleanup.
            self._free_mtmd_resources(chunks, bitmap_cleanup, video_cleanup)
            raise

    def __call__(
        self,
        *,
        llama: llama_core.Llama,
        messages: List[llama_types.ChatCompletionRequestMessage],
        functions: Optional[List[llama_types.ChatCompletionFunction]] = None,
        function_call: Optional[llama_types.ChatCompletionRequestFunctionCall] = None,
        tools: Optional[List[llama_types.ChatCompletionTool]] = None,
        tool_choice: Optional[llama_types.ChatCompletionToolChoiceOption] = None,
        temperature: float = 0.2,
        top_p: float = 0.95,
        top_k: int = 40,
        min_p: float = 0.05,
        typical_p: float = 1.0,
        stream: bool = False,
        stop: Optional[Union[str, List[str]]] = [],
        seed: Optional[int] = None,
        response_format: Optional[
            llama_types.ChatCompletionRequestResponseFormat
        ] = None,
        max_tokens: Optional[int] = None,
        present_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repeat_penalty: float = 1.1,
        top_n_sigma: float = -1.00,
        mirostat_mode: int = 0,
        mirostat_tau: float = 5.0,
        mirostat_eta: float = 0.1,
        xtc_threshold: float = 0.1,
        xtc_probability: float = 0.0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_penalty_last_n:int = 64,
        dry_seq_breakers: list[str] = ["\n", ":", "\"", "*"],
        adaptive_target : float = -1.0,
        adaptive_decay : float = 0.9,
        use_infill: bool = False,
        model: Optional[str] = None,
        logits_processor: Optional[llama_core.LogitsProcessorList] = None,
        grammar: Optional[llama_grammar.LlamaGrammar] = None,
        logit_bias: Optional[Dict[str, float]] = None,
        logprobs: Optional[bool] = None,
        top_logprobs: Optional[int] = None,
        add_generation_prompt: bool = True,
        assistant_prefill: bool = False,
        reasoning_budget: int = -1,
        reasoning_start: str = "<think>",
        reasoning_end: str = "</think>",
        reasoning_budget_message: Optional[str] = None,
        reasoning_start_in_prompt: bool = False,
        reasoning_start_max_tokens: Optional[int] = 32,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        reasoning_format: llama_types.ChatReasoningFormat = "auto",
        **kwargs,  # type: ignore
    ) -> Union[
        llama_types.CreateChatCompletionResponse,
        Iterator[llama_types.CreateChatCompletionStreamResponse],
    ]:
        """Prefill the multimodal prompt and return a chat completion or streamed chunks."""
        # 1. Open the projector or verify its existing model binding.
        self._init_mtmd_context(llama)
        assert self.mtmd_ctx is not None

        # 2. Apply the default system prompt and collect media in message order.
        messages, assistant_prefix = _split_assistant_prefill(messages, assistant_prefill, self.verbose)
        completion_options = _chat_completion_options(kwargs)
        active_loras = completion_options.get("active_loras")
        control_vector = completion_options.get("control_vector")
        system_prompt = next((msg["content"] for msg in messages if msg.get("role") == "system"), "")
        if system_prompt == "" and self.DEFAULT_SYSTEM_MESSAGE is not None:
            messages = [{"role": "system", "content": self.DEFAULT_SYSTEM_MESSAGE}] + messages

        messages, media_items = self._prepare_media_messages(messages, llama=llama)

        # 3. Build native chunks and the position IDs used for cache matching.
        full_prompt_ids, chunk_token_spans, chunks, bitmap_cleanup = self._process_mtmd_prompt(
            llama=llama,
            messages=messages,
            media_items=media_items,
            functions=functions,
            function_call=function_call,
            tools=tools,
            tool_choice=tool_choice,
            add_generation_prompt=add_generation_prompt,
            assistant_prefix=assistant_prefix,
            chat_template_kwargs=chat_template_kwargs,
        )

        prefill_started = False
        media_callback = getattr(llama.speculative, "process_media", None)
        try:
            if self.verbose:
                print(f"{self.log_prefix}(__call__): Prepared virtual token ledger of length {len(full_prompt_ids)}.", file=sys.stderr)

            if llama.speculative is not None and not getattr(
                llama.speculative, "supports_predecoded_media", False
            ):
                raise NotImplementedError(
                    "This speculative engine cannot consume MTMD prefilled prompts; "
                    "use MTP, a DFlash-family engine, or NGRAM_MAP_K/K4V"
                )
            prefill_started = True
            # Media can precede the first text eval. Configure its target weights
            # before decoding and never reuse a prefix across adapter changes.
            configure_adapters = bool(active_loras) or control_vector is not None or llama._ctx.has_active_adapters()
            if media_callback is not None or configure_adapters:
                llama.reset()
            if media_callback is not None and len(full_prompt_ids) > llama.n_ctx_seq():
                raise ValueError("MTMD speculative prompt exceeds n_ctx_seq; increase n_ctx")
            if configure_adapters:
                llama._apply_eval_adapters(active_loras, control_vector)
            media_cache = self._get_media_checkpoint_cache(llama) if media_callback is None else None
            llama._last_eval_output_start = 0
            llama._last_eval_output_count = 0
            llama._prefilled_prompt = None
            llama._restored_logits = None

            # 4. Match the cached prefix and roll back any divergent suffix.
            current_history = llama.input_ids[:llama.n_tokens].tolist()
            # Re-evaluate the final prompt position to obtain fresh generation logits.
            longest_prefix = llama.longest_token_prefix(current_history, full_prompt_ids[:-1], self.verbose)
            # Media must be reused or evaluated as a whole, including when the
            # final-position exclusion above cuts through a media-only prompt.
            for start_idx, end_idx, _, chunk_type, _ in chunk_token_spans:
                if not self._is_text_chunk(chunk_type) and start_idx < longest_prefix < end_idx:
                    longest_prefix = start_idx
                    break

            if longest_prefix < llama.n_tokens:
                if llama.is_hybrid and llama._hybrid_cache_mgr is not None:
                    if llama._hybrid_cache_mgr.max_checkpoints > 0:
                        if self.verbose:
                            print(f"{self.log_prefix}(__call__): Hybrid prefix mismatch (matched {longest_prefix}/{llama.n_tokens}). "
                                f"Searching for nearest checkpoint...", file=sys.stderr)

                        # Restore only within the prefix clipped to whole media chunks.
                        checkpoint_cache = llama._hybrid_cache_mgr
                        best_ckpt = checkpoint_cache.find_best_checkpoint(full_prompt_ids[:longest_prefix], seq_id=0)
                        if best_ckpt is None and media_cache is not None:
                            # A rewritten assistant suffix can leave only the media prefix reusable.
                            checkpoint_cache = media_cache
                            best_ckpt = checkpoint_cache.find_best_checkpoint(full_prompt_ids[:longest_prefix], seq_id=0)
                        if best_ckpt and checkpoint_cache.restore_checkpoint(best_ckpt, seq_id=0):
                            llama.n_tokens = best_ckpt.pos
                            if self.verbose:
                                print(f"{self.log_prefix}(__call__): Successfully rolled back to checkpoint at pos {llama.n_tokens}.", file=sys.stderr)
                        else:
                            if self.verbose:
                                print(f"{self.log_prefix}(__call__): No suitable checkpoint found or restore failed. Clearing hybrid cache entirely.", file=sys.stderr)
                            llama.reset()
                    else:
                        if self.verbose:
                            print(f"{self.log_prefix}(__call__): Hybrid cache enabled but max_checkpoints is 0. Clearing cache entirely.", file=sys.stderr)
                        llama.reset()
                else:
                    if self.verbose:
                        print(f"{self.log_prefix}(__call__): Prefix mismatch. Truncating KV cache from {llama.n_tokens} to {longest_prefix}.", file=sys.stderr)
                    llama._memory_seq_rm_or_raise(
                        0, longest_prefix, -1, "MTMD prompt rollback"
                    )
                    llama.n_tokens = longest_prefix

            n_past = llama.n_tokens

            # 5. Evaluate the uncached prompt. Track prefill time separately because
            # create_completion() starts its own timing interval.
            perf_enabled = not llama.context_params.no_perf
            has_prompt_work = any(
                end_idx > n_past
                for _, end_idx, _, _, _ in chunk_token_spans
            )
            prompt_evaluated = False
            last_media_end = max((end for _, end, _, kind, _ in chunk_token_spans
                                  if not self._is_text_chunk(kind)), default=-1)
            if perf_enabled and has_prompt_work:
                llama._ctx.synchronize()
                llama._ctx.reset_timings()

            for start_idx, end_idx, chunk_ptr, chunk_type, media_id in chunk_token_spans:
                # Skip previously matched chunks
                if end_idx <= n_past:
                    continue

                if self._is_text_chunk(chunk_type):
                    unprocessed_start = max(start_idx, n_past) - start_idx
                    n_tokens_out = ctypes.c_size_t()
                    tokens_ptr = self._mtmd_cpp.mtmd_input_chunk_get_tokens_text(chunk_ptr, ctypes.byref(n_tokens_out))

                    if tokens_ptr and n_tokens_out.value > 0:
                        all_tokens = [tokens_ptr[j] for j in range(n_tokens_out.value)]
                        tokens_to_eval = all_tokens[unprocessed_start:]

                        if tokens_to_eval:
                            if self.verbose:
                                print(
                                    f"{self.log_prefix}(__call__): Evaluating TEXT chunk "
                                    f"({len(tokens_to_eval)} tokens) at pos {llama.n_tokens}...",
                                    file=sys.stderr,
                                )

                            # Llama.eval handles text batching and context shifts.
                            if configure_adapters:
                                llama.eval(tokens_to_eval, active_loras=active_loras, control_vector=control_vector)
                            else:
                                llama.eval(tokens_to_eval)
                            prompt_evaluated = True
                            n_past = llama.n_tokens

                elif self._is_image_chunk(chunk_type) or self._is_audio_chunk(chunk_type):
                    chunk_n_tokens = self._mtmd_cpp.mtmd_input_chunk_get_n_tokens(chunk_ptr)
                    chunk_n_pos = self._mtmd_cpp.mtmd_input_chunk_get_n_pos(chunk_ptr)

                    if self.verbose:
                        media_str = "IMAGE" if self._is_image_chunk(chunk_type) else "AUDIO"
                        print(f"{self.log_prefix}(__call__): Evaluating {media_str} chunk ({chunk_n_tokens} tokens) at pos {llama.n_tokens}...", file=sys.stderr)

                    # Conservatively check capacity using embedding rows, not M-RoPE positions.
                    if n_past + chunk_n_tokens > llama.n_ctx_seq():
                        if media_callback is not None:
                            raise ValueError("MTMD speculative media exceeds n_ctx_seq; increase n_ctx")
                        if not llama._ctx.memory_can_shift():
                            raise RuntimeError(
                                f"{self.log_prefix}(__call__): Context Shift is explicitly disabled by the C++ backend "
                                f"(n_pos_per_embd > 1 or incompatible M-RoPE). "
                                f"Multimodal chunk exceeded context limit(currently n_ctx_seq={llama._n_ctx}), "
                                f"You MUST increase n_ctx to fit the dialogue."
                            )
                        else:
                            # Discard old positions while retaining the n_keep prefix.
                            n_discard = (n_past + chunk_n_tokens) - llama.n_ctx_seq() + llama.n_batch
                            n_keep = min(llama.n_keep, n_past)
                            n_discard = min(n_discard, n_past - n_keep)

                            if n_discard <= 0:
                                raise RuntimeError(f"{self.log_prefix}(__call__): Critical Overflow. Not enough unpinned tokens to discard for Context Shift.")

                            if n_past - n_discard + chunk_n_tokens > llama.n_ctx_seq():
                                raise RuntimeError(f"{self.log_prefix}(__call__): Media chunk cannot fit alongside the retained context.")

                            if self.verbose:
                                print(f"{self.log_prefix}(__call__): OOM risk detected. Shifting multimodal context: keeping {n_keep}, discarding {n_discard}...", file=sys.stderr)

                            # Execute physical memory shift
                            llama._memory_seq_rm_or_raise(
                                0, n_keep, n_keep + n_discard, "MTMD context shift"
                            )
                            llama._ctx.memory_seq_add(0, n_keep + n_discard, n_past, -n_discard)

                            # Shift python virtual array to match
                            remaining_len = n_past - (n_keep + n_discard)
                            if remaining_len > 0:
                                llama.input_ids[n_keep : n_keep + remaining_len] = llama.input_ids[n_keep + n_discard : n_past]

                            n_past -= n_discard
                            llama.n_tokens = n_past

                    # Decode media and consume each target sub-batch before the
                    # helper reuses its embedding and position buffers.
                    new_n_past = llama_cpp_lib.llama_pos(0)
                    if media_callback is None:
                        result = self._mtmd_cpp.mtmd_helper_eval_chunk_single(
                            self.mtmd_ctx, llama._ctx.ctx, chunk_ptr,
                            llama_cpp_lib.llama_pos(n_past), llama_cpp_lib.llama_seq_id(0),
                            llama.n_batch, True, ctypes.byref(new_n_past),
                        )
                    else:
                        result = self._mtmd_cpp.mtmd_encode_chunk(self.mtmd_ctx, chunk_ptr)
                        if result == 0:
                            callback_errors = []

                            @self._mtmd_cpp.mtmd_helper_post_decode_callback
                            def post_decode(batch, user_data):
                                """Forward each decoded media batch to the speculative engine."""
                                # ctypes cannot propagate exceptions across C.
                                # Abort native batching and re-raise after return.
                                try:
                                    media_callback(batch.contents)
                                except BaseException as exc:
                                    callback_errors.append(exc)
                                    return -1
                                return 0

                            result = self._mtmd_cpp.mtmd_helper_decode_image_chunk(
                                self.mtmd_ctx, llama._ctx.ctx, chunk_ptr,
                                self._mtmd_cpp.mtmd_get_output_embd(self.mtmd_ctx),
                                llama_cpp_lib.llama_pos(n_past), llama_cpp_lib.llama_seq_id(0),
                                llama.n_batch, ctypes.byref(new_n_past), post_decode, None,
                            )
                            if callback_errors:
                                raise callback_errors[0]

                    if result != 0:
                        message = (
                            f"{self.log_prefix}(media prefill): "
                            f"Media evaluation failed with error code {result} "
                            f"(start_pos={n_past}, media_tokens={chunk_n_tokens}, "
                            f"n_ctx_seq={llama.n_ctx_seq()}, n_batch={llama.n_batch})."
                        )
                        if any(item["type"] == "video" for item in media_items):
                            message += (
                                " Video expands into image batches that can fill the "
                                "model's context. If the native log reports 'failed to "
                                "find a memory slot', lower video_fps_target and "
                                "image_min_tokens/image_max_tokens, or increase n_ctx. "
                                "When supplying an explicit chat_handler to Llama, "
                                "set the video and image options on that handler, "
                                "not in chat_handler_kwargs."
                            )
                        raise ValueError(message)

                    # Native evaluation must advance by n_pos, even when n_tokens differs.
                    expected_pos = n_past + chunk_n_pos
                    if new_n_past.value != expected_pos or not n_past <= new_n_past.value <= llama.n_ctx_seq():
                        raise ValueError(
                            f"{self.log_prefix}(media prefill): Invalid output position {new_n_past.value}; "
                            f"expected {expected_pos} (start_pos={n_past}, media_positions={chunk_n_pos})."
                        )

                    # Record the media ID over the positions advanced by native decode.
                    llama.input_ids[n_past : new_n_past.value] = media_id
                    n_past = new_n_past.value
                    llama.n_tokens = n_past
                    prompt_evaluated = True
                    if media_cache is not None and end_idx == last_media_end:
                        # Keep a stable prefix before the template's changing assistant suffix.
                        # Capture once after all media, avoiding an export for every video frame.
                        self._save_media_checkpoint(llama, media_cache)

            if perf_enabled and prompt_evaluated:
                # mtmd_helper_eval_chunk_single() bypasses LlamaContext.decode(),
                # so explicitly settle its queued timing data at this boundary.
                llama._ctx.synchronize()
                if llama.verbose:
                    print(
                        f"{self.log_prefix}(__call__): Multimodal prompt timings:",
                        file=sys.stderr,
                    )
                    llama._ctx.print_timings()

            # Pass the evaluated position ledger to completion generation.
            prompt = llama.input_ids[: llama.n_tokens].tolist()
            if prompt_evaluated:
                llama._mark_prefilled_prompt()

            # Save the fully evaluated prompt state before response generation.
            if (
                llama.is_hybrid
                and media_callback is None
                and llama._hybrid_cache_mgr is not None
                and llama._hybrid_cache_mgr.max_checkpoints > 0
            ):
                if self.verbose:
                    print(f"{self.log_prefix}(__call__): [End-of-Turn Checkpoint] Anchoring full prompt state at pos {llama.n_tokens}.", file=sys.stderr)

                llama._hybrid_cache_mgr.save_checkpoint(
                    current_pos=llama.n_tokens,
                    tokens=prompt,
                    seq_id=0
                )
        except BaseException:
            # A helper can commit earlier ubatches before reporting failure.
            if prefill_started:
                llama.reset()
            raise
        finally:
            # Generation no longer needs these resources once prompt evaluation ends.
            self._free_mtmd_resources(chunks, bitmap_cleanup)

        # 6. Configure response formatting and tools, then generate the chat response.
        if response_format is not None and response_format["type"] == "json_object":
            grammar = _grammar_for_response_format(response_format)

        # Convert legacy functions to tools
        if functions is not None:
            tools = [
                {
                    "type": "function",
                    "function": function,
                }
                for function in functions
            ]

        # Convert legacy function_call to tool_choice
        if function_call is not None:
            if isinstance(function_call, str) and (
                function_call == "none" or function_call == "auto"
            ):
                tool_choice = function_call
            if isinstance(function_call, dict) and "name" in function_call:
                tool_choice = {
                    "type": "function",
                    "function": {
                        "name": function_call["name"],
                    },
                }

        tool = None
        if (
            tool_choice is not None
            and isinstance(tool_choice, dict)
            and tools is not None
        ):
            name = tool_choice["function"]["name"]
            tool = next((t for t in tools if t["function"]["name"] == name), None)
            if tool is None:
                raise ValueError(f"Tool choice '{name}' not found in tools.")
            schema = tool["function"]["parameters"]
            try:
                # create grammar from json schema
                grammar = llama_grammar.LlamaGrammar.from_json_schema(json.dumps(schema))
            except Exception as e:
                if llama.verbose:
                    print(str(e), file=sys.stderr)
                grammar = llama_grammar.LlamaGrammar.from_string(llama_grammar.JSON_GBNF)

        reasoning = None
        if (reasoning_format != "auto" and tool is None
                and not assistant_prefill and not self._uses_qwen3_asr_output):
            reasoning = _reasoning_parser(
                reasoning_format, reasoning_start, reasoning_end, reasoning_start_in_prompt, stream
            )
        completion_or_chunks = llama.create_completion(
            **completion_options,
            prompt=prompt,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            typical_p=typical_p,
            logprobs=top_logprobs if logprobs else None,
            stream=stream,
            stop=stop,
            seed=seed,
            max_tokens=max_tokens,
            present_penalty=present_penalty,
            frequency_penalty=frequency_penalty,
            repeat_penalty=repeat_penalty,
            top_n_sigma=top_n_sigma,
            mirostat_mode=mirostat_mode,
            mirostat_tau=mirostat_tau,
            mirostat_eta=mirostat_eta,
            xtc_threshold=xtc_threshold,
            xtc_probability=xtc_probability,
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_penalty_last_n=dry_penalty_last_n,
            dry_seq_breakers=dry_seq_breakers,
            adaptive_target=adaptive_target,
            adaptive_decay=adaptive_decay,
            use_infill=use_infill,
            model=model,
            logits_processor=logits_processor,
            grammar=grammar,
            logit_bias=logit_bias,
            reasoning_budget=reasoning_budget,
            reasoning_start=reasoning_start,
            reasoning_end=reasoning_end,
            reasoning_budget_message=reasoning_budget_message,
            reasoning_start_in_prompt=reasoning_start_in_prompt,
            reasoning_start_max_tokens=reasoning_start_max_tokens,
        )

        if tool is not None:
            tool_name = tool["function"]["name"]
            return _convert_completion_to_chat_function(
                tool_name, completion_or_chunks, stream
            )
        result = _convert_completion_to_chat(completion_or_chunks, stream=stream, reasoning=reasoning)
        if self._uses_qwen3_asr_output:
            if stream:
                return _split_qwen3_asr_chunks(cast(Iterator[llama_types.ChatCompletionChunk], result))
            message = cast(llama_types.CreateChatCompletionResponse, result)["choices"][0]["message"]
            text = message["content"] or ""
            language, separator, transcript = text.partition(_QWEN3_ASR_TEXT_SEPARATOR)
            if separator and language.startswith(_QWEN3_ASR_LANGUAGE_PREFIX):
                message["reasoning_content"] = language
                message["content"] = transcript
        return result

# Generic template-driven MTMD handler.
class GenericMTMDChatHandler(MTMDChatHandler):
    """
    Generic MTMD chat handler backed by the model-provided chat template.

    This handler is intentionally template-driven. It renders the model's
    tokenizer.chat_template first, then normalizes rendered media URLs or
    placeholder tokens into MTMD media markers before tokenization.

    It is designed for model templates that emit media placeholders such as
    <|image_pad|>, <|image|>, <image>, [IMG], or Kimi-style <|media_pad|>.
    Model-specific handlers may still be preferable when a model requires
    special stop tokens, generation flags, or non-standard template arguments.
    """

    KNOWN_MEDIA_TAGS = [
        # Pad placeholders inside model-specific wrappers.
        "<|image_pad|>",
        "<|audio_pad|>",
        "<|video_pad|>",

        # Direct placeholders inside Gemma/Llama/GLM-style wrappers.
        "<|image|>",
        "<|audio|>",
        "<|video|>",
        "<|patch|>", # Muse Glimmer used
        "<|content_image|><|unused_200054|>",  # MTMD supplies the Inkling 2 image boundary.

        # LLaVA / LFM / Mistral-style placeholders.
        "<image>",
        "<audio>",
        "<video>",
        "[IMG]",

        # Kimi-style placeholders.
        "<|media_pad|>",               # Kimi-K2.x
        "<|kimi_image_placeholder|>",  # Kimi-K3.x
        "<|kimi_k25_video_placeholder|>",
    ]

    def __init__(
        self,
        chat_format: Optional[str],
        mmproj_path: str,
        verbose: bool = True,
        chat_template_name: Optional[str] = None,
        **kwargs
    ) -> None:
        """Configure template selection and initialize the media checkpoint cache state."""
        self._qwen_vision_template = False
        self._normalize_vision_wrappers = False
        # One native prefix snapshot, separate from the negative media ID mappings.
        self._media_checkpoint_cache = None
        # Stick to host storage after a failed device export on the current context.
        self._media_checkpoint_device_failed = False
        self.chat_format = chat_format
        self.chat_template_name = chat_template_name
        self.verbose = verbose

        if self.verbose and self.chat_format is not None:
            print(
                f"{self.__class__.__name__}.__init__: using provided chat template:\n"
                f"```jinja\n{self.chat_format}\n```",
                file=sys.stderr,
            )

        super().__init__(mmproj_path = mmproj_path, verbose = verbose, **kwargs)

        # The parent precompiles a fallback when no template is supplied. Keep
        # the unresolved selection so the first request can use the model's
        # template instead of mistaking that fallback for an explicit choice.
        self.chat_format = (
            chat_format if chat_format is not None else self.chat_format_override
        )

    def _resolve_chat_format(self, llama: llama_core.Llama) -> str:
        """Select an explicit template, a model template, or the built-in fallback."""
        # Highest priority: use the template explicitly provided by the caller.
        if self.chat_format is not None:
            return self.chat_format

        chat_format = None

        # The Llama instance is only available at call time, so query llama.cpp here
        # for either the requested named template or the model's default template.
        try:
            name = (
                self.chat_template_name.encode("utf-8")
                if self.chat_template_name is not None
                else None
            )
            chat_format = llama._model.model_chat_template(name)
        except Exception as exc:
            if self.verbose:
                print(
                    f"{self.log_prefix}: failed to load chat template"
                    f"{f' {self.chat_template_name!r}' if self.chat_template_name else ''} "
                    f"from llama model: {exc}",
                    file=sys.stderr,
                )

        # If a named template is unavailable, try the default model template.
        if chat_format is None and self.chat_template_name is not None:
            try:
                chat_format = llama._model.model_chat_template(None)
                if self.verbose and chat_format is not None:
                    print(
                        f"{self.log_prefix}: chat template {self.chat_template_name!r} "
                        "not found; using default model chat template.",
                        file=sys.stderr,
                    )
            except Exception as exc:
                if self.verbose:
                    print(
                        f"{self.log_prefix}: failed to load default model chat template: {exc}",
                        file=sys.stderr,
                    )

        # Last resort: use the generic built-in MTMD template.
        if chat_format is None:
            chat_format = self.CHAT_FORMAT
            if self.verbose:
                print(
                    f"{self.log_prefix}: no model chat template found; "
                    "using MTMDChatHandler built-in CHAT_FORMAT.",
                    file=sys.stderr,
                )

        self.chat_format = chat_format
        return chat_format

    def _ensure_chat_template(
        self,
        llama: llama_core.Llama,
    ) -> None:
        """
        Resolve and analyze chat template once.

        Chat template metadata is static for a model instance,
        so it should not be recomputed for every request.
        """
        if self._template_initialized:
            return

        self._resolve_chat_format(llama)

        if self.chat_format is None:
            raise ValueError(
                f"{self.log_prefix}: failed to resolve a chat template. "
                "`chat_format` must be a Jinja chat template string. You may pass it "
                "directly, read it from a chat_template.jinja file, set a valid "
                "`chat_template_name` for a named template stored in the model, or use "
                "a model that provides tokenizer.chat_template metadata."
            )

        self._change_chat_template(self.chat_format)
        self._chat_format_parser_tags = [
            tag
            for tag in self.KNOWN_MEDIA_TAGS
            if tag in self.chat_format
        ]

        self._template_initialized = True

        metadata = getattr(llama, "metadata", {})
        self._uses_qwen3_asr_output = (
            _QWEN3_ASR_TEXT_SEPARATOR in self.chat_format
            or metadata.get("general.basename", "").lower() == "qwen3-asr"
        )
        architecture = metadata.get("general.architecture", "")
        self._qwen_vision_template = architecture.startswith("qwen") and "<|vision_start|>" in self.chat_format
        self._normalize_vision_wrappers = (
            self._qwen_vision_template or architecture == "lfm3"
        ) and "<|vision_start|>" in self.chat_format

    def _prepare_media_messages(self, messages, *, llama=None):
        """Collect media and adapt message content and ASR history to the selected template."""
        if llama is not None:
            self._ensure_chat_template(llama)
            if self.verbose:
                print(f"{self.log_prefix} - Start processing", file=sys.stderr)
        chat_format = self.chat_format or ""
        flatten = self._uses_qwen3_asr_output and (
            "message.content +" in chat_format or "message['content'] +" in chat_format
        )
        prepared, media_items = super()._prepare_media_messages(messages, flatten=flatten)
        if flatten and _QWEN3_ASR_TEXT_SEPARATOR not in chat_format:
            # Older ASR templates need the language header folded back into assistant history.
            for index, message in enumerate(prepared):
                language = message.get("reasoning_content")
                if message["role"] == "assistant" and language:
                    transcript = message.get("content") or ""
                    prepared[index] = {**message, "content": language + _QWEN3_ASR_TEXT_SEPARATOR + transcript}
        return prepared, media_items

    def _replace_media_placeholders(self, text, media_items):
        """Normalize media markers and remove vision boundaries supplied by MTMD."""
        text = super()._replace_media_placeholders(text, media_items)
        if self._normalize_vision_wrappers:
            # MTMD owns Qwen/LFM3 image boundaries and LFM3's outer video boundary.
            pattern = r"<\|vision_start\|>\s*" + re.escape(self.media_marker) + r"\s*<\|vision_end\|>"
            text = re.sub(pattern, lambda _: self.media_marker, text)
        return text

    def _get_media_checkpoint_cache(self, llama):
        """Select host or device storage for the current context's media prefix checkpoint."""
        manager = llama._hybrid_cache_mgr
        if not self._qwen_vision_template or not llama.is_hybrid or manager is None or manager.max_checkpoints <= 0:
            if self._media_checkpoint_cache is not None:
                self._media_checkpoint_cache.clear()
            return None
        cache = self._media_checkpoint_cache
        same_context = cache is not None and cache._context_ref is not None and cache._context_ref() is llama._ctx
        if not same_context:
            # A new context may have device storage available again.
            self._media_checkpoint_device_failed = False
        # Native device snapshots share one slot per sequence. Leave it to
        # speculative engines or other device caches, even when currently empty.
        on_device = (
            llama.speculative is None
            and not manager.on_device
            and not self._media_checkpoint_device_failed
            and not any(
                other is not cache and other.on_device and other._context_ref is not None
                for other in getattr(llama._ctx, "_checkpoint_caches", ())
            )
        )
        if not same_context or cache.on_device != on_device:
            from .llama_cache import HybridCheckpointCache

            if cache is not None:
                # Host and device payloads are not interchangeable; discard the old snapshot.
                cache.close()
            # Keep the media prefix independent of ordinary checkpoint eviction.
            cache = HybridCheckpointCache(llama._ctx.ctx, max_checkpoints=1, on_device=on_device, verbose=self.verbose)
            # Include this cache in context and device-slot invalidation.
            llama._ctx._register_checkpoint_cache(cache)
            self._media_checkpoint_cache = cache
        return cache

    def _save_media_checkpoint(self, llama, cache):
        """Save the media prefix and retry on the host if device export fails."""
        saved = super()._save_media_checkpoint(llama, cache)
        if not saved and cache.on_device:
            # A failed device export leaves the live sequence available for a
            # host capture. Avoid retrying device allocation on this context.
            self._media_checkpoint_device_failed = True
            cache = self._get_media_checkpoint_cache(llama)
            return super()._save_media_checkpoint(llama, cache)
        return saved

    def close(self):
        """Release the media checkpoint cache before closing the chat handler."""
        if self._media_checkpoint_cache is not None:
            self._media_checkpoint_cache.close()
            self._media_checkpoint_cache = None
        super().close()


class Llava15ChatHandler(MTMDChatHandler):
    CHAT_FORMAT = (
        "{% for message in messages %}"
            "{% if message.role == 'system' %}"
                "{{ message.content }}"
            "{% endif %}"

            "{% if message.role == 'user' %}"
                "{% if message.content is string %}"
                    "\nUSER: {{ message.content }}"
                "{% elif message.content is iterable %}"
                    "\nUSER: "
                    "{% for content in message.content %}"
                        "{% if content.type == 'image_url' %}"
                            "{{ content.image_url if content.image_url is string else content.image_url.url }}"
                        "{% endif %}"
                    "{% endfor %}"
                    "{% for content in message.content %}"
                        "{% if content.type == 'text' %}"
                            "{{ content.text }}"
                        "{% endif %}"
                    "{% endfor %}"
                "{% endif %}"
            "{% endif %}"

            "{% if message.role == 'assistant' and message.content is not none %}"
                "\nASSISTANT: {{ message.content }}"
            "{% endif %}"
        "{% endfor %}"

        "{% if add_generation_prompt %}"
            "\nASSISTANT: "
        "{% endif %}"
    )


class ObsidianChatHandler(MTMDChatHandler):
    # Prompt Format
    # The model followed ChatML format. However, with ### as the seperator

    # <|im_start|>user
    # What is this sign about?\n<image>
    # ###
    # <|im_start|>assistant
    # The sign is about bullying, and it is placed on a black background with a red background.
    # ###

    CHAT_FORMAT = (
        "{% for message in messages %}"
        # System message
        "{% if message.role == 'system' %}"
        "<|im_start|>system\n"
        "{{ message.content }}\n"
        "###\n"
        "{% endif %}"
        # User message
        "{% if message.role == 'user' %}"
        "<|im_start|>user\n"
        "{% if message.content is string %}"
        "{{ message.content }}"
        "{% endif %}"
        "{% if message.content is iterable %}"
        "{% for content in message.content %}"
        "{% if content.type == 'image_url' and content.image_url is string %}"
        "{{ content.image_url }}"
        "{% endif %}"
        "{% if content.type == 'image_url' and content.image_url is mapping %}"
        "{{ content.image_url.url }}"
        "{% endif %}"
        "{% endfor %}"
        "{% for content in message.content %}"
        "{% if content.type == 'text' %}"
        "{{ content.text }}"
        "{% endif %}"
        "{% endfor %}"
        "{% endif %}"
        "###\n"
        "{% endif %}"
        # Assistant message
        "{% if message.role == 'assistant' %}"
        "<|im_start|>assistant\n"
        "{{ message.content }}"
        "###\n"
        "{% endif %}"
        "{% endfor %}"
        # Generation prompt
        "{% if add_generation_prompt %}"
        "<|im_start|>assistant\n"
        "{% endif %}"
    )


class MoondreamChatHandler(MTMDChatHandler):
    # Chat Format:
    # f"<image>\n\n{chat_history}Question: {question}\n\nAnswer:"
    CHAT_FORMAT = (
        "{% for message in messages %}"
        "{% if message.role == 'user' %}"
        "{% if message.content is iterable %}"
        # <image>
        "{% for content in message.content %}"
        "{% if content.type == 'image_url' %}"
        "{% if content.image_url is string %}"
        "{{ content.image_url }}\n\n"
        "{% endif %}"
        "{% if content.image_url is mapping %}"
        "{{ content.image_url.url }}\n\n"
        "{% endif %}"
        "{% endif %}"
        "{% endfor %}"
        # Question:
        "{% for content in message.content %}"
        "{% if content.type == 'text' %}"
        "Question: {{ content.text }}\n\n"
        "{% endif %}"
        "{% endfor %}"
        "{% endif %}"
        # Question:
        "{% if message.content is string %}"
        "Question: {{ message.content }}\n\n"
        "{% endif %}"
        "{% endif %}"
        # Answer:
        "{% if message.role == 'assistant' %}"
        "Answer:{{ message.content }}\n\n"
        "{% endif %}"
        "{% endfor %}"
        # Generation prompt
        "{% if add_generation_prompt %}"
        "Answer:"
        "{% endif %}"
    )


class Llava16ChatHandler(MTMDChatHandler):
    # Example prompt
    # "DEFAULT_SYSTEM_MESSAGE + USER: <image>\nWhat is shown in this image? ASSISTANT:"

    CHAT_FORMAT = (
        "{% for message in messages %}"
        "{% if message.role == 'system' %}"
        "{{ message.content }}"
        "{% endif %}"
        "{% if message.role == 'user' %}"
        "{% if message.content is iterable %}"
        # <image>
        "{% for content in message.content %}"
        "{% if content.type == 'image_url' %}"
        "{% if content.image_url is string %}"
        "{{ content.image_url }}\n"
        "{% endif %}"
        "{% if content.image_url is mapping %}"
        "{{ content.image_url.url }}\n"
        "{% endif %}"
        "{% endif %}"
        "{% endfor %}"
        # Question:
        "{% for content in message.content %}"
        "{% if content.type == 'text' %}"
        "{{ content.text }}"
        "{% endif %}"
        "{% endfor %}"
        "{% endif %}"
        # Question:
        "{% if message.content is string %}"
        "{{ message.content }}"
        "{% endif %}"
        "{% endif %}"
        # Answer:
        "{% if message.role == 'assistant' %}"
        "{{ message.content }}"
        "{% endif %}"
        "{% endfor %}"
        # Generation prompt
        "{% if add_generation_prompt %}"
        "Answer:"
        "{% endif %}"
    )


class NanoLlavaChatHandler(MTMDChatHandler):
    # Prompt Format
    # The model follow the ChatML standard, however, without \n at the end of <|im_end|>:

    # <|im_start|>system
    # Answer the question<|im_end|><|im_start|>user
    # <image>
    # What is the picture about?<|im_end|><|im_start|>assistant
    DEFAULT_SYSTEM_MESSAGE = "Answer the question"

    CHAT_FORMAT = (
        "{% for message in messages %}"
        # System message
        "{% if message.role == 'system' %}"
        "<|im_start|>system\n"
        "{{ message.content }}"
        "<|im_end|>"
        "{% endif %}"
        # User message
        "{% if message.role == 'user' %}"
        "<|im_start|>user\n"
        "{% if message.content is string %}"
        "{{ message.content }}"
        "{% endif %}"
        "{% if message.content is iterable %}"
        "{% for content in message.content %}"
        "{% if content.type == 'image_url' and content.image_url is string %}"
        "{{ content.image_url }}"
        "{% endif %}"
        "{% if content.type == 'image_url' and content.image_url is mapping %}"
        "{{ content.image_url.url }}"
        "{% endif %}"
        "{% endfor %}"
        "{% for content in message.content %}"
        "{% if content.type == 'text' %}"
        "{{ content.text }}"
        "{% endif %}"
        "{% endfor %}"
        "{% endif %}"
        "<|im_end|>"
        "{% endif %}"
        # Assistant message
        "{% if message.role == 'assistant' %}"
        "<|im_start|>assistant\n"
        "{{ message.content }}"
        "<|im_end|>"
        "{% endif %}"
        "{% endfor %}"
        # Generation prompt
        "{% if add_generation_prompt %}"
        "<|im_start|>assistant\n"
        "{% endif %}"
    )


class Llama3VisionAlphaChatHandler(MTMDChatHandler):
    # question = "<image>" + q

    # prompt = f"<|start_header_id|>user<|end_header_id|>\n\n{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

    CHAT_FORMAT = (
        "{% for message in messages %}"
        "<|start_header_id|>"
        "{% if message.role == 'user' %}"
        "user<|end_header_id|>\n\n"
        "{% if message.content is iterable %}"
        # <image>
        "{% for content in message.content %}"
        "{% if content.type == 'image_url' %}"
        "{% if content.image_url is string %}"
        "{{ content.image_url }}"
        "{% endif %}"
        "{% if content.image_url is mapping %}"
        "{{ content.image_url.url }}"
        "{% endif %}"
        "{% endif %}"
        "{% endfor %}"
        # Question:
        "{% for content in message.content %}"
        "{% if content.type == 'text' %}"
        "{{ content.text }}"
        "{% endif %}"
        "{% endfor %}"
        "{% endif %}"
        # Question:
        "{% if message.content is string %}"
        "{{ message.content }}"
        "{% endif %}"
        "{% endif %}"
        # Answer:
        "{% if message.role == 'assistant' %}"
        "assistant<|end_header_id|>\n\n"
        "{{ message.content }}"
        "{% endif %}"
        "<|eot_id|>"
        "{% endfor %}"
        # Generation prompt
        "{% if add_generation_prompt %}"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
        "{% endif %}"
    )


# alias
Llama3VisionAlpha = Llama3VisionAlphaChatHandler


class MiniCPMv26ChatHandler(MTMDChatHandler):

    CHAT_FORMAT = (
        "{% set image_count = namespace(value=0) %}"
        "{% for message in messages %}"
        "{% if loop.first and messages[0]['role'] != 'system' %}"
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "{% endif %}"
        "<|im_start|>{{ message['role'] }}\n"
        "{% if message['content'] is iterable %}"
        "{% for content in message['content'] %}"
        "{% if content.type == 'image_url' %}"
        "{% if content.image_url is string %}"
        "{% set image_count.value = image_count.value + 1 %}"
        "<image_id>{{ image_count.value }}</image_id>: <image>{{ content.image_url }}</image>"
        "{% endif %}"
        "{% if content.image_url is mapping %}"
        "{% set image_count.value = image_count.value + 1 %}"
        "<image_id>{{ image_count.value }}</image_id>: <image>{{ content.image_url.url }}</image>"
        "{% endif %}"
        "{% endif %}"
        "{% endfor %}"

        "{% for content in message['content'] %}"
        "{% if content.type == 'text' %}"
        "{{ content.text }}"
        "{% endif %}"
        "{% endfor %}"
        "{% endif %}"
        "{% if message['content'] is string %}"
        "{{ message['content'] }}"
        "{% endif %}"
        "<|im_end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "<|im_start|>assistant\n"
        "{% endif %}"
    )


class MiniCPMv45ChatHandler(MTMDChatHandler):
    """
    Handler for MiniCPM-V 4.5 models.

    Supports:
    - Multi-step tool calls with <tool_call> and <tool_response> XML tags.
    - Integrated reasoning (thinking) process with <think> tags.
    - Specialized system prompt handling with tool definitions.
    - Global image numbering for multi-image processing.
    """

    # Model specific control tokens
    MINICPMV_BOS_TOKEN = "<|im_start|>"
    MINICPMV_EOS_TOKEN = "<|im_end|>"
    MINICPMV_PAD_TOKEN = "<|endoftext|>"

    # Image placeholder tags
    MINICPMV_IMAGE_START_TOKEN = "<image>"
    MINICPMV_IMAGE_END_TOKEN = "</image>"
    MINICPMV_IMAGE_ID_START_TOKEN = "<image_id>"
    MINICPMV_IMAGE_ID_END_TOKEN = "</image_id>"

    CHAT_FORMAT = (
        # --- 1. First System Message & Tools Definitions ---
        "{%- if tools %}"
            "{{- '" + MINICPMV_BOS_TOKEN + "system\\n' }}"
            "{%- if messages[0].role == 'system' %}{{- messages[0].content + '\\n\\n' }}{%- endif %}"
            "{{- '# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\n' }}"
            "{{- 'You are provided with function signatures within <tools></tools> XML tags:\\n<tools>' }}"
            "{%- for tool in tools %}{{- '\\n' + (tool | tojson) }}{%- endfor %}"
            "{{- '\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\\n</tool_call>" + MINICPMV_EOS_TOKEN + "\\n' }}"
        "{%- elif messages[0].role == 'system' %}"
            "{{- '" + MINICPMV_BOS_TOKEN + "system\\n' + messages[0].content + '" + MINICPMV_EOS_TOKEN + "\\n' }}"
        "{%- endif %}"

        # --- 2. Message Stream Processing ---
        "{% set image_count = namespace(value=0) %}"
        "{%- for message in messages %}"
            # --- Unified Role Handling (User, Assistant, and subsequent Systems) ---
            "{%- if message.role in ['user', 'assistant'] or (message.role == 'system' and not loop.first) %}"
                "{{- '" + MINICPMV_BOS_TOKEN + "' + message.role + '\\n' }}"

                "{%- set content = message.content %}"
                "{%- if content is not string %}"
                    "{%- set ns = namespace(content_str='') %}"
                    "{%- for item in content %}"
                        # --- Explicit image_url type and value checking ---
                        "{%- if item.type == 'image_url' %}"
                            "{%- set image_url = item.image_url if item.image_url is string else item.image_url.url %}"
                            "{%- set image_count.value = image_count.value + 1 %}"
                            # Format: <image_id>N</image_id>: <image>IMAGE_URL</image>
                            "{%- set ns.content_str = ns.content_str + '<image_id>' + (image_count.value | string) + '</image_id>: <image>' + image_url + '</image>' %}"
                        "{%- elif item.type == 'text' %}"
                            "{%- set ns.content_str = ns.content_str + item.text %}"
                        "{%- endif %}"
                    "{%- endfor %}"
                    "{%- set content = ns.content_str %}"
                "{%- endif %}"

                "{{- content -}}"

                # Append tool_calls to assistant messages if they exist
                "{%- if message.role == 'assistant' and message.tool_calls %}"
                    "{%- for tool_call in message.tool_calls %}"
                        "{%- set tc = tool_call.function if tool_call.function else tool_call %}"
                        "{{- '\\n<tool_call>\\n{\"name\": \"' + tc.name + '\", \"arguments\": ' }}"
                        "{{- tc.arguments if tc.arguments is string else tc.arguments | tojson }}"
                        "{{- '}\\n</tool_call>' }}"
                    "{%- endfor %}"
                "{%- endif %}"
                "{{- '" + MINICPMV_EOS_TOKEN + "\\n' }}"

            # --- Specialized Tool Response Handling ---
            # Group consecutive tool responses under a single user-like block
            "{%- elif message.role == 'tool' %}"
                "{%- if loop.first or (messages[loop.index0 - 1].role != 'tool') %}"
                    "{{- '" + MINICPMV_BOS_TOKEN + "user' }}"
                "{%- endif %}"
                "{{- '\\n<tool_response>\\n' + message.content + '\\n</tool_response>' }}"
                "{%- if loop.last or (messages[loop.index0 + 1].role != 'tool') %}"
                    "{{- '" + MINICPMV_EOS_TOKEN + "\\n' }}"
                "{%- endif %}"
            "{%- endif %}"
        "{%- endfor %}"

        # --- 3. Generation Prompt ---
        "{%- if add_generation_prompt %}"
            "{{- '" + MINICPMV_BOS_TOKEN + "assistant\\n' }}"
            # Handle thinking/reasoning block visibility based on configuration
            "{%- if enable_thinking is defined and enable_thinking is false %}"
                "{{- '<think>\\n\\n</think>\\n\\n' }}"
            "{%- elif enable_thinking is defined and enable_thinking is true %}"
                "{{- '<think>\\n' }}"
            "{%- endif %}"
        "{%- endif %}"
    )

    def __init__(self, enable_thinking: bool = True, **kwargs):
        """
        Initializes the MiniCPM-V 4.5 Handler.

        Args:
            enable_thinking (bool): If True, model generates reasoning before the final answer.
            **kwargs: Additional arguments for the base MTMDChatHandler.
        """
        self.enable_thinking = enable_thinking
        super().__init__(**kwargs)

    def __call__(self, **kwargs):
        """Generate a MiniCPM-V 4.5 response with the configured thinking mode and stop tokens."""
        # Inject thinking control flag into the template
        self.extra_template_arguments["enable_thinking"] = self.enable_thinking

        # Set stop token patch
        kwargs['stop'] = [self.MINICPMV_EOS_TOKEN, self.MINICPMV_PAD_TOKEN]

        if self.verbose:
            print(f"{self.log_prefix}(enable_thinking={self.enable_thinking}) - Start processing")
        return super().__call__(**kwargs)


class MiniCPMV46ChatHandler(MTMDChatHandler):
    """
    Handler for MiniCPM-V-4.6 models.

    Features:
    - Aligned with official tokenizer_config.json special tokens.
    - Image rendering with `<|image_pad|>`; video rendering is not implemented.
    - Integrated MTMD-style URL and Base64 injection for visual content.
    - Specialized `<tool_call>` and `<tool_response>` block generation.
    - Autonomously folds previous reasoning paths using `last_query_index`.
    - Toggles `<think>` block generation via `enable_thinking` (Defaults to False).
    """

    # Core tokens
    MINICPM_BOS_TOKEN = "<|im_start|>"
    MINICPM_EOS_TOKEN = "<|im_end|>"
    MINICPM_PAD_TOKEN = "<|endoftext|>"

    # Vision tokens
    MINICPM_VISION_BOS_TOKEN = "<|vision_start|>"
    MINICPM_VISION_EOS_TOKEN = "<|vision_end|>"
    MINICPM_IMAGE_TOKEN = "<|image_pad|>"
    MINICPM_VIDEO_TOKEN = "<|video_pad|>"

    CHAT_FORMAT = (
        "{%- if enable_thinking is not defined -%}\n"
        "    {%- set enable_thinking = false -%}\n"
        "{%- endif -%}\n"
        "{%- macro render_content(content, is_system_content=false) -%}\n"
        "    {%- if content is string -%}\n"
        "        {{- content -}}\n"
        "    {%- elif content is iterable and content is not mapping -%}\n"
        "        {%- set ns = namespace(parts=[]) -%}\n"
        "        {%- for item in content -%}\n"
        "            {%- if 'image' in item or 'image_url' in item or item.type == 'image' -%}\n"
        "                {%- if is_system_content -%}\n"
        "                    {{- raise_exception('System message cannot contain images.') -}}\n"
        "                {%- endif -%}\n"
        "                {%- set url_val = '' -%}\n"
        "                {%- if item.type == 'image_url' -%}\n"
        "                    {%- set url_val = item.image_url if item.image_url is string else item.image_url.url -%}\n"
        "                {%- endif -%}\n"
        "                {%- set ns.parts = ns.parts + ['<|image_pad|>' + url_val] -%}\n"
        # "            {%- elif 'video' in item or 'video_url' in item or item.type == 'video' -%}\n"
        # "                {%- if is_system_content -%}\n"
        # "                    {{- raise_exception('System message cannot contain videos.') -}}\n"
        # "                {%- endif -%}\n"
        # "                {%- set url_val = '' -%}\n"
        # "                {%- if item.type == 'video_url' -%}\n"
        # "                    {%- set url_val = item.video_url if item.video_url is string else item.video_url.url -%}\n"
        # "                {%- endif -%}\n"
        # "                {%- set ns.parts = ns.parts + ['<|video_pad|>' + url_val] -%}\n"
        "            {%- elif 'text' in item -%}\n"
        "                {%- set ns.parts = ns.parts + [item.text] -%}\n"
        "            {%- else -%}\n"
        "                {{- raise_exception('Unexpected item type in content.') -}}\n"
        "            {%- endif -%}\n"
        "        {%- endfor -%}\n"
        "        {{- ns.parts | join('\\n') -}}\n"
        "    {%- elif content is none or content is undefined -%}\n"
        "        {{- '' -}}\n"
        "    {%- else -%}\n"
        "        {{- raise_exception('Unexpected content type.') -}}\n"
        "    {%- endif -%}\n"
        "{%- endmacro -%}\n"
        "{%- if not messages %}\n"
        "    {{- raise_exception('No messages provided.') }}\n"
        "{%- endif %}\n"
        "{%- if tools and tools is iterable and tools is not mapping %}\n"
        "    {{- '<|im_start|>system\\n' }}\n"
        "    {{- '# Tools\\n\\nYou have access to the following functions:\\n\\n<tools>' }}\n"
        "    {%- for tool in tools %}\n"
        "        {{- '\\n' }}\n"
        "        {{- tool | tojson }}\n"
        "    {%- endfor %}\n"
        "    {{- '\\n</tools>' }}\n"
        "    {{- '\\n\\nIf you choose to call a function ONLY reply in the following format with NO suffix:\\n\\n<tool_call>\\n<function=example_function_name>\\n<parameter=example_parameter_1>\\nvalue_1\\n</parameter>\\n<parameter=example_parameter_2>\\nThis is the value for the second parameter\\nthat can span\\nmultiple lines\\n</parameter>\\n</function>\\n</tool_call>\\n\\n<IMPORTANT>\\nReminder:\\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\\n- Required parameters MUST be specified\\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\\n</IMPORTANT>' }}\n"
        "    {%- if messages[0].role == 'system' %}\n"
        "        {%- set content = render_content(messages[0].content, true)|trim %}\n"
        "        {%- if content %}\n"
        "            {{- '\\n\\n' + content }}\n"
        "        {%- endif %}\n"
        "    {%- endif %}\n"
        "    {{- '<|im_end|>\\n' }}\n"
        "{%- else %}\n"
        "    {%- if messages[0].role == 'system' %}\n"
        "        {%- set content = render_content(messages[0].content, true)|trim %}\n"
        "        {{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}\n"
        "    {%- endif %}\n"
        "{%- endif %}\n"
        "{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n"
        "{%- for message in messages[::-1] %}\n"
        "    {%- set index = (messages|length - 1) - loop.index0 %}\n"
        "    {%- if ns.multi_step_tool and message.role == 'user' %}\n"
        "        {%- set content = render_content(message.content)|trim %}\n"
        "        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}\n"
        "            {%- set ns.multi_step_tool = false %}\n"
        "            {%- set ns.last_query_index = index %}\n"
        "        {%- endif %}\n"
        "    {%- endif %}\n"
        "{%- endfor %}\n"
        "{%- if ns.multi_step_tool %}\n"
        "    {{- raise_exception('No user query found in messages.') }}\n"
        "{%- endif %}\n"
        "{%- for message in messages %}\n"
        "    {%- set content = render_content(message.content)|trim %}\n"
        "    {%- if message.role == 'system' %}\n"
        "        {%- if not loop.first %}\n"
        "            {{- raise_exception('System message must be at the beginning.') }}\n"
        "        {%- endif %}\n"
        "    {%- elif message.role == 'user' %}\n"
        "        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n"
        "    {%- elif message.role == 'assistant' %}\n"
        "        {%- set reasoning_content = '' %}\n"
        "        {%- if message.reasoning_content is string %}\n"
        "            {%- set reasoning_content = message.reasoning_content %}\n"
        "        {%- else %}\n"
        "            {%- if '</think>' in content %}\n"
        "                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n"
        "                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}\n"
        "            {%- endif %}\n"
        "        {%- endif %}\n"
        "        {%- set reasoning_content = reasoning_content|trim %}\n"
        "        {%- if loop.index0 > ns.last_query_index %}\n"
        "            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}\n"
        "        {%- else %}\n"
        "            {{- '<|im_start|>' + message.role + '\\n' + content }}\n"
        "        {%- endif %}\n"
        "        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}\n"
        "            {%- for tool_call in message.tool_calls %}\n"
        "                {%- if tool_call.function is defined %}\n"
        "                    {%- set tool_call = tool_call.function %}\n"
        "                {%- endif %}\n"
        "                {%- if loop.first %}\n"
        "                    {%- if content|trim %}\n"
        "                        {{- '\\n\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}\n"
        "                    {%- else %}\n"
        "                        {{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}\n"
        "                    {%- endif %}\n"
        "                {%- else %}\n"
        "                    {{- '\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}\n"
        "                {%- endif %}\n"
        "                {%- if tool_call.arguments is defined %}\n"
        "                    {%- for args_name, args_value in tool_call.arguments|items %}\n"
        "                        {{- '<parameter=' + args_name + '>\\n' }}\n"
        "                        {%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}\n"
        "                        {{- args_value }}\n"
        "                        {{- '\\n</parameter>\\n' }}\n"
        "                    {%- endfor %}\n"
        "                {%- endif %}\n"
        "                {{- '</function>\\n</tool_call>' }}\n"
        "            {%- endfor %}\n"
        "        {%- endif %}\n"
        "        {{- '<|im_end|>\\n' }}\n"
        "    {%- elif message.role == 'tool' %}\n"
        "        {%- if loop.previtem and loop.previtem.role != 'tool' %}\n"
        "            {{- '<|im_start|>user' }}\n"
        "        {%- endif %}\n"
        "        {{- '\\n<tool_response>\\n' }}\n"
        "        {{- content }}\n"
        "        {{- '\\n</tool_response>' }}\n"
        "        {%- if not loop.last and loop.nextitem.role != 'tool' %}\n"
        "            {{- '<|im_end|>\\n' }}\n"
        "        {%- elif loop.last %}\n"
        "            {{- '<|im_end|>\\n' }}\n"
        "        {%- endif %}\n"
        "    {%- else %}\n"
        "        {{- raise_exception('Unexpected message role.') }}\n"
        "    {%- endif %}\n"
        "{%- endfor %}\n"
        "{%- if add_generation_prompt %}\n"
        "    {{- '<|im_start|>assistant\\n' }}\n"
        "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
        "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
        "    {%- else %}\n"
        "        {{- '<think>\\n' }}\n"
        "    {%- endif %}\n"
        "{%- endif %}\n"
    )

    def __init__(self, enable_thinking: bool = True, **kwargs):
        """
        Initializes the MiniCPM-V-4.6 Handler.

        Args:
            enable_thinking (bool): Controls whether to open a `<think>` block for reasoning.
                                    Defaults to True in this handler.
        """
        self.enable_thinking = enable_thinking
        super().__init__(**kwargs)

    def __call__(self, **kwargs):
        """Apply MiniCPM-V 4.6 thinking and stop settings to the chat request."""
        # Inject the thinking variable into the Jinja environment
        self.extra_template_arguments["enable_thinking"] = self.enable_thinking

        # MiniCPM uses standard <|im_end|> ChatML stop formatting
        kwargs['stop'] = [self.MINICPM_PAD_TOKEN, self.MINICPM_EOS_TOKEN]

        if self.verbose:
            print(f"{self.log_prefix}(enable_thinking={self.enable_thinking}) - Start processing")

        return super().__call__(**kwargs)


class Gemma3ChatHandler(MTMDChatHandler):

    GEMMA3_BOI_TOKEN  = "<start_of_image>"
    GEMMA3_EOI_TOKEN = "<end_of_image>"
    GEMMA3_BOS_TOKEN = "<bos>"
    GEMMA3_EOS_TOKEN = "<eos>"

    CHAT_FORMAT = (
        "{% if messages[0]['role'] == 'system' %}"
        "{% set loop_messages = messages[1:] %}"
        "{% if messages[0]['content'] is string %}"
        "{% set first_user_prefix = messages[0]['content'] + '\n\n' %}"
        "{% else %}"
        "{% set first_user_prefix = messages[0]['content'][0]['text'] + '\n\n' %}"
        "{% endif %}"
        "{% else %}"
        "{% set loop_messages = messages %}"
        "{% set first_user_prefix = '' %}"
        "{% endif %}"

        "{% for message in loop_messages %}"
        "{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
        "{{ raise_exception(\"Conversation roles must alternate user/assistant/user/assistant/...\") }}"
        "{% endif %}"

        "{% if message['role'] == 'assistant' %}"
        "{% set role = 'model' %}"
        "{% else %}"
        "{% set role = message['role'] %}"
        "{% endif %}"

        "{{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else '') }}"

        "{% if message['content'] is string %}"
        "{{ message['content'] | trim }}"
        "{% elif message['content'] is iterable %}"
        "{% for item in message['content'] %}"
        "{% if item['type'] == 'image_url' and item['image_url'] is string %}"
        "{{ '<start_of_image>' + item['image_url'] + '<end_of_image>' }}"
        "{% elif item['type'] == 'image_url' and item['image_url'] is mapping %}"
        "{{ '<start_of_image>' + item['image_url']['url'] + '<end_of_image>' }}"
        "{% elif item['type'] == 'text' %}"
        "{{ item['text'] | trim }}"
        "{% endif %}"
        "{% endfor %}"
        "{% else %}"
        "{{ raise_exception('Invalid content type') }}"
        "{% endif %}"

        "<end_of_turn>\n"
        "{% endfor %}"

        "{% if add_generation_prompt %}"
        "<start_of_turn>model\n"
        "{% endif %}"
    )


class Gemma4ChatHandler(MTMDChatHandler):
    """
    Handler for Gemma 4 models.

    Note on `enable_thinking`:
        The `enable_thinking` toggle is currently ONLY supported by Gemma4 31B and 26BA4B models.
        It is NOT supported by Gemma4 E2B and E4B models.

    [Important Note for Audio Processing!]
        It is recommended to use BF16 mmproj for Gemma4 E2B and E4B models.
        Other quantizations are known to have degraded performance;
        ref comment: https://github.com/ggml-org/llama.cpp/pull/21421#issuecomment-4230306463
    """

    # The special token in Gemma 4
    GEMMA4_BOI_TOKEN  = "<|image>"
    GEMMA4_EOI_TOKEN = "<image|>"
    GEMMA4_BOA_TOKEN  = "<|audio>"
    GEMMA4_EOA_TOKEN = "<audio|>"
    GEMMA4_BOS_TOKEN = "<bos>"
    GEMMA4_EOS_TOKEN = "<eos>"
    GEMMA4_SOT_TOKEN = "<|turn>"
    GEMMA4_EOT_TOKEN = "<turn|>"
    GEMMA4_SOC_TOKEN = "<|channel>"
    GEMMA4_EOC_TOKEN = "<channel|>"
    GEMMA4_STC_TOKEN = "<|tool_call>"
    GEMMA4_ETC_TOKEN = "<tool_call|>"
    GEMMA4_STD_TOKEN = "<|tool>"
    GEMMA4_ETD_TOKEN = "<tool|>"
    GEMMA4_STR_TOKEN = "<|tool_response>"
    GEMMA4_ETR_TOKEN = "<tool_response|>"

    CHAT_FORMAT = (
        "{%- macro format_parameters(properties, required, filter_keys=false) -%}\n"
        "    {%- set standard_keys = ['description', 'type', 'properties', 'required', 'nullable'] -%}\n"
        "    {%- set ns = namespace(found_first=false) -%}\n"
        "    {%- for key, value in properties | dictsort -%}\n"
        "        {%- set add_comma = false -%}\n"
        "        {%- if not filter_keys or key not in standard_keys -%}\n"
        "            {%- if ns.found_first %},{% endif -%}\n"
        "            {%- set ns.found_first = true -%}\n"
        "            {{ key }}:{\n"
        "            {%- if value['description'] -%}\n"
        "                description:<|\"|>{{ value['description'] }}<|\"|>\n"
        "                {%- set add_comma = true -%}\n"
        "            {%- endif -%}\n"
        "            {%- if value['type'] | upper == 'STRING' -%}\n"
        "                {%- if value['enum'] -%}\n"
        "                    {%- if add_comma %},{%- else -%} {%- set add_comma = true -%} {% endif -%}\n"
        "                    enum:{{ format_argument(value['enum']) }}\n"
        "                {%- endif -%}\n"
        "            {%- elif value['type'] | upper == 'ARRAY' -%}\n"
        "                {%- if value['items'] is mapping and value['items'] -%}\n"
        "                    {%- if add_comma %},{%- else -%} {%- set add_comma = true -%} {% endif -%}\n"
        "                    items:{\n"
        "                    {%- set ns_items = namespace(found_first=false) -%}\n"
        "                    {%- for item_key, item_value in value['items'] | dictsort -%}\n"
        "                        {%- if item_value is not none -%}\n"
        "                            {%- if ns_items.found_first %},{% endif -%}\n"
        "                            {%- set ns_items.found_first = true -%}\n"
        "                            {%- if item_key == 'properties' -%}\n"
        "                                properties:{\n"
        "                                {%- if item_value is mapping -%}\n"
        "                                    {{- format_parameters(item_value, value['items']['required'] | default([])) -}}\n"
        "                                {%- endif -%}\n"
        "                                }\n"
        "                            {%- elif item_key == 'required' -%}\n"
        "                                required:[\n"
        "                                {%- for req_item in item_value -%}\n"
        "                                    <|\"|>{{- req_item -}}<|\"|>\n"
        "                                    {%- if not loop.last %},{% endif -%}\n"
        "                                {%- endfor -%}\n"
        "                                ]\n"
        "                            {%- elif item_key == 'type' -%}\n"
        "                                {%- if item_value is string -%}\n"
        "                                    type:{{ format_argument(item_value | upper) }}\n"
        "                                {%- else -%}\n"
        "                                    type:{{ format_argument(item_value | map('upper') | list) }}\n"
        "                                {%- endif -%}\n"
        "                            {%- else -%}\n"
        "                                {{ item_key }}:{{ format_argument(item_value) }}\n"
        "                            {%- endif -%}\n"
        "                        {%- endif -%}\n"
        "                    {%- endfor -%}\n"
        "                    }\n"
        "                {%- endif -%}\n"
        "            {%- endif -%}\n"
        "            {%- if value['nullable'] %}\n"
        "                {%- if add_comma %},{%- else -%} {%- set add_comma = true -%} {% endif -%}\n"
        "                nullable:true\n"
        "            {%- endif -%}\n"
        "            {%- if value['type'] | upper == 'OBJECT' -%}\n"
        "                {%- if value['properties'] is defined and value['properties'] is mapping -%}\n"
        "                    {%- if add_comma %},{%- else -%} {%- set add_comma = true -%} {% endif -%}\n"
        "                    properties:{\n"
        "                    {{- format_parameters(value['properties'], value['required'] | default([])) -}}\n"
        "                    }\n"
        "                {%- elif value is mapping -%}\n"
        "                    {%- if add_comma %},{%- else -%} {%- set add_comma = true -%} {% endif -%}\n"
        "                    properties:{\n"
        "                    {{- format_parameters(value, value['required'] | default([]), filter_keys=true) -}}\n"
        "                    }\n"
        "                {%- endif -%}\n"
        "                {%- if value['required'] -%}\n"
        "                    {%- if add_comma %},{%- else -%} {%- set add_comma = true -%} {% endif -%}\n"
        "                    required:[\n"
        "                    {%- for item in value['required'] | default([]) -%}\n"
        "                        <|\"|>{{- item -}}<|\"|>\n"
        "                        {%- if not loop.last %},{% endif -%}\n"
        "                    {%- endfor -%}\n"
        "                    ]\n"
        "                {%- endif -%}\n"
        "            {%- endif -%}\n"
        "            {%- if add_comma %},{%- else -%} {%- set add_comma = true -%} {% endif -%}\n"
        "            type:<|\"|>{{ value['type'] | upper }}<|\"|>}\n"
        "        {%- endif -%}\n"
        "    {%- endfor -%}\n"
        "{%- endmacro -%}\n"
        "{%- macro format_function_declaration(tool_data) -%}\n"
        "    declaration:{{- tool_data['function']['name'] -}}{description:<|\"|>{{- tool_data['function']['description'] -}}<|\"|>\n"
        "    {%- set params = tool_data['function']['parameters'] -%}\n"
        "    {%- if params -%}\n"
        "        ,parameters:{\n"
        "        {%- if params.get('properties') -%}\n"
        "            properties:{ {{- format_parameters(params['properties'], params['required']) -}} },\n"
        "        {%- endif -%}\n"
        "        {%- if params.get('required') -%}\n"
        "            required:[\n"
        "            {%- for item in params['required'] -%}\n"
        "                <|\"|>{{- item -}}<|\"|>\n"
        "                {{- ',' if not loop.last -}}\n"
        "            {%- endfor -%}\n"
        "            ],\n"
        "        {%- endif -%}\n"
        "        {%- if params.get('type') -%}\n"
        "            type:<|\"|>{{- params['type'] | upper -}}<|\"|>}\n"
        "        {%- endif -%}\n"
        "    {%- endif -%}\n"
        "    {%- if 'response' in tool_data['function'] -%}\n"
        "        {%- set response_declaration = tool_data['function']['response'] -%}\n"
        "        ,response:{\n"
        "        {%- if response_declaration['description'] -%}\n"
        "            description:<|\"|>{{- response_declaration['description'] -}}<|\"|>,\n"
        "        {%- endif -%}\n"
        "        {%- if response_declaration['type'] | upper == 'OBJECT' -%}\n"
        "            type:<|\"|>{{- response_declaration['type'] | upper -}}<|\"|>}\n"
        "        {%- endif -%}\n"
        "    {%- endif -%}\n"
        "    }\n"
        "{%- endmacro -%}\n"
        "{%- macro format_argument(argument, escape_keys=True) -%}\n"
        "    {%- if argument is none -%}\n"
        "        {{- 'null' -}}\n"
        "    {%- elif argument is string -%}\n"
        "        {{- '<|\"|>' + argument + '<|\"|>' -}}\n"
        "    {%- elif argument is boolean -%}\n"
        "        {{- 'true' if argument else 'false' -}}\n"
        "    {%- elif argument is mapping -%}\n"
        "        {{- '{' -}}\n"
        "        {%- set ns = namespace(found_first=false) -%}\n"
        "        {%- for key, value in argument | dictsort -%}\n"
        "            {%- if ns.found_first %},{% endif -%}\n"
        "            {%- set ns.found_first = true -%}\n"
        "            {%- if escape_keys -%}\n"
        "                {{- '<|\"|>' + key + '<|\"|>' -}}\n"
        "            {%- else -%}\n"
        "                {{- key -}}\n"
        "            {%- endif -%}\n"
        "            :{{- format_argument(value, escape_keys=escape_keys) -}}\n"
        "        {%- endfor -%}\n"
        "        {{- '}' -}}\n"
        "    {%- elif argument is sequence -%}\n"
        "        {{- '[' -}}\n"
        "        {%- for item in argument -%}\n"
        "            {{- format_argument(item, escape_keys=escape_keys) -}}\n"
        "            {%- if not loop.last %},{% endif -%}\n"
        "        {%- endfor -%}\n"
        "        {{- ']' -}}\n"
        "    {%- else -%}\n"
        "        {{- argument -}}\n"
        "    {%- endif -%}\n"
        "{%- endmacro -%}\n"
        "{%- macro strip_thinking(text) -%}\n"
        "    {%- set ns = namespace(result='') -%}\n"
        "    {%- for part in text.split('<channel|>') -%}\n"
        "        {%- if '<|channel>' in part -%}\n"
        "            {%- set ns.result = ns.result + part.split('<|channel>')[0] -%}\n"
        "        {%- else -%}\n"
        "            {%- set ns.result = ns.result + part -%}\n"
        "        {%- endif -%}\n"
        "    {%- endfor -%}\n"
        "    {{- ns.result | trim -}}\n"
        "{%- endmacro -%}\n"
        "\n"
        "{%- macro format_tool_response_block(tool_name, response) -%}\n"
        "    {{- '<|tool_response>' -}}\n"
        "    {%- if response is mapping -%}\n"
        "        {{- 'response:' + tool_name + '{' -}}\n"
        "        {%- for key, value in response | dictsort -%}\n"
        "            {{- key -}}:{{- format_argument(value, escape_keys=False) -}}\n"
        "            {%- if not loop.last %},{% endif -%}\n"
        "        {%- endfor -%}\n"
        "        {{- '}' -}}\n"
        "    {%- else -%}\n"
        "        {{- 'response:' + tool_name + '{value:' + format_argument(response, escape_keys=False) + '}' -}}\n"
        "    {%- endif -%}\n"
        "    {{- '<tool_response|>' -}}\n"
        "{%- endmacro -%}\n"
        "\n"
        "{#- ===== SETUP ===== -#}"
        "{%- set ns = namespace(prev_message_type=None) -%}\n"
        "{%- set loop_messages = messages -%}\n"
        "{%- set enable_thinking = enable_thinking | default(false) -%}\n"
        "{%- set preserve_thinking = preserve_thinking | default(false) -%}\n"
        "{{- bos_token -}}\n"
        "{#- Handle System/Tool Definitions Block -#}\n"
        "{%- if enable_thinking or tools or (messages and messages[0]['role'] in ['system', 'developer']) -%}\n"
        "    {{- '<|turn>system\\n' -}}\n"
        "    {#- Inject Thinking token at the very top of the FIRST system turn -#}\n"
        "    {%- if enable_thinking -%}\n"
        "        {{- '<|think|>\\n' -}}\n"
        "        {%- set ns.prev_message_type = 'think' -%}\n"
        "    {%- endif -%}\n"
        "    {%- if messages and messages[0]['role'] in ['system', 'developer'] -%}\n"
        "        {%- if messages[0]['content'] is string -%}\n"
        "            {{- messages[0]['content'] | trim -}}\n"
        "        {%- elif messages[0]['content'] is sequence -%}\n"
        "            {%- for item in messages[0]['content'] -%}\n"
        "                {{- item['text'] | trim + ' '-}}\n"
        "            {%- endfor -%}\n"
        "        {%- endif -%}\n"
        "        {%- set loop_messages = messages[1:] -%}\n"
        "    {%- endif -%}\n"
        "    {%- if tools -%}\n"
        "        {%- for tool in tools %}\n"
        "            {{- '<|tool>' -}}\n"
        "            {{- format_function_declaration(tool) | trim -}}\n"
        "            {{- '<tool|>' -}}\n"
        "        {%- endfor %}\n"
        "        {%- set ns.prev_message_type = 'tool' -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<turn|>\\n' -}}\n"
        "{%- endif %}\n"
        "\n"
        "{#- Pre-scan: find last user message index for reasoning guard -#}\n"
        "{%- set ns_turn = namespace(last_user_idx=-1) -%}\n"
        "{%- for i in range(loop_messages | length) -%}\n"
        "    {%- if loop_messages[i]['role'] == 'user' -%}\n"
        "        {%- set ns_turn.last_user_idx = i -%}\n"
        "    {%- endif -%}\n"
        "{%- endfor -%}\n"
        "\n"
        "{#- Loop through messages -#}\n"
        "{%- for message in loop_messages -%}\n"
        "    {%- if message['role'] != 'tool' -%}\n"
        "    {%- set ns.prev_message_type = None -%}\n"
        "    {%- set role = 'model' if message['role'] == 'assistant' else message['role'] -%}\n"
        "{#- Detect continuation using tracked state — O(1) instead of O(n) backward scan -#}\n"
        "{%- set continue_same_model_turn = (role == 'model' and ns.prev_non_tool_role == 'assistant') -%}\n"
        "    {%- if not continue_same_model_turn -%}\n"
        "        {{- '<|turn>' + role + '\\n' }}\n"
        "    {%- endif -%}\n"
        "\n"
        "    {#- Render reasoning/reasoning_content as thinking channel -#}\n"
        "    {%- set thinking_text = message.get('reasoning') or message.get('reasoning_content') -%}\n"
        "    {%- set thinking_gate = (loop.index0 > ns_turn.last_user_idx) or (preserve_thinking and message.get('tool_calls')) -%}\n"
        "    {%- if thinking_text and thinking_gate -%}\n"
        "        {{- '<|channel>thought\n' + thinking_text + '\n<channel|>' -}}\n"
        "    {%- endif -%}\n"
        "\n"
        "            {%- if message.get('tool_calls') -%}\n"
        "                {%- for tool_call in message.get('tool_calls') -%}\n"
        "                    {%- set function = tool_call['function'] -%}\n"
        "                    {{- '<|tool_call>call:' + function['name'] + '{' -}}\n"
        "                    {%- if function['arguments'] is mapping -%}\n"
        "                        {%- set ns_args = namespace(found_first=false) -%}\n"
        "                        {%- for key, value in function['arguments'] | dictsort -%}\n"
        "                            {%- if ns_args.found_first %},{% endif -%}\n"
        "                            {%- set ns_args.found_first = true -%}\n"
        "                            {{- key -}}:{{- format_argument(value, escape_keys=False) -}}\n"
        "                        {%- endfor -%}\n"
        "                    {%- elif function['arguments'] is none -%}\n"
        "                    {%- else -%}\n"
        "                        {{- raise_exception(\n"
        "                            \"chat_template: tool_calls[].function.arguments must be a \"\n"
        "                            \"JSON object (mapping), not a string. Deserialize arguments \"\n"
        "                            \"before passing to the template.\"\n"
        "                        ) -}}\n"
        "                    {%- endif -%}\n"
        "                    {{- '}<tool_call|>' -}}\n"
        "                {%- endfor -%}\n"
        "                {%- set ns.prev_message_type = 'tool_call' -%}\n"
        "            {%- endif -%}\n"
        "\n"
        "            {%- set ns_tr_out = namespace(flag=false) -%}\n"
        "            {%- if message.get('tool_responses') -%}\n"
        "                {#- Legacy: tool_responses embedded on the assistant message (Google/Gemma native) -#}\n"
        "                {%- for tool_response in message.get('tool_responses') -%}\n"
        "                    {{- format_tool_response_block(tool_response['name'] | default('unknown', true), tool_response['response']) -}}\n"
        "                    {%- set ns_tr_out.flag = true -%}\n"
        "                    {%- set ns.prev_message_type = 'tool_response' -%}\n"
        "                {%- endfor -%}\n"
        "            {%- elif message.get('tool_calls') -%}\n"
        "                {#- OpenAI Chat Completions: forward-scan consecutive role:tool messages -#}\n"
        "                {%- set ns_tool_scan = namespace(stopped=false) -%}\n"
        "                {%- for k in range(loop.index0 + 1, loop_messages | length) -%}\n"
        "                    {%- if ns_tool_scan.stopped -%}\n"
        "                    {%- elif loop_messages[k]['role'] != 'tool' -%}\n"
        "                        {%- set ns_tool_scan.stopped = true -%}\n"
        "                    {%- else -%}\n"
        "                        {%- set follow = loop_messages[k] -%}\n"
        "                        {#- Resolve tool_call_id to function name -#}\n"
        "                        {%- set ns_tname = namespace(name=follow.get('name') or 'unknown') -%}\n"
        "                        {%- for tc in message.get('tool_calls') -%}\n"
        "                            {%- if tc.get('id') == follow.get('tool_call_id') -%}\n"
        "                                {%- set ns_tname.name = tc['function']['name'] -%}\n"
        "                            {%- endif -%}\n"
        "                        {%- endfor -%}\n"
        "                        {#- Handle content as string or content-parts array -#}\n"
        "                        {%- set tool_body = follow.get('content') -%}\n"
        "                        {%- if tool_body is string -%}\n"
        "                            {{- format_tool_response_block(ns_tname.name, tool_body) -}}\n"
        "                        {%- elif tool_body is sequence and tool_body is not string -%}\n"
        "                            {%- set ns_txt = namespace(s='') -%}\n"
        "                            {%- for part in tool_body -%}\n"
        "                                {%- if part.get('type') == 'text' -%}\n"
        "                                    {%- set ns_txt.s = ns_txt.s + (part.get('text') | default('')) -%}\n"
        "                                {%- endif -%}\n"
        "                            {%- endfor -%}\n"
        "                            {{- format_tool_response_block(ns_tname.name, ns_txt.s) -}}\n"
        "                            {%- for part in tool_body -%}\n"
        "                                {%- if part.get('type') in ['image', 'image_url'] -%}\n"
        "                                    {%- if part.get('type') == 'image_url' -%}\n"
        "                                        {%- set url_val = part['image_url'] if part['image_url'] is string else part['image_url']['url'] -%}\n"
        "                                        {{- '<|image|>' + url_val -}}\n"
        "                                    {%- elif part.get('type') == 'image' -%}\n"
        "                                        {%- set url_val = part['image'] if part['image'] is string else part['image']['url'] -%}\n"
        "                                        {{- '<|image|>' + url_val -}}\n"
        "                                    {%- endif -%}\n"
        "                                {%- elif part.get('type') in ['audio_url', 'input_audio'] -%}\n"
        "                                    {%- if part.get('type') == 'audio_url' -%}\n"
        "                                        {%- set audio_val = part['audio_url'] if part['audio_url'] is string else part['audio_url']['url'] -%}\n"
        "                                        {{- '<|audio|>' + audio_val -}}\n"
        "                                    {%- elif part.get('type') == 'input_audio' -%}\n"
        "                                        {%- set audio_val = part['input_audio'] if part['input_audio'] is string else ('data:audio/' + part['input_audio']['format'] + ';base64,' + part['input_audio']['data']) -%}\n"
        "                                        {{- '<|audio|>' + audio_val -}}\n"
        "                                    {%- endif -%}\n"
        "                                {%- elif part.get('type') in ['video', 'video_url'] -%}\n"
        "                                    {%- if part.get('type') == 'video_url' -%}\n"
        "                                        {%- set video_val = part['video_url'] if part['video_url'] is string else part['video_url']['url'] -%}\n"
        "                                        {{- '<|video|>' + video_val -}}\n"
        "                                    {%- elif part.get('type') == 'video' -%}\n"
        "                                        {%- set video_val = part['video'] if part['video'] is string else part['video']['url'] -%}\n"
        "                                        {{- '<|video|>' + video_val -}}\n"
        "                                    {%- endif -%}\n"
        "                                {%- endif -%}\n"
        "                            {%- endfor -%}\n"
        "                        {%- else -%}\n"
        "                            {{- format_tool_response_block(ns_tname.name, tool_body) -}}\n"
        "                        {%- endif -%}\n"
        "                        {%- set ns_tr_out.flag = true -%}\n"
        "                        {%- set ns.prev_message_type = 'tool_response' -%}\n"
        "                    {%- endif -%}\n"
        "                {%- endfor -%}\n"
        "            {%- endif -%}\n"
        "\n"
        "            {%- set captured_content -%}\n"
        "            {%- if message.get('content') is string -%}\n"
        "                {%- if role == 'model' -%}\n"
        "                    {{- strip_thinking(message['content']) -}}\n"
        "                {%- else -%}\n"
        "                    {{- message['content'] | trim -}}\n"
        "                {%- endif -%}\n"
        "            {%- elif message.get('content') is sequence -%}\n"
        "                {%- for item in message['content'] -%}\n"
        "                    {%- if item.get('type') == 'text' -%}\n"
        "                        {%- if role == 'model' -%}\n"
        "                            {{- strip_thinking(item['text']) -}}\n"
        "                        {%- else -%}\n"
        "                            {{- item['text'] | trim -}}\n"
        "                        {%- endif -%}\n"
        "                    {%- elif item.get('type') in ['image', 'image_url'] -%}\n"
        "                        {%- if item.get('type')== 'image_url' -%}\n"
        "                            {%- set url_val = item['image_url'] if item['image_url'] is string else item['image_url']['url'] -%}\n"
        "                            {{- '<|image|>' + url_val -}}\n"
        "                        {%- elif item.get('type') == 'image' -%}\n"
        "                            {%- set url_val = item['image'] if item['image'] is string else item['image']['url'] -%}\n"
        "                            {{- '<|image|>' + url_val -}}\n"
        "                        {%- endif -%}\n"
        "                    {%- elif item.get('type') in ['audio_url', 'input_audio'] -%}\n"
        "                        {%- if item.get('type') == 'audio_url' -%}\n"
        "                            {%- set audio_val = item['audio_url'] if item['audio_url'] is string else item['audio_url']['url'] -%}\n"
        "                            {{- '<|audio|>' + audio_val -}}\n"
        "                        {%- elif item.get('type') == 'input_audio' -%}\n"
        "                            {%- set audio_val = item['input_audio'] if item['input_audio'] is string else ('data:audio/' + item['input_audio']['format'] + ';base64,' + item['input_audio']['data']) -%}\n"
        "                            {{- '<|audio|>' + audio_val -}}\n"
        "                        {%- endif -%}\n"
        "                    {%- elif item.get('type') in ['video', 'video_url'] -%}\n"
        "                        {%- if item.get('type') == 'video_url' -%}\n"
        "                            {%- set video_val = item['video_url'] if item['video_url'] is string else item['video_url']['url'] -%}\n"
        "                            {{- '<|video|>' + video_val -}}\n"
        "                        {%- elif item.get('type') == 'video' -%}\n"
        "                            {%- set video_val = item['video'] if item['video'] is string else item['video']['url'] -%}\n"
        "                            {{- '<|video|>' + video_val -}}\n"
        "                        {%- endif -%}\n"
        "                    {%- endif -%}\n"
        "                {%- endfor -%}\n"
        "            {%- endif -%}\n"
        "            {%- endset -%}\n"
        "\n"
        "            {{- captured_content -}}\n"
        "            {%- set has_content = captured_content | trim | length > 0 -%}\n"
        "\n"
        "        {#- Forward-scan: find next non-tool message role for continuation detection -#}\n"
        "        {%- set next_nt = namespace(role=None, found=false) -%}\n"
        "        {%- for j in range(loop.index0 + 1, loop_messages | length) -%}\n"
        "            {%- if not next_nt.found -%}\n"
        "                {%- if loop_messages[j]['role'] != 'tool' -%}\n"
        "                    {%- set next_nt.role = loop_messages[j]['role'] -%}\n"
        "                    {%- set next_nt.found = true -%}\n"
        "                {%- endif -%}\n"
        "            {%- endif -%}\n"
        "        {%- endfor -%}\n"

        "        {%- set continues_into_next = (\n"
        "            role == 'model'\n"
        "            and next_nt.role == 'assistant'\n"
        "            and (not message.get('tool_calls') or ns_tr_out.flag)\n"
        "        ) -%}\n"
        "\n"
        "        {%- if ns.prev_message_type == 'tool_call' and not ns_tr_out.flag -%}\n"
        "            {{- '<|tool_response>' -}}\n"
        "        {%- elif continues_into_next -%}\n"
        "        {%- elif not (ns_tr_out.flag and not has_content and not next_nt.found) -%}\n"
        "            {{- '<turn|>\\n' -}}\n"
        "        {%- endif -%}\n"
        "\n"
        "    {#- Track previous non-tool role for next iteration (avoids O(n) backward scan) -#}\n"
        "    {%- set ns.prev_non_tool_role = message['role'] -%}\n"
        "    {%- endif -%}\n"
        "{%- endfor -%}\n"
        "\n"
        "{%- if add_generation_prompt -%}\n"
        "    {%- if ns.prev_message_type != 'tool_response' and ns.prev_message_type != 'tool_call' -%}\n"
        "        {{- '<|turn>model\n' -}}\n"
        "        {%- if not enable_thinking -%}\n"
        "            {{- '<|channel>thought\n<channel|>' -}}\n"
        "        {%- endif -%}\n"
        "    {%- elif ns.prev_message_type == 'tool_response' and enable_thinking -%}\n"
        "        {{- '<|channel>thought\n' -}}\n"
        "    {%- endif -%}\n"
        "{%- endif -%}\n"
    )

    def __init__(self, enable_thinking: bool = True, **kwargs):
        """
        Initializes the Gemma 4 Handler.

        Args:
            enable_thinking (bool): Controls whether the <|think|> tag is injected and
                                    manages <|channel>thought behavior.
                                    Note: ONLY supported on Gemma4 31B and 26BA4B models.
                                    NOT supported on Gemma4 E2B and E4B models.
        """
        self.enable_thinking = enable_thinking
        super().__init__(**kwargs)

    def __call__(self, **kwargs):
        """Generate a Gemma 4 response using its thinking setting and stop tokens."""
        # Inject the thinking variable into the Jinja environment
        self.extra_template_arguments["enable_thinking"] = self.enable_thinking

        # Set the stop token based on Gemma 4's format (<turn|>)
        # generation_config.json:   "eos_token_id": [1, 106, 50]
        kwargs['stop'] = [self.GEMMA4_EOS_TOKEN, self.GEMMA4_EOT_TOKEN, self.GEMMA4_STR_TOKEN]

        if self.verbose:
            print(f"{self.log_prefix}(enable_thinking={self.enable_thinking}) - Start processing")

        return super().__call__(**kwargs)


class GLM41VChatHandler(MTMDChatHandler):
    # Note: Make sure the GGUF files of your converted model and mmproj are F16 or F32.

    GLM41V_EOS_TOKEN = "<|endoftext|>"
    GLM41V_PAD_TOKEN = "<|endoftext|>"
    GLM41V_IMAGE_START_TOKEN = "<|begin_of_image|>"
    GLM41V_IMAGE_END_TOKEN = "<|end_of_image|>"

    CHAT_FORMAT = (
        "[gMASK]<sop>\n"
        "{%- for msg in messages -%}"
            "{%- if msg.role == 'system' -%}"
                "<|system|>\n{{ msg.content }}{{ GLM41V_EOS_TOKEN }}"
            "{%- elif msg.role == 'user' -%}"
                "<|user|>\n"
                "{%- if msg.content is string -%}"
                    "{{ msg.content }}"
                "{%- else -%}"
                    "{%- for item in msg.content -%}"
                        "{%- if item.type == 'image_url' or 'image_url' in item -%}"
                            "<|begin_of_image|>"
                            "{%- if item.image_url is string -%}"
                                "{{- item.image_url -}}"
                            "{%- else -%}"
                                "{{- item.image_url.url -}}"
                            "{%- endif -%}"
                            "<|end_of_image|>"
                        "{%- elif item.type == 'text' -%}"
                            "{{ item.text }}"
                        "{%- endif -%}"
                    "{%- endfor -%}"
                "{%- endif -%}{{ GLM41V_EOS_TOKEN }}"
            "{%- elif msg.role == 'assistant' -%}"
                "{%- if msg.metadata -%}"
                    "<|assistant|>{{ msg.metadata }}\n{{ msg.content }}{{ GLM41V_EOS_TOKEN }}"
                "{%- else -%}"
                    "<|assistant|>\n{{ msg.content }}{{ GLM41V_EOS_TOKEN }}"
                "{%- endif -%}"
            "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
            "<|assistant|>\n"
        "{%- endif -%}"
    )

    def __call__(self, **kwargs):
        """Apply GLM-4.1V end-of-answer and role stop tokens before generation."""
        self.extra_template_arguments["GLM41V_EOS_TOKEN"] = self.GLM41V_EOS_TOKEN
        # https://huggingface.co/zai-org/GLM-4.1V-9B-Thinking/blob/main/generation_config.json
        stop_tokens = [self.GLM41V_EOS_TOKEN, "<|user|>", "<|observation|>", "</answer>"] # Stop token patch
        kwargs['stop'] = stop_tokens

        if self.verbose:
            print(f"{self.log_prefix} - Start processing")

        # Use parent implementation
        return super().__call__(**kwargs)


class GLM46VChatHandler(MTMDChatHandler):
    GLM46V_EOS_TOKEN = "<|endoftext|>"
    GLM46V_PAD_TOKEN = "<|endoftext|>"
    GLM46V_IMAGE_START_TOKEN = "<|begin_of_image|>"
    GLM46V_IMAGE_END_TOKEN = "<|end_of_image|>"

    CHAT_FORMAT = (
        "[gMASK]<sop>"
        "{%- if tools -%}"
            "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            "{%- for tool in tools -%}"
                "{{ tool | tojson(ensure_ascii=False) }}\n"
            "{%- endfor -%}"
            "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n"
            "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n...\n</tool_call>"
        "{%- endif -%}"

        "{%- for m in messages -%}"
            "{%- if m.role == 'system' -%}"
                "<|system|>\n{{ m.content }}"
            "{%- elif m.role == 'user' -%}"
                "<|user|>\n"
                "{%- if m.content is string -%}"
                    "{{ m.content }}"
                "{%- else -%}"
                    "{%- for item in m.content -%}"
                        "{%- if item.type == 'image_url' or 'image_url' in item -%}"
                            "<|begin_of_image|>"
                            "{%- if item.image_url is string -%}"
                                "{{- item.image_url -}}"
                            "{%- else -%}"
                                "{{- item.image_url.url -}}"
                            "{%- endif -%}"
                            "<|end_of_image|>"
                        "{%- elif item.type == 'text' -%}"
                            "{{ item.text }}"
                        "{%- endif -%}"
                    "{%- endfor -%}"
                "{%- endif -%}"
                # If enable_thinking is disabled, insert `/nothink` according to the source code logic.
                "{{ '/nothink' if not enable_thinking else '' }}"
            "{%- elif m.role == 'assistant' -%}"
                "<|assistant|>"
                "{%- if enable_thinking -%}"
                    "{%- set reasoning = m.reasoning_content if m.reasoning_content is string else '' -%}"
                    "\n<think>{{ reasoning.strip() }}</think>"
                "{%- else -%}"
                    "\n<think></think>"
                "{%- endif -%}"
                "{{ '\n' + m.content.strip() if m.content.strip() else '' }}"
            "{%- endif -%}"
            "{{ GLM46V_EOS_TOKEN }}"
        "{%- endfor -%}"

        "{%- if add_generation_prompt -%}"
            "<|assistant|>\n"
            "{{ '<think>' if enable_thinking else '<think></think>\n' }}"
        "{%- endif -%}"
    )

    def __init__(self, enable_thinking: bool = True, **kwargs):
        """
        Configure the GLM-4.6V thinking mode.
        Parameters:
        - enable_thinking (bool): Whether to enable the model's think process. The default is True.
        """
        self.enable_thinking = enable_thinking
        super().__init__(**kwargs)

    def __call__(self, **kwargs):
        """Apply GLM-4.6V thinking and stop settings before generation."""
        self.extra_template_arguments["enable_thinking"] = self.enable_thinking
        self.extra_template_arguments["GLM46V_EOS_TOKEN"] = self.GLM46V_EOS_TOKEN

        # https://huggingface.co/zai-org/GLM-4.6V-Flash/blob/main/generation_config.json
        kwargs['stop'] = [self.GLM46V_EOS_TOKEN, "<|user|>", "<|observation|>", "<|code_middle|>"] # Stop token patch

        if self.verbose:
            print(f"{self.log_prefix}(enable_thinking={self.enable_thinking}) - Start processing")

        return super().__call__(**kwargs)


class GraniteDoclingChatHandler(MTMDChatHandler):
    """
    Handler for Granite-Docling models.

    Format(512x512): <loc_xmin><loc_ymin><loc_xmax><loc_ymax>Content

    Note(JamePeng): The GGUF files for Model and MMPROJ should be BF16 version !!!
                    Since the model does not have special tokens for the start and end of an image,
                    it is recommended to process only one image at a time.
                    You can iterate through the images individually for recognition.

    """
    GRANITE_BOS_TOKEN = "<|start_of_role|>"
    GRANITE_EOS_TOKEN = "<|end_of_text|>"
    GRANITE_PAD_TOKEN = "<|end_of_text|>"
    GRANITE_IMAGE_TOKEN = "<image>"

    CHAT_FORMAT = (
        "{%- for message in messages -%}"
            "{{- '<|start_of_role|>' + message['role'] + '<|end_of_role|>' -}}"
            "{%- if message['content'] is string -%}"
                "{{- message['content'] -}}"
            "{%- else -%}"
                "{%- for part in message['content'] -%}"
                    "{%- if part['type'] == 'text' -%}"
                        "{{- part['text'] -}}"
                    "{%- elif part['type'] == 'image_url' -%}"
                        "{%- if part.image_url is string -%}"
                            "{{- part.image_url -}}"
                        "{%- else -%}"
                            "{{- part.image_url.url -}}"
                        "{%- endif -%}"
                    "{%- endif -%}"
                "{%- endfor -%}"
            "{%- endif -%}"
            "{{- '<|end_of_text|>\n' -}}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
            "{{- '<|start_of_role|>assistant' -}}"
            # Support the 'controls' parameter if present in generation arguments
            "{%- if controls -%}{{- ' ' + controls | tojson() -}}{%- endif -%}"
            "{{- '<|end_of_role|>' -}}"
        "{%- endif -%}"
    )

    def __init__(self, controls: dict = None, **kwargs):
        """
        Configure document controls for the Granite-Docling template.
        Args:
            controls (dict, optional): Operational parameters passed to the assistant role.

            The 'controls' parameter is used to guide the model's behavior or output format.
            Common examples for 'controls' include:
             - Document Parsing: {"mode": "document_parsing", "format": "json"}
        """
        self.controls = controls
        super().__init__(**kwargs)

    def __call__(self, **kwargs):
        """Apply document controls and the Granite-Docling stop token to the request."""
        # Inject controls into the template environment
        self.extra_template_arguments["controls"] = self.controls
        self.DEFAULT_SYSTEM_MESSAGE = None
        kwargs['stop'] = [self.GRANITE_EOS_TOKEN]

        if self.verbose:
            print(f"{self.log_prefix} - Start processing")


        return super().__call__(**kwargs)


class LFM2VLChatHandler(MTMDChatHandler):
    LFM2VL_BOS_TOKEN = "<|startoftext|>"
    LFM2VL_EOS_TOKEN = "<|im_end|>"
    LFM2VL_IMAGE_START_TOKEN = "<|image_start|>"
    LFM2VL_IMAGE_END_TOKEN = "<|image_end|>"

    CHAT_FORMAT = (
        "{%- for message in messages -%}"
            "{{ '<|im_start|>' + message['role'] + '\n' }}"
            "{%- if message['content'] is string -%}"
                "{{ message['content'] }}"
            "{%- else -%}"
                "{%- for content in message['content'] -%}"
                    "{%- if 'image_url' in content -%}"
                        "{%- if content.image_url is string -%}"
                            "<|image_start|>{{ content.image_url }}<|image_end|>"
                        "{%- else -%}"
                            "<|image_start|>{{ content.image_url.url }}<|image_end|>"
                        "{%- endif -%}"
                    "{%- elif content['type'] == 'text' -%}"
                        "{{ content['text'] }}"
                    "{%- endif -%}"
                "{%- endfor -%}"
            "{%- endif -%}"
            "{{ '<|im_end|>\n' }}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
            "{{ '<|im_start|>assistant\n' }}"
        "{%- endif -%}"
    )

    def __init__(self, image_min_tokens: int = -1, image_max_tokens: int = -1, **kwargs):
        """
        Configure image-token limits for the LFM2-VL projector.
        LiquidAI officially recommends configuring LFM2-VL with the following Vision parameters: min_image_tokens=64, max_image_tokens=256
        """
        self.image_min_tokens = image_min_tokens
        self.image_max_tokens = image_max_tokens
        super().__init__(image_min_tokens=self.image_min_tokens, image_max_tokens=self.image_max_tokens, **kwargs)

    def __call__(self, **kwargs):
        """Run the multimodal request with the LFM2-VL template."""

        if self.verbose:
            print(f"{self.log_prefix} - Start processing")

        return super().__call__(**kwargs)


class LFM25VLChatHandler(MTMDChatHandler):
    """
    Handler for LFM2.5-VL multimodal models.

    Note(JamePeng): The suggestion is to compress the input image to 512x512 pixels to achieve native resolution processing.
    """
    # Aligned with LFM2.5-VL tokenizer_config
    LFM25VL_BOS_TOKEN = "<|startoftext|>"
    LFM25VL_EOS_TOKEN = "<|im_end|>"
    LFM25VL_PAD_TOKEN = "<|pad|>"

    # Image specific tokens
    LFM25VL_IMAGE_TOKEN = "<image>"
    LFM25VL_IMAGE_START_TOKEN = "<|image_start|>"
    LFM25VL_IMAGE_END_TOKEN = "<|image_end|>"
    LFM25VL_IMAGE_THUMBNAIL = "<|img_thumbnail|>"

    CHAT_FORMAT = (
        "{{- bos_token -}}\n"
        "{%- set keep_past_thinking = keep_past_thinking | default(false) -%}\n"
        "{%- set ns = namespace(system_prompt='', content='') -%}\n"
        "{%- if messages[0]['role'] == 'system' -%}\n"
        "    {%- set ns.system_prompt = messages[0]['content'] -%}\n"
        "    {%- set messages = messages[1:] -%}\n"
        "{%- endif -%}\n"
        "{%- if tools -%}\n"
        "    {%- set ns.system_prompt = ns.system_prompt + ('\\n' if ns.system_prompt else '') + 'List of tools: [' -%}\n"
        "    {%- for tool in tools -%}\n"
        "        {%- if tool is not string -%}\n"
        "            {%- set tool = tool | tojson -%}\n"
        "        {%- endif -%}\n"
        "        {%- set ns.system_prompt = ns.system_prompt + tool -%}\n"
        "        {%- if not loop.last -%}\n"
        "            {%- set ns.system_prompt = ns.system_prompt + ', ' -%}\n"
        "        {%- endif -%}\n"
        "    {%- endfor -%}\n"
        "    {%- set ns.system_prompt = ns.system_prompt + ']' -%}\n"
        "{%- endif -%}\n"
        "{%- if ns.system_prompt -%}\n"
        "    {{- '<|im_start|>system\\n' + ns.system_prompt + '<|im_end|>\\n' -}}\n"
        "{%- endif -%}\n"
        "{%- set ns.last_assistant_index = -1 -%}\n"
        "{%- for message in messages -%}\n"
        "    {%- if message['role'] == 'assistant' -%}\n"
        "        {%- set ns.last_assistant_index = loop.index0 -%}\n"
        "    {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- for message in messages -%}\n"
        "    {{- '<|im_start|>' + message['role'] + '\\n' -}}\n"
        "    {%- set content = message['content'] -%}\n"
        "    {%- if content is not string -%}\n"
        "        {%- set ns.content = '' -%}\n"
        "        {#- MTMD-style Multimodal Injection (Audio stripped for VL model) -#}\n"
        "        {%- for item in content -%}\n"
        "            {%- if item['type'] == 'image_url' -%}\n"
        "                {%- set img_val = item['image_url'] if item['image_url'] is string else item['image_url']['url'] -%}\n"
        "                {%- set ns.content = ns.content + img_val -%}\n"
        "            {%- elif item['type'] == 'text' -%}\n"
        "                {%- set ns.content = ns.content + item['text'] -%}\n"
        "            {%- else -%}\n"
        "                {%- set ns.content = ns.content + (item | tojson) -%}\n"
        "            {%- endif -%}\n"
        "        {%- endfor -%}\n"
        "        {%- set content = ns.content -%}\n"
        "    {%- endif -%}\n"
        "    {%- if message['role'] == 'assistant' and not keep_past_thinking and loop.index0 != ns.last_assistant_index -%}\n"
        "        {%- if '</think>' in content -%}\n"
        "            {%- set content = content.split('</think>')[-1] | trim -%}\n"
        "        {%- endif -%}\n"
        "    {%- endif -%}\n"
        "    {{- content + '<|im_end|>\\n' -}}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}\n"
        "    {{- '<|im_start|>assistant\\n' -}}\n"
        "{%- endif -%}\n"
    )

    def __init__(self, keep_past_thinking: bool = False, **kwargs):
        """Configure whether LFM2.5-VL keeps prior thinking in the prompt."""
        self.keep_past_thinking = keep_past_thinking
        super().__init__(**kwargs)


    def __call__(self, **kwargs):
        """Apply LFM2.5-VL image-token limits and thinking-history settings."""
        if self.image_min_tokens > 256:
            if self.verbose:
                print(f"{self.log_prefix}: For LFM2.5-VL, using values higher than 256 for `image_min_tokens` could cause errors. Please reset it to between 64 and 256.")
            self.image_min_tokens = -1

        self.extra_template_arguments["keep_past_thinking"] = self.keep_past_thinking

        kwargs['stop'] = [self.LFM25VL_EOS_TOKEN]

        if self.verbose:
            print(f"{self.log_prefix}(keep_past_thinking={self.keep_past_thinking}) - Start processing")
        return super().__call__(**kwargs)


class PaddleOCRChatHandler(MTMDChatHandler):
    """
    Handler for PaddleOCR 1.5/1.6 multimodal models.
    """

    PADDLEOCR_CLS_TOKEN = "<|begin_of_sentence|>"
    PADDLEOCR_BOS_TOKEN = "<s>"
    PADDLEOCR_EOS_TOKEN = "</s>"
    PADDLEOCR_SEP_TOKEN = "<|end_of_sentence|>"
    PADDLEOCR_IMAGE_BOS_TOKEN = "<|IMAGE_START|>"
    PADDLEOCR_IMAGE_EOS_TOKEN = "<|IMAGE_END|>"

    CHAT_FORMAT = (
        "{%- if not add_generation_prompt is defined -%}{%- set add_generation_prompt = true -%}{%- endif -%}"
        "{%- if not cls_token is defined -%}{%- set cls_token = '" + PADDLEOCR_CLS_TOKEN + "' -%}{%- endif -%}"
        "{%- if not eos_token is defined -%}{%- set eos_token = '" + PADDLEOCR_EOS_TOKEN + "' -%}{%- endif -%}"

        "{{- cls_token -}}"
        "{%- for message in messages -%}"
            "{%- if message['role'] == 'user' -%}"
                "{{- 'User: ' -}}"

                # Robust parsing: Check if content is string or list
                "{%- if message['content'] is string -%}"
                    "{{- message['content'] -}}"
                "{%- else -%}"
                    # Pass 1: Render all images first
                    "{%- for content in message['content'] -%}"
                        "{%- if content['type'] == 'image_url' and 'image_url' in content -%}"
                            "{{- '<|IMAGE_START|>' -}}"
                                "{%- if content.image_url is string -%}"
                                    "{{- content.image_url -}}"
                                "{%- else -%}"
                                    "{{- content.image_url.url -}}"
                                "{%- endif -%}"
                            "{{- '<|IMAGE_END|>' -}}"
                        "{%- endif -%}"
                    "{%- endfor -%}"

                    # Pass 2: Render all text second
                    "{%- for content in message['content'] -%}"
                        "{%- if content['type'] == 'text' -%}"
                            "{{- content['text'] -}}"
                        "{%- endif -%}"
                    "{%- endfor -%}"
                "{%- endif -%}"
                "{{- '\\n' -}}"

            "{%- elif message['role'] == 'assistant' -%}"
                "{{- 'Assistant:\\n' -}}"
                "{%- if message['content'] is string -%}"
                    "{{- message['content'] -}}"
                "{%- else -%}"
                    "{%- for content in message['content'] -%}"
                        "{%- if content['type'] == 'text' -%}"
                            "{{- content['text'] -}}"
                        "{%- endif -%}"
                    "{%- endfor -%}"
                "{%- endif -%}"
                "{{- eos_token -}}"

            "{%- elif message['role'] == 'system' -%}"
                "{%- if message['content'] is string -%}"
                    "{{- message['content'] + '\\n' -}}"
                "{%- else -%}"
                    "{%- for content in message['content'] -%}"
                        "{%- if content['type'] == 'text' -%}"
                            "{{- content['text'] + '\\n' -}}"
                        "{%- endif -%}"
                    "{%- endfor -%}"
                "{%- endif -%}"
            "{%- endif -%}"
        "{%- endfor -%}"

        "{%- if add_generation_prompt -%}"
            "{{- 'Assistant:\\n' -}}"
        "{%- endif -%}"
    )

    def __init__(
        self,
        image_min_tokens: int = -1,
        image_max_tokens: int = -1,
        **kwargs
    ):
        """Configure the image-token limits for PaddleOCR requests."""
        self.image_min_tokens = image_min_tokens
        self.image_max_tokens = image_max_tokens
        super().__init__(
            image_min_tokens=self.image_min_tokens,
            image_max_tokens=self.image_max_tokens,
            **kwargs
        )

    def __call__(self, **kwargs):
        """Generate an OCR response using the PaddleOCR end token."""
        # Set the specific stop token defined in the PaddleOCR template
        kwargs['stop'] = [self.PADDLEOCR_EOS_TOKEN]

        if self.verbose:
            print(f"{self.log_prefix} - Start processing")

        return super().__call__(**kwargs)


class Qwen25VLChatHandler(MTMDChatHandler):

    QWEN25_VL_BOS_TOKEN = "<|endoftext|>"
    QWEN25_VL_PAD_TOKEN = "<|endoftext|>"
    QWEN25_VL_EOS_TOKEN = "<|im_end|>"

    # MTMD supplies vision boundaries for each image/frame chunk.
    CHAT_FORMAT = (
        "{% set image_count = namespace(value=0) %}"
        "{% for message in messages %}"
        "{% if loop.first and message['role'] != 'system' %}"
        "<|im_start|>system\n"
        "{{ self.DEFAULT_SYSTEM_MESSAGE }}<|im_end|>\n"
        "{% endif %}"
        "<|im_start|>{{ message['role'] }}\n"
        "{% if message['content'] is string %}"
        "{{ message['content'] }}<|im_end|>\n"
        "{% else %}"
        "{% for content in message['content'] %}"
        "{% if content['type'] == 'image_url' %}"
        "{% if content.image_url is string %}"
        "{% set image_count.value = image_count.value + 1 %}"
        "Picture {{ image_count.value }}: {{ content.image_url }}"
        "{% else %}"
        "{% set image_count.value = image_count.value + 1 %}"
        "Picture {{ image_count.value }}: {{ content.image_url.url }}"
        "{% endif %}"
        "{% elif content['type'] == 'text' %}"
        "{{ content['text'] }}"
        "{% endif %}"
        "{% endfor %}"
        "<|im_end|>\n"
        "{% endif %}"
        "{% endfor %}"
        "<|im_start|>assistant\n"
    )

    def __call__(self, **kwargs):
        """Generate a Qwen2.5-VL response with its end and padding stop tokens."""
        kwargs['stop'] = [self.QWEN25_VL_EOS_TOKEN, self.QWEN25_VL_PAD_TOKEN]

        if self.verbose:
            print(f"{self.log_prefix} - Start processing")

        # Use parent implementation
        return super().__call__(**kwargs)

class Qwen3ASRChatHandler(MTMDChatHandler):
    """
    Handler for Qwen 3 ASR (Automatic Speech Recognition) models.

    Features:
    - Highly specialized for Speech-to-Text tasks.
    - Aggregates all system text into a single cohesive system block.
    - Groups consecutive user audio in one turn and preserves assistant transcripts.
    - Leaves audio boundaries to MTMD.
    - Integrated MTMD-style URL and Base64 injection for input_audio and audio_url.
    """

    DEFAULT_SYSTEM_MESSAGE = """
    You are an advanced multilingual Speech-to-Text model. Accurately transcribe the audio into text in its original spoken language.
    You should ignore background noise, filler words, and stutters where possible, and format the final output with correct grammar and capitalization.
    """

    QWEN3_ASR_BOS_TOKEN = "<|im_start|>"
    QWEN3_ASR_PAD_TOKEN = "<|endoftext|>"
    QWEN3_ASR_EOS_TOKEN = "<|im_end|>"


    QWEN3_ASR_AUDIO_BOS_TOKEN = "<|audio_start|>"
    QWEN3_ASR_AUDIO_PAD_TOKEN = "<|audio_pad|>"
    QWEN3_ASR_AUDIO_EOS_TOKEN = "<|audio_end|>"
    _uses_qwen3_asr_output = True

    CHAT_FORMAT = (
        "{%- set ns = namespace(system_text='') -%}\n"
        "{%- for m in messages -%}\n"
        "    {%- if m.role == 'system' -%}\n"
        "        {%- if m.content is string -%}\n"
        "            {%- set ns.system_text = ns.system_text + m.content -%}\n"
        "        {%- else -%}\n"
        "            {%- for c in m.content -%}\n"
        "                {%- if c.type == 'text' and (c.text is defined) -%}\n"
        "                    {%- set ns.system_text = ns.system_text + c.text -%}\n"
        "                {%- endif -%}\n"
        "            {%- endfor -%}\n"
        "        {%- endif -%}\n"
        "    {%- endif -%}\n"
        "{%- endfor -%}\n"
        "\n"
        "{{- '<|im_start|>system\\n' + (ns.system_text if ns.system_text is string else '') + '<|im_end|>\\n' -}}\n"
        "{%- set ns2 = namespace(audio_tokens='', has_history=false) -%}\n"
        "{%- for m in messages -%}\n"
        "    {%- if m.role == 'assistant' -%}\n"
        "        {%- if ns2.audio_tokens -%}\n"
        "            {{- '<|im_start|>user\\n' + ns2.audio_tokens + '<|im_end|>\\n' -}}\n"
        "            {%- set ns2.audio_tokens = '' -%}\n"
        "        {%- endif -%}\n"
        "        {{- '<|im_start|>assistant\\n' -}}\n"
        "        {%- if m.reasoning_content is defined and m.reasoning_content -%}\n"
        "            {{- m.reasoning_content + '<asr_text>' -}}\n"
        "        {%- endif -%}\n"
        "        {{- (m.content or '') + '<|im_end|>\\n' -}}\n"
        "        {%- set ns2.has_history = true -%}\n"
        "    {%- elif m.role == 'user' and m.content is iterable and m.content is not string -%}\n"
        "        {%- for c in m.content -%}\n"
        "            {%- if c.type == 'audio' or ('audio' in c) or ('audio_url' in c) or c.type == 'input_audio' -%}\n"
        "                {#- MTMD Audio Injection -#}\n"
        "                {%- set audio_val = '' -%}\n"
        "                {%- if c.type == 'audio_url' or 'audio_url' in c -%}\n"
        "                    {%- set audio_val = c.audio_url if c.audio_url is string else c.audio_url.url -%}\n"
        "                {%- elif c.type == 'input_audio' or 'input_audio' in c -%}\n"
        "                    {%- set audio_val = c.input_audio if c.input_audio is string else ('data:audio/' + c.input_audio.format + ';base64,' + c.input_audio.data) -%}\n"
        "                {%- elif c.type == 'audio' or 'audio' in c -%}\n"
        "                    {%- set audio_val = c.audio if c.audio is string else c.audio.url -%}\n"
        "                {%- endif -%}\n"
        "                {%- set ns2.audio_tokens = ns2.audio_tokens + audio_val -%}\n"
        "            {%- endif -%}\n"
        "        {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "{%- endfor -%}\n"
        "\n"
        "{%- if ns2.audio_tokens or not ns2.has_history -%}\n"
        "    {{- '<|im_start|>user\\n' + ns2.audio_tokens + '<|im_end|>\\n' -}}\n"
        "{%- endif -%}\n"
        "{%- if add_generation_prompt -%}\n"
        "    {{- '<|im_start|>assistant\\n' -}}\n"
        "{%- endif -%}\n"
    )

    def __init__(self, **kwargs):
        """Initialize the Qwen3-ASR handler with its transcription template."""
        super().__init__(**kwargs)

    def __call__(self, **kwargs):
        """Transcribe audio with the Qwen3-ASR template and audio stop markers."""
        # Stop on the ASR audio padding and end markers.
        kwargs['stop'] = [self.QWEN3_ASR_AUDIO_PAD_TOKEN, self.QWEN3_ASR_AUDIO_EOS_TOKEN]

        if self.verbose:
            print(f"{self.log_prefix} - Start processing Qwen3-ASR (Audio Only)")

        return super().__call__(**kwargs)

class Qwen3VLChatHandler(MTMDChatHandler):

    QWEN3_VL_BOS_TOKEN = "<|endoftext|>"
    QWEN3_VL_PAD_TOKEN = "<|endoftext|>"
    QWEN3_VL_EOS_TOKEN = "<|im_end|>"

    # MTMD supplies vision boundaries for each image/frame chunk.
    CHAT_FORMAT = (
        "{%- set image_count = namespace(value=0) -%}"
        "{%- set video_count = namespace(value=0) -%}"

        "{%- macro render_content(content, do_vision_count) %}"
            "{%- if content is string %}"
                "{{- content }}"
            "{%- else %}"
                "{%- for item in content -%}"
                    " {%- if 'image' in item or 'image_url' in item or item.type == 'image' or item.type == 'image_url' %}"
                        "{%- if do_vision_count %}"
                            "{%- set image_count.value = image_count.value + 1 %}"
                        "{%- endif %}"
                        "{%- if add_vision_id -%}"
                            "{{- 'Picture ' -}}"
                            "{{- image_count.value | string -}}"
                            "{{- ': ' -}}"
                        "{%- endif -%}"
                        "{%- if 'image' in item -%}"
                            "{%- if item.image is string -%}"
                                "{{- item.image -}}"
                            "{%- else -%}"
                                "{{- item.image.url -}}"
                            "{%- endif -%}"
                        "{%- elif 'image_url' in item -%}"
                            "{%- if item.image_url is string -%}"
                                "{{- item.image_url -}}"
                            "{%- else -%}"
                                "{{- item.image_url.url -}}"
                            "{%- endif -%}"
                        "{%- endif -%}"
                    "{%- endif -%}"
                    "{%- if 'video_url' in item or 'video' in item -%}"
                        "{%- if do_vision_count %}"
                            "{%- set video_count.value = video_count.value + 1 %}"
                        "{%- endif %}"
                        "{%- if add_vision_id -%}"
                            "{{- 'Video ' -}}"
                            "{{- video_count.value | string -}}"
                            "{{- ': ' -}}"
                        "{%- endif -%}"
                        "{%- if 'video_url' in item -%}"
                            "{%- if item.video_url is string -%}"
                                "{{- item.video_url -}}"
                            "{%- else -%}"
                                "{{- item.video_url.url -}}"
                            "{%- endif -%}"
                        "{%- endif -%}"
                        "{%- if 'video' in item -%}"
                            "{%- if item.video is string -%}"
                                "{{- item.video -}}"
                            "{%- else -%}"
                                "{{- item.video.url -}}"
                            "{%- endif -%}"
                        "{%- endif -%}"
                    "{%- endif -%}"
                    "{%- if 'text' in item -%}"
                        "{{- item.text -}}"
                    "{%- endif -%}"
                "{%- endfor -%}"
            "{%- endif %}"
        "{%- endmacro %}"

        "{%- if tools -%}"
            "{{- '<|im_start|>system\n' }}"
            "{%- if messages[0].role == 'system' %}"
                "{{- render_content(messages[0].content, false) + '\n\n' }}"
            "{%- endif %}"
            "{{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>' -}}"
            "{%- for tool in tools -%}"
                "{{- '\n' -}}"
                "{{- tool | tojson -}}"
            "{%- endfor -%}"
            "{{- '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n' -}}"
        "{%- else %}"
            "{%- if messages[0].role == 'system' %}"
                "{{- '<|im_start|>system\n' + render_content(messages[0].content, false) + '<|im_end|>\n' }}"
            "{%- endif %}"
        "{%- endif %}"

        "{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}"
        "{%- for message in messages[::-1] %}"
            "{%- set index = (messages|length - 1) - loop.index0 %}"
            "{%- if ns.multi_step_tool and message.role == \"user\" %}"
                "{%- set content = render_content(message.content, false) %}"
                "{%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}"
                    "{%- set ns.multi_step_tool = false %}"
                    "{%- set ns.last_query_index = index %}"
                "{%- endif %}"
            "{%- endif %}"
        "{%- endfor %}"

        "{%- for message in messages %}"
            "{%- set content = render_content(message.content, True) %}"
            "{%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}"
                "{{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}"
            "{%- elif message.role == \"assistant\" %}"
                "{%- set reasoning_content = '' %}"
                "{%- if message.reasoning_content is string %}"
                    "{%- set reasoning_content = message.reasoning_content %}"
                "{%- else %}"
                    "{%- if '</think>' in content %}"
                        "{%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}"
                        "{%- set content = content.split('</think>')[-1].lstrip('\n') %}"
                    "{%- endif %}"
                "{%- endif %}"
                "{%- if loop.index0 > ns.last_query_index %}"
                    "{%- if loop.last or (not loop.last and reasoning_content) %}"
                        "{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}"
                    "{%- else %}"
                        "{{- '<|im_start|>' + message.role + '\n' + content }}"
                    "{%- endif %}"
                "{%- else %}"
                    "{{- '<|im_start|>' + message.role + '\n' + content }}"
                "{%- endif %}"
                "{%- if message.tool_calls %}"
                    "{%- for tool_call in message.tool_calls %}"
                        "{%- if (loop.first and content) or (not loop.first) %}"
                            "{{- '\n' }}"
                        "{%- endif %}"
                        "{%- if tool_call.function %}"
                            "{%- set tool_call = tool_call.function %}"
                        "{%- endif %}"
                        "{{- '<tool_call>\n{\"name\": \"' }}"
                        "{{- tool_call.name }}"
                        "{{- '\", \"arguments\": ' }}"
                        "{%- if tool_call.arguments is string %}"
                            "{{- tool_call.arguments }}"
                        "{%- else %}"
                            "{{- tool_call.arguments | tojson }}"
                        "{%- endif %}"
                        "{{- '}\n</tool_call>' }}"
                    "{%- endfor %}"
                "{%- endif %}"
                "{{- '<|im_end|>\n' }}"
            "{%- elif message.role == \"tool\" %}"
                "{%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}"
                    "{{- '<|im_start|>user' }}"
                "{%- endif %}"
                "{{- '\n<tool_response>\n' }}"
                "{{- content }}"
                "{{- '\n</tool_response>' }}"
                "{%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}"
                    "{{- '<|im_end|>\n' }}"
                "{%- endif %}"
            "{%- endif %}"
        "{%- endfor %}"

        "{%- if add_generation_prompt -%}"
            "{{- '<|im_start|>assistant\n' -}}"
            "{%- if force_reasoning -%}"
                "{{- '<think>\n' -}}"
            "{%- endif -%}"
        "{%- endif -%}"
    )

    def __init__(
        self,
        force_reasoning: bool = False,
        add_vision_id: bool = True,
        **kwargs,
    ):
        """
        Configure reasoning and vision labels for the Qwen3-VL template.

        Parameters:
        - force_reasoning (bool):
            - True: Force the reasoning in the model by adding <think> to the chat template.
            - False (default): Don't force the reasoning.
        - add_vision_id (bool):
            - True (default): Count all the images. Recommended for multi-image.
            - False: Doesn't count the images. Can save tokens with single-image.
        """
        super().__init__(**kwargs)
        self.force_reasoning = force_reasoning
        self.extra_template_arguments["force_reasoning"] = force_reasoning
        self.extra_template_arguments["add_vision_id"] = add_vision_id

    def __call__(self, **kwargs):
        """Generate a Qwen3-VL response using its configured template and stop tokens."""
        kwargs['stop'] = [self.QWEN3_VL_EOS_TOKEN, self.QWEN3_VL_PAD_TOKEN]

        if self.verbose:
            print(f"{self.log_prefix}(force_reasoning={self.force_reasoning}) - Start processing")

        # Use parent implementation
        return super().__call__(**kwargs)

class Qwen35ChatHandler(MTMDChatHandler):
    """
    Handler for Qwen3.5/Qwen3.6/Qwen3.8 models.
    """
    # MTMD supplies vision boundaries for each image/frame chunk.
    CHAT_FORMAT = (
        "{%- set image_count = namespace(value=0) -%}"
        "{%- set video_count = namespace(value=0) -%}"
        "{%- macro render_content(content, do_vision_count, is_system_content=false) -%}"
        "    {%- if content is string -%}"
        "        {{- content -}}"
        "    {%- elif content is iterable and content is not mapping -%}"
        "        {%- for item in content -%}"
        "            {%- if 'image_url' in item or item.type == 'image_url' -%}"
        "                {%- if is_system_content -%}"
        "                    {{- raise_exception('System message cannot contain images.') -}}"
        "                {%- endif -%}"
        "                {%- if do_vision_count -%}"
        "                    {%- set image_count.value = image_count.value + 1 -%}"
        "                {%- endif -%}"
        "                {%- if add_vision_id -%}"
        "                    {{- 'Picture ' -}}"
        "                    {{- image_count.value | string -}}"
        "                    {{- ': ' -}}"
        "                {%- endif -%}"
        "                {%- if item.image_url is string -%}"
        "                    {{- item.image_url -}}"
        "                {%- else -%}"
        "                    {{- item.image_url.url -}}"
        "                {%- endif -%}"
        "            {%- elif 'video' in item or 'video_url' in item or item.type == 'video' or item.type == 'video_url' -%}"
        "                {%- if is_system_content -%}"
        "                    {{- raise_exception('System message cannot contain videos.') -}}"
        "                {%- endif -%}"
        "                {%- if do_vision_count -%}"
        "                    {%- set video_count.value = video_count.value + 1 -%}"
        "                {%- endif -%}"
        "                {%- if add_vision_id -%}"
        "                    {{- 'Video ' ~ video_count.value ~ ': ' -}}"
        "                {%- endif -%}"
        "                {%- if 'video' in item -%}"
        "                    {{- item.video if item.video is string else item.video.url -}}"
        "                {%- elif 'video_url' in item -%}"
        "                    {{- item.video_url if item.video_url is string else item.video_url.url -}}"
        "                {%- endif -%}"
        "            {%- elif 'text' in item -%}"
        "                {{- item.text -}}"
        "            {%- else -%}"
        "                {{- raise_exception('Unexpected item type in content.') -}}"
        "            {%- endif -%}"
        "        {%- endfor -%}"
        "    {%- elif content is none or content is undefined -%}"
        "        {{- '' -}}"
        "    {%- else -%}"
        "        {{- raise_exception('Unexpected content type.') -}}"
        "    {%- endif -%}"
        "{%- endmacro -%}"
        "{%- if not messages -%}"
        "    {{- raise_exception('No messages provided.') -}}"
        "{%- endif -%}"
        "{%- if tools and tools is iterable and tools is not mapping -%}"
        "    {{- '<|im_start|>system\n' -}}"
        "    {{- '# Tools\n\nYou have access to the following functions:\n\n<tools>' -}}"
        "    {%- for tool in tools -%}"
        "        {{- '\n' -}}"
        "        {{- tool | tojson -}}"
        "    {%- endfor -%}"
        "    {{- '\n</tools>' -}}"
        "    {{- '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>' -}}"
        "    {%- if messages[0].role == 'system' -%}"
        "        {%- set content = render_content(messages[0].content, false, true) | trim -%}"
        "        {%- if content -%}"
        "            {{- '\n\n' + content -}}"
        "        {%- endif -%}"
        "    {%- endif -%}"
        "    {{- '<|im_end|>\n' -}}"
        "{%- elif messages[0].role == 'system' -%}"
        "    {%- set content = render_content(messages[0].content, false, true) -%}"
        "    {{- '<|im_start|>system\n' + content + '<|im_end|>\n' -}}"
        "{%- endif -%}"
        "{%- set ns = namespace(multi_step_tool=true, last_query_index=messages | length - 1) -%}"
        "{%- for message in messages[::-1] -%}"
        "    {%- set index = messages | length - 1 - loop.index0 -%}"
        "    {%- if ns.multi_step_tool and message.role == 'user' -%}"
        "        {%- set content = render_content(message.content, false) | trim -%}"
        "        {%- if not (content.startswith('<tool_response>') and content.endswith('</tool_response>')) -%}"
        "            {%- set ns.multi_step_tool = false -%}"
        "            {%- set ns.last_query_index = index -%}"
        "        {%- endif -%}"
        "    {%- endif -%}"
        "{%- endfor -%}"
        "{%- if ns.multi_step_tool -%}"
        "    {{- raise_exception('No user query found in messages.') -}}"
        "{%- endif -%}"
        "{%- for message in messages -%}"
        "    {%- set content = render_content(message.content, true) | trim -%}"
        "    {%- if message.role == 'system' -%}"
        "        {%- if not loop.first -%}"
        "            {{- raise_exception('System message must be at the beginning.') -}}"
        "        {%- endif -%}"
        "    {%- elif message.role == 'user' -%}"
        "        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>\n' -}}"
        "    {%- elif message.role == 'assistant' -%}"
        "        {%- set reasoning_content = '' -%}"
        "        {%- if message.reasoning_content is string -%}"
        "            {%- set reasoning_content = message.reasoning_content -%}"
        "        {%- elif '</think>' in content -%}"
        "            {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') -%}"
        "            {%- set content = content.split('</think>')[-1].lstrip('\n') -%}"
        "        {%- endif -%}"
        "        {%- set reasoning_content = reasoning_content | trim -%}"
        "        {%- if (preserve_thinking is defined and preserve_thinking is true) or (loop.index0 > ns.last_query_index) -%}"
        "            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content -}}"
        "        {%- else -%}"
        "            {{- '<|im_start|>' + message.role + '\n' + content -}}"
        "        {%- endif -%}"
        "        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping -%}"
        "            {%- for tool_call in message.tool_calls -%}"
        "                {%- if tool_call.function is defined -%}"
        "                    {%- set tool_call = tool_call.function -%}"
        "                {%- endif -%}"
        "                {%- if loop.first -%}"
        "                    {%- if content | trim -%}"
        "                        {{- '\n\n<tool_call>\n<function=' + tool_call.name + '>\n' -}}"
        "                    {%- else -%}"
        "                        {{- '<tool_call>\n<function=' + tool_call.name + '>\n' -}}"
        "                    {%- endif -%}"
        "                {%- else -%}"
        "                    {{- '\n<tool_call>\n<function=' + tool_call.name + '>\n' -}}"
        "                {%- endif -%}"
        "                {%- if tool_call.arguments is defined -%}"
        "                    {%- for (args_name, args_value) in tool_call.arguments | items -%}"
        "                        {{- '<parameter=' + args_name + '>\n' -}}"
        "                        {%- set args_value = args_value | string if args_value is string else args_value | tojson | safe %}"
        "                        {{- args_value -}}"
        "                        {{- '\n</parameter>' -}}"
        "                    {%- endfor -%}"
        "                {%- endif -%}"
        "                {{- '</function>\n</tool_call>' -}}"
        "            {%- endfor -%}"
        "        {%- endif -%}"
        "        {{- '<|im_end|>\n' -}}"
        "    {%- elif message.role == 'tool' -%}"
        "        {%- if loop.previtem and loop.previtem.role != 'tool' -%}"
        "            {{- '<|im_start|>user' -}}"
        "        {%- endif -%}"
        "        {{- '\n<tool_response>\n' -}}"
        "        {{- content -}}"
        "        {{- '\n</tool_response>' -}}"
        "        {%- if not loop.last and loop.nextitem.role != 'tool' -%}"
        "            {{- '<|im_end|>\n' -}}"
        "        {%- elif loop.last -%}"
        "            {{- '<|im_end|>\n' -}}"
        "        {%- endif -%}"
        "    {%- else -%}"
        "        {{- raise_exception('Unexpected message role.') -}}"
        "    {%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "    {{- '<|im_start|>assistant\n' -}}"
        "    {%- if enable_thinking is defined and enable_thinking is false -%}"
        "        {{- '<think>\n\n</think>\n\n' -}}"
        "    {%- else -%}"
        "        {{- '<think>\n' -}}"
        "    {%- endif -%}"
        "{%- endif -%}"
    )

    def __init__(
        self,
        add_vision_id: bool = True,
        enable_thinking: bool = True,
        preserve_thinking: bool = False,
        **kwargs,
    ):
        """
        Configure vision labels and thinking history for the Qwen3.5-family template.

        Parameters:
        - add_vision_id (bool):
            - True (default): Count all the images. Recommended for multi-image.
            - False: Doesn't count the images. Can save tokens with single-image.
        - enable_thinking (bool):
            - True (default): Enables reasoning for better results.
            - False: Disables reasoning for faster results.
        - preserve_thinking (bool):
            - True: Keeps <think> reasoning process for ALL historical conversational turns.
            - False (default): Only keeps <think> for the latest assistant reply to save tokens.
        """
        super().__init__(**kwargs)
        self.enable_thinking = enable_thinking
        self.preserve_thinking = preserve_thinking
        self.extra_template_arguments["add_vision_id"] = add_vision_id
        self.extra_template_arguments["enable_thinking"] = enable_thinking
        self.extra_template_arguments["preserve_thinking"] = preserve_thinking

    def __call__(self, **kwargs):
        """Run the Qwen3.5-family chat template with the configured thinking settings."""
        if self.verbose:
            print(f"{self.log_prefix}(enable_thinking={self.enable_thinking}, preserve_thinking={self.preserve_thinking}) - Start processing")

        # Use parent implementation
        return super().__call__(**kwargs)


class Step3VLChatHandler(MTMDChatHandler):
    """
    Handler for Step3-VL models.
    """

    STEP3VL_BOS_TOKEN = "<|im_start|>"
    STEP3VL_EOS_TOKEN = "<|im_end|>"
    STEP3VL_PAD_TOKEN = "<|endoftext|>"
    STEP3VL_IMAGE_TOKEN = "<im_patch>"

    CHAT_FORMAT = (
        "{%- macro render_content(content) -%}\n"
        "    {%- if content is none -%}{{- '' -}}\n"
        "    {%- elif content is string -%}{{- content -}}\n"
        "    {%- elif content is mapping -%}{{- content['value'] if 'value' in content else content['text'] -}}\n"
        "    {%- elif content is iterable -%}\n"
        "        {%- for item in content -%}\n"
        "            {%- if item.type == 'text' -%}\n"
        "                {{- item['value'] if 'value' in item else item['text'] -}}\n"
        "            {%- elif item.type in ['image', 'image_url'] -%}\n"
        "                {%- set url_val = '' -%}\n"
        "                {%- if item.image_url -%}\n"
        "                    {%- set url_val = item.image_url if item.image_url is string else item.image_url.url -%}\n"
        "                {%- endif -%}\n"
        "                {{- '<im_patch>' + url_val -}}\n"
        "            {%- endif -%}\n"
        "        {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "{%- endmacro -%}\n"
        "\n"
        "{%- if tools -%}\n"
        "    {{- '<|im_start|>system\\n' -}}\n"
        "    {%- if messages[0].role == 'system' -%}\n"
        "        {{- render_content(messages[0].content) + '\\n\\n' -}}\n"
        "    {%- endif -%}\n"
        "    {{- '# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>' -}}\n"
        "    {%- for tool in tools -%}\n"
        "        {{- '\\n' -}}\n"
        "        {{- tool | tojson -}}\n"
        "    {%- endfor -%}\n"
        "    {{- '\\n</tools>\\n\\nAlways adhere to this exact format for tool use:\\n<tool_calls>\\n<tool_call>\\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\\n</tool_call>\\n{additional_tool_calls}</tool_calls>\\n\\nNote:\\n- For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags.\\n- `<function-name>` must be an exact match to one of the available tools.\\n- `<args-json-object>` must be valid JSON that strictly follows the tool\\'s parameters schema.<|im_end|>\\n' -}}\n"
        "{%- else -%}\n"
        "    {%- if messages[0].role == 'system' -%}\n"
        "        {{- '<|im_start|>system\\n' + render_content(messages[0].content) + '<|im_end|>\\n' -}}\n"
        "    {%- endif -%}\n"
        "{%- endif -%}\n"
        "\n"
        "{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) -%}\n"
        "{%- for message in messages[::-1] -%}\n"
        "    {%- set index = (messages|length - 1) - loop.index0 -%}\n"
        "    {%- if ns.multi_step_tool and message.role == 'user' and render_content(message.content) is string and not(render_content(message.content).startswith('<tool_response>') and render_content(message.content).endswith('</tool_response>')) -%}\n"
        "        {%- set ns.multi_step_tool = false -%}\n"
        "        {%- set ns.last_query_index = index -%}\n"
        "    {%- endif -%}\n"
        "{%- endfor -%}\n"
        "\n"
        "{%- for message in messages -%}\n"
        "    {%- set content = render_content(message.content) -%}\n"
        "    {%- if (message.role == 'user') or (message.role == 'system' and not loop.first) -%}\n"
        "        {%- set role_name = 'observation' if (message.role == 'system' and not loop.first and message.name == 'observation') else message.role -%}\n"
        "        {{- '<|im_start|>' + role_name + '\\n' + content + '<|im_end|>' + '\\n' -}}\n"
        "    {%- elif message.role == 'assistant' -%}\n"
        "        {%- if message.reasoning_content is string -%}\n"
        "            {%- set reasoning_content = render_content(message.reasoning_content) -%}\n"
        "        {%- else -%}\n"
        "            {%- if '</think>' in content -%}\n"
        "                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') -%}\n"
        "                {%- set content = content.split('</think>')[-1].lstrip('\\n') -%}\n"
        "            {%- else -%}\n"
        "                {%- set reasoning_content = '' -%}\n"
        "            {%- endif -%}\n"
        "        {%- endif -%}\n"
        "        {%- if loop.index0 > ns.last_query_index -%}\n"
        "            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n' + content -}}\n"
        "        {%- else -%}\n"
        "            {{- '<|im_start|>' + message.role + '\\n' + content -}}\n"
        "        {%- endif -%}\n"
        "        {%- if message.tool_calls -%}\n"
        "            {{- '\\n<tool_calls>' -}}\n"
        "            {%- for tool_call in message.tool_calls -%}\n"
        "                {{- '\\n' -}}\n"
        "                {%- if tool_call.function -%}\n"
        "                    {%- set tool_call = tool_call.function -%}\n"
        "                {%- endif -%}\n"
        "                {{- '<tool_call>\\n{\"name\": \"' -}}\n"
        "                {{- tool_call.name -}}\n"
        "                {{- '\", \"arguments\": ' -}}\n"
        "                {%- if tool_call.arguments is string -%}\n"
        "                    {{- tool_call.arguments -}}\n"
        "                {%- else -%}\n"
        "                    {{- tool_call.arguments | tojson -}}\n"
        "                {%- endif -%}\n"
        "                {{- '}\\n</tool_call>' -}}\n"
        "            {%- endfor -%}\n"
        "            {{- '\\n</tool_calls>' -}}\n"
        "        {%- endif -%}\n"
        "        {{- '<|im_end|>\\n' -}}\n"
        "    {%- elif message.role == 'tool' -%}\n"
        "        {%- if loop.first or (messages[loop.index0 - 1].role != 'tool') -%}\n"
        "            {{- '<|im_start|>tool_response' -}}\n"
        "        {%- endif -%}\n"
        "        {{- '\\n<tool_response>\\n' -}}\n"
        "        {{- content -}}\n"
        "        {{- '\\n</tool_response>' -}}\n"
        "        {%- if loop.last or (messages[loop.index0 + 1].role != 'tool') -%}\n"
        "            {{- '<|im_end|>\\n' -}}\n"
        "        {%- endif -%}\n"
        "    {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}\n"
        "    {{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n' if (enable_thinking is defined and not enable_thinking) else '<|im_start|>assistant\\n<think>' -}}\n"
        "{%- endif -%}\n"
    )

    def __init__(self, enable_thinking: bool = True, **kwargs):
        """
        Initializes the Step3-VL Handler.

        Args:
            enable_thinking (bool): If False, injects an empty <think> block to bypass reasoning.
        """
        self.enable_thinking = enable_thinking
        super().__init__(**kwargs)

    def __call__(self, **kwargs):
        """Apply Step3-VL thinking and stop settings to the chat request."""
        # Pass thinking toggle into Jinja
        self.extra_template_arguments["enable_thinking"] = self.enable_thinking

        # Step3 uses standard <|im_end|> ChatML stop formatting
        kwargs['stop'] = [self.STEP3VL_PAD_TOKEN, self.STEP3VL_EOS_TOKEN]

        if self.verbose:
            print(f"{self.log_prefix}(enable_thinking={self.enable_thinking}) - Start processing")

        return super().__call__(**kwargs)
