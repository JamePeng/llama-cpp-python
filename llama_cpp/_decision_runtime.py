"""Request-scoped execution of typed decision heads through llama_batch_ext."""

import base64
import binascii
import ctypes
from functools import cached_property, lru_cache, partial
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ._internals import LlamaBatchExt


def decode_media(value, *, audio=False) -> bytes:
    """Decode a media data URL or the raw base64 data of an input_audio part."""
    if not isinstance(value, str):
        raise ValueError("Decision media must contain base64 data")
    if value.startswith("data:"):
        header, separator, value = value.partition(",")
        if (not separator or not header.endswith(";base64")
                or not header.startswith(("data:image/", "data:audio/", "data:video/"))):
            raise ValueError("Expected a base64 media data URL")
    elif not audio:
        raise ValueError("Decision files and images must be base64 data URLs")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 decision media") from exc
    if not raw:
        raise ValueError("Decision media must not be empty")
    return raw


def extract_media(state: Any, images=None, files=None, *, audio=None, video_urls=False) -> Tuple[Any, List[bytes]]:
    """Collect files, images, audio, then media from state messages in server order."""
    media = []

    def append(value, *, audio=False):
        if len(media) >= 8:
            raise ValueError("At most 8 media files are supported")
        media.append(decode_media(value, audio=audio))

    for name, values in (("files", files), ("images", images), ("audio", audio)):
        if values is None:
            continue
        if not isinstance(values, list):
            raise ValueError(f"{name} must be an array of data URLs")
        for url in values:
            append(url)

    wrapped = isinstance(state, dict) and "messages" in state
    messages = state["messages"] if wrapped else state
    if not isinstance(messages, list):
        return state, media
    cleaned = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            cleaned.append(message)
            continue
        content = []
        for part in message["content"]:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "image_url" and "image_url" in part:
                url = part["image_url"]
                append(url.get("url") if isinstance(url, dict) else url)
            elif kind == "input_audio" and "input_audio" in part:
                clip = part["input_audio"]
                value = clip.get("data", clip.get("url")) if isinstance(clip, dict) else None
                append(value, audio=True)
            elif video_urls and kind == "video_url" and "video_url" in part:
                url = part["video_url"]
                append(url.get("url") if isinstance(url, dict) else url)
            else:
                content.append(part)
        cleaned.append(dict(message, content=content))
    return (dict(state, messages=cleaned) if wrapped else cleaned), media


class DecisionRuntime:
    """Own one request's projected features, decoder batch and native output scope."""

    def __init__(self, model, media: Sequence[bytes], embedding: bool, *, video=False,
                 frames_only=False, spoken=False):
        self.model = model
        self.ctx = model._ctx
        self._media = media
        self.media_count = len(media)
        self._embedding = embedding
        self._video = video
        self._frames_only = frames_only
        self._spoken = spoken
        self.marker = ""
        self._handler = None
        self._batch = None
        self._dirty = False
        self._audio = None
        self._prefixes: Dict[str, Tuple[int, ...]] = {}
        self._spans = {}
        self._next_media_id = -1
        self._last_start = self._last_end = 0
        self._outputs = set()

    def __enter__(self):
        # An abort belongs to its request. Keep subsequent variants cancellable
        # by clearing the native flag only once, before any work in this request.
        self.model._native_abort_flag.value = False
        self.model._abort_event.clear()
        if self.media_count:
            from .llama_multimodal import MTMDBaseHandler

            self._handler = self.model.chat_handler
            if not isinstance(self._handler, MTMDBaseHandler):
                raise NotImplementedError("Decision media requires Llama(mmproj_path=...) or an MTMD chat handler")
            self._handler._init_mtmd_context(self.model)
            self.marker = self._handler.media_marker
            if not self._handler.is_support_audio:
                if self._spoken:
                    raise ValueError("Spoken instructions require an audio-capable projector")
                # The native bitmap helper recognizes WAV/MP3/FLAC, but returns
                # a generic null bitmap for them when a vision-only projector is loaded.
                for raw in self._media:
                    try:
                        self._handler.detect_audio_format(raw)
                    except ValueError:
                        continue
                    raise ValueError("MTMD projector does not support audio input")
        self._original_causal = self.ctx.get_causal_attn()
        self._original_embeddings = bool(self.model.context_params.embeddings)
        self._batch = LlamaBatchExt(context=self.ctx)
        return self

    def __exit__(self, *exc):
        try:
            if self._dirty:
                try:
                    self.model.reset()
                finally:
                    self.ctx.set_embeddings(self._original_embeddings)
        finally:
            self._outputs.clear()
            self._last_start = self._last_end = 0
            self._spans.clear()
            self._prefixes.clear()
            self._batch.close()
            self._batch = None

    @property
    def is_audio(self) -> bool:
        """Detect audio by decoded content, including audio passed through files."""
        if self._audio is None:
            if not self.media_count:
                return False
            # D1-Omni needs the modality before rendering its text; this is the
            # same media-only prefix it later prepends to each question.
            self._media_prefix(self.marker * self.media_count)
        return bool(self._audio)

    def order_joint_media(self) -> None:
        """Group Clef inputs by decoded kind, preserving order within each kind."""
        if not self.media_count:
            return
        native = self._handler._mtmd_cpp
        kinds = native.mtmd_helper_media_type

        def rank(raw):
            meta = native.mtmd_helper_media_meta()
            buf = ctypes.cast(raw, ctypes.POINTER(ctypes.c_uint8))
            status = native.mtmd_helper_get_media_meta(
                buf, len(raw), self._handler._mtmd_helper_init_opt, ctypes.byref(meta))
            if status or meta.type == kinds.MTMD_HELPER_MEDIA_TYPE_UNKNOWN:
                return 4  # MTMD reports unreadable media during tokenization.
            if meta.type == kinds.MTMD_HELPER_MEDIA_TYPE_VIDEO and not self._video:
                raise ValueError("Video input is not supported by this decision model")
            return meta.type  # Native enum order is image, audio, video.

        self._media = sorted(self._media, key=rank)

    @cached_property
    def tokenize_piece(self):
        """Reuse exact, independently tokenized template spans within this request."""
        tokenize = partial(self.model._model.tokenize, add_bos=False, special=True)
        return lru_cache(maxsize=64)(tokenize)

    def tokenize(self, text: str) -> List[int]:
        """Represent each media row by a private ID while heads build their prompt."""
        if not self.media_count:
            return self.model._model.tokenize(text.encode("utf-8"), add_bos=False, special=True)
        if text.count(self.marker) != self.media_count:
            raise ValueError("Decision media markers do not match the supplied media")
        # MTMD tokenizes each text segment independently at the media boundary.
        # Reuse the prefix even when questions have different text after the media.
        head, marker, suffix = text.rpartition(self.marker)
        prefix = head + marker
        tokens = list(self._media_prefix(prefix))
        if suffix:
            tokens.extend(self.model._model.tokenize(suffix.encode("utf-8"), add_bos=False, special=True))
        if self.model._model.get_add_eos():
            tokens.append(self.model.token_eos())
        return tokens

    def _media_prefix(self, prefix: str) -> Tuple[int, ...]:
        if prefix not in self._prefixes:
            self._prefixes[prefix] = self._encode_prefix(prefix)
        return self._prefixes[prefix]

    def _encode_prefix(self, prefix: str) -> Tuple[int, ...]:
        options = {"allow_video": True} if self._video else {}
        if self._frames_only:
            options["video_no_soundtrack"] = True
        with self._handler.tokenize(self.model, prefix, self._media, **options) as request:
            if request.n_tokens > self.model.n_ctx_seq():
                raise ValueError(f"Media prefix has {request.n_tokens} tokens, exceeds n_ctx ({self.model.n_ctx_seq()})")
            chunks = request.encode()
        tokens = []
        position = 0
        for chunk in chunks:
            if chunk.embeddings is None:
                tokens.extend(chunk.tokens)
            else:
                first = self._next_media_id
                self._next_media_id -= len(chunk.positions)
                self._spans[first] = (position, chunk)
                tokens.extend(range(first, self._next_media_id, -1))
            position += chunk.n_pos
        if self.model._model.get_add_eos():
            tokens.pop()  # Move MTMD's automatically appended EOS behind the question.
        self._audio = any(self._handler._is_audio_chunk(chunk.kind) for chunk in chunks)
        return tuple(tokens)

    def _fill_batch(self, tokens, flags, pool_spans, span_types, attn_scopes):
        """Preserve media coordinates and record boundaries for causal MTMD decode."""
        batch = self._batch
        batch.reset()
        for span_id, role in enumerate(span_types, 1):
            batch.set_pool_span_type(span_id, role)
        ranges = []
        start = position = 0
        n = len(tokens)
        if not self._spans:
            batch.add_tokens(tokens, positions=range(n), outputs=flags,
                             pool_spans=pool_spans or None, attn_scopes=attn_scopes or None)
            return [(0, n, False)]
        while start < n:
            if tokens[start] >= 0:
                end = start + 1
                while end < n and tokens[end] >= 0:
                    end += 1
                count = end - start
                add, values = batch.add_tokens, tokens[start:end]
                positions = range(position, position + count)
                position += count
                non_causal = False
            else:
                span = self._spans.get(tokens[start])
                if span is None or span[0] != position:
                    raise ValueError("Media chunk does not start at its tokenized position")
                chunk = span[1]
                end = start + len(chunk.positions)
                if end > n or any(tokens[i] != tokens[start] - (i - start) for i in range(start, end)):
                    raise ValueError("Decision prompt splits a media chunk")
                add, values = batch.add_embeddings, chunk.embeddings
                positions = chunk.positions
                position += chunk.n_pos
                non_causal = chunk.use_non_causal
            add(values, positions=positions, outputs=flags[start:end],
                pool_spans=pool_spans[start:end] if pool_spans else None,
                attn_scopes=attn_scopes[start:end] if attn_scopes else None)
            ranges.append((start, end, non_causal))
            start = end
        return ranges

    def evaluate(self, tokens: Sequence[int], *, pool_spans=(), span_types=(), tail_start: Optional[int] = None,
                 attn_scopes=(), output_positions=()) -> None:
        """Evaluate a prompt with its required output suffix in the final batch."""
        n = len(tokens)
        capacity = self.ctx.n_batch()
        whole = bool(attn_scopes) or not self._original_causal or (self._embedding and not self.ctx.get_memory())
        if not n:
            raise ValueError("Decision prompt must not be empty")
        if n > self.model.n_ctx_seq():
            raise ValueError(f"Decision prompt has {n} tokens, exceeds n_ctx ({self.model.n_ctx_seq()})")
        if whole and n > min(capacity, self.ctx.n_ubatch()):
            raise ValueError("Decision prompt must fit in one batch, increase n_batch and n_ubatch")
        if pool_spans and len(pool_spans) != n:
            raise ValueError("Pooling spans must have one entry per token")
        if tail_start is not None and not 0 <= tail_start < n:
            raise ValueError("Invalid decision output boundary")
        first = n - 1 if tail_start is None else tail_start
        if n - first > capacity:
            raise ValueError(f"Decision output suffix must fit in one batch ({capacity} tokens)")
        flags = [self._embedding] * n
        flags[-1] = True
        for position in output_positions:
            flags[position] = True

        batch = self._batch
        if batch is None:
            raise RuntimeError("Decision runtime must be used inside a request")
        self._outputs.clear()
        self._last_start = self._last_end = 0
        ranges = self._fill_batch(tokens, flags, pool_spans, span_types, attn_scopes)
        if whole:
            ranges = [(0, n, False)]
        elif first < ranges[-1][0]:
            raise ValueError("Decision output suffix crosses separately decoded media chunks")

        self._dirty = True
        self.model.reset()
        self.ctx.set_embeddings(self._embedding)
        for start, end, non_causal in ranges:
            limit = min(capacity, self.ctx.n_ubatch()) if non_causal else capacity
            if non_causal:
                self.ctx.set_causal_attn(False)
            try:
                while start < end:
                    count = min(limit, end - start)
                    if start < first < start + count and n - start > capacity:
                        count = first - start
                    status = self.ctx.decode(batch, start=start, count=count)
                    if status:
                        raise RuntimeError(f"Decision evaluation failed with status {status}")
                    last_start = start
                    start += count
            finally:
                if non_causal:
                    self.ctx.set_causal_attn(self._original_causal)
        self._last_start, self._last_end = last_start, n
        self._outputs = set(batch.output_indices)

    def _row(self, position: int) -> int:
        if position == -1:
            position = self._last_end - 1
        if position not in self._outputs:
            raise ValueError("Decision output position was not requested in the final batch")
        return position - self._last_start

    def logits(self, position: int, labels: Sequence[int]) -> List[float]:
        """Copy vocabulary-indexed scores for one output position."""
        row = self._row(position)
        vocab_size = self.model.n_vocab()
        if any(label < 0 or label >= vocab_size for label in labels):
            raise ValueError("Decision label lies outside the vocabulary")
        if self.ctx.get_sampled_logits_ith(row):
            raise RuntimeError("Decision logits require a context without backend sampling")
        ptr = self.ctx.get_logits_ith(row)
        return [float(ptr[label]) for label in labels]

    def embedding(self, position: int):
        """Borrow a marker row until the next decode or reset."""
        ptr = self.ctx.get_embeddings_ith(self._row(position))
        if not ptr:
            raise RuntimeError("Missing decision embedding output")
        return ptr

    def option_score(self, span_id: int) -> float:
        """Copy the scalar for an option span from the last native evaluation."""
        ptr = self.ctx.get_embeddings_pool_span(span_id)
        if not ptr:
            raise RuntimeError(f"Missing decision score for option span {span_id}")
        return float(ptr[0])

    def pooled_scores(self) -> List[float]:
        ptr = self.ctx.get_embeddings_seq(0)
        if not ptr:
            raise RuntimeError("Missing pooled decision class scores")
        return list(ptr[:self.model.n_embd_out()])
