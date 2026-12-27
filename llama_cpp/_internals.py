from __future__ import annotations

import ctypes
import enum
import os
import operator
import sys
import weakref

from typing import (
    Callable,
    Dict,
    List,
    Set,
    Tuple,
    Optional,
    Sequence,
    Union,
    TYPE_CHECKING
)

from dataclasses import dataclass, field, replace
from itertools import groupby, repeat
from collections import deque
from contextlib import ExitStack

import numpy as np
import numpy.typing as npt

from .llama_types import *
from .llama_grammar import LlamaGrammar
from ._utils import suppress_stdout_stderr

import llama_cpp.llama_cpp as llama_cpp

if TYPE_CHECKING:
    from llama_cpp._ctypes_extensions import (
        CtypesArray,
        CtypesPointer,
    )

# Python wrappers over llama.h structs

_INT32_MAX = (1 << 31) - 1
_DETOKENIZE_SMALL_BUFFER_SIZE = 128
_DetokenizeSmallBuffer = ctypes.c_char * _DETOKENIZE_SMALL_BUFFER_SIZE
_TokenPieceBuffer = ctypes.c_char * 32


class LlamaDecodeAbort(RuntimeError):
    """Raised when llama.cpp aborts an in-flight decoder graph."""


class LlamaModel:
    """Intermediate Python wrapper for a llama.cpp llama_model.
    NOTE: For stability it's recommended you use the Llama class instead."""

    def __init__(
        self,
        *,
        path_model: str,
        params: llama_cpp.llama_model_params,
        verbose: bool = True,
        shards: Optional[Sequence[str]] = None,
    ):
        self.path_model = path_model
        self.params = params
        self.verbose = verbose
        self._exit_stack = ExitStack()
        self.model = None
        self.vocab = None
        self._lora_registry: Dict[str, LlamaLoraAdapter] = {}

        model = None

        if not os.path.exists(path_model):
            raise ValueError(f"LlamaModel[__init__]: Model path does not exist: {path_model}")

        if isinstance(shards, (str, bytes, os.PathLike)):
            raise ValueError("Model shards must be a sequence of paths")
        paths, seen = [], set()
        for path in (path_model, *(shards or ())):
            path = os.fspath(path)
            if not isinstance(path, str) or not path or "\0" in path:
                raise ValueError("Model paths must be nonempty strings without NUL characters")
            key = os.path.normcase(os.path.abspath(path))
            if key in seen:
                continue
            if not os.path.exists(path):
                raise ValueError(f"LlamaModel[__init__]: Model path does not exist: {path}")
            paths.append(path)
            seen.add(key)
        self.shards = tuple(paths[1:])
        with suppress_stdout_stderr(disable=verbose):
            if len(paths) == 1:
                model = llama_cpp.llama_model_load_from_file(
                    self.path_model.encode("utf-8"), self.params
                )
            else:
                encoded = (ctypes.c_char_p * len(paths))(*(p.encode("utf-8") for p in paths))
                model = llama_cpp.llama_model_load_from_splits(encoded, len(paths), self.params)

        if model is None:
            raise ValueError(f"Failed to load model from file: {path_model}")

        # Record ownership immediately so every later failure can release the
        # native model. In particular, a failed vocab lookup must not leak the
        # successfully loaded model.
        self.model = model
        try:
            vocab = llama_cpp.llama_model_get_vocab(model)
            if vocab is None:
                raise ValueError(f"LlamaModel[__init__]: Failed to get vocab from model: {path_model}")
        except BaseException:
            llama_cpp.llama_model_free(model)
            self.model = None
            raise

        self.vocab = vocab

    def close(self):
        """Manually free LlamaModel and Vocab/Lora resources."""
        if getattr(self, "model", None) is not None:
            try:
                llama_cpp.llama_model_free(self.model)
            except Exception:
                pass
            self.model = None
        self.vocab = None

        if hasattr(self, "_lora_registry") and self._lora_registry:
            self.unload_all_loras()
            self._lora_registry = None

        if getattr(self, "_exit_stack", None) is not None and hasattr(self._exit_stack, "close"):
            self._exit_stack.close()
            self._exit_stack = None

    def __del__(self):
        self.close()

    def vocab_type(self) -> int:
        if self.vocab is None:
            raise RuntimeError("LlamaModel.vocab_type: vocab is None")
        return llama_cpp.llama_vocab_type(self.vocab)

    def n_vocab(self) -> int:
        if self.vocab is None:
            raise RuntimeError("LlamaModel.n_vocab: vocab is None")
        return llama_cpp.llama_vocab_n_tokens(self.vocab)

    def n_ctx_train(self) -> int:
        return llama_cpp.llama_model_n_ctx_train(self.model)

    def classifier_free_guidance(self) -> bool:
        """Return the native model's CFG metadata flag without changing capacity."""
        if self.model is None:
            raise RuntimeError("Cannot query classifier-free guidance on a closed model")
        return llama_cpp.llama_model_classifier_free_guidance(self.model)

    def n_cls_out(self) -> int:
        return llama_cpp.llama_model_n_cls_out(self.model)

    def n_embd(self) -> int:
        return llama_cpp.llama_model_n_embd(self.model)

    def n_embd_inp(self) -> int:
        return llama_cpp.llama_model_n_embd_inp(self.model)

    def n_embd_out(self) -> int:
        return llama_cpp.llama_model_n_embd_out(self.model)

    def n_embd_nextn(self) -> int:
        """Return the width of a NextN hidden state row."""
        return llama_cpp.llama_model_n_embd_nextn(self.model)

    def n_layer(self) -> int:
        return llama_cpp.llama_model_n_layer(self.model)

    def n_layer_nextn(self) -> int:
        return llama_cpp.llama_model_n_layer_nextn(self.model)

    def n_layer_offload(self) -> int:
        """Return the native weight layer count used for device placement."""
        if self.model is None:
            raise RuntimeError("Cannot query offload layers on a closed model")
        return llama_cpp.llama_model_n_layer_offload(self.model)

    def n_layer_swa(self) -> int:
        """Count layers that use sliding-window attention."""
        return llama_cpp.llama_model_n_layer_swa(self.model)

    def n_head(self) -> int:
        return llama_cpp.llama_model_n_head(self.model)

    def n_head_kv(self) -> int:
        return llama_cpp.llama_model_n_head_kv(self.model)

    def n_swa(self) -> int:
        return llama_cpp.llama_model_n_swa(self.model)

    def rope_type(self) -> int:
        return llama_cpp.llama_model_rope_type(self.model)

    def dflash_variant(self) -> int:
        """Return the DFlash head variant selected by the native model loader."""
        return llama_cpp.llama_model_dflash_variant(self.model)

    def dflash_selector_top_k(self) -> int:
        """Return the DFlash2 selector width, or zero for DFlash v1/DSpark."""
        return llama_cpp.llama_model_dflash_selector_top_k(self.model)

    def target_layer_ids_n(self) -> int:
        """Return the number of target-model layers extracted by this model."""
        return llama_cpp.llama_model_target_layer_ids_n(self.model)

    def target_layer_ids(self) -> List[int]:
        """Return the target-model layer indices extracted by this model."""
        count = self.target_layer_ids_n()
        if count == 0:
            return []

        layer_ids = llama_cpp.llama_model_target_layer_ids(self.model)
        if not layer_ids:
            raise RuntimeError(
                "LlamaModel.target_layer_ids: native API returned a null pointer "
                f"for {count} layer IDs"
            )
        return [int(layer_ids[i]) for i in range(count)]

    def get_tok_embd(self) -> npt.NDArray[np.float32]:
        """Return a copy of the token embedding matrix as ``[n_vocab, n_embd]``."""
        element_count = llama_cpp.llama_model_get_tok_embd(self.model, None)
        if element_count == 0:
            raise RuntimeError(
                "LlamaModel.get_tok_embd: token embedding matrix is unavailable"
            )

        n_vocab = self.n_vocab()
        n_embd = self.n_embd()
        expected_count = n_vocab * n_embd
        if element_count != expected_count:
            raise RuntimeError(
                "LlamaModel.get_tok_embd: unexpected token embedding size: "
                f"native API returned {element_count} elements, expected "
                f"{expected_count} ({n_vocab} x {n_embd})"
            )

        out = np.empty(element_count, dtype=np.float32)
        written = llama_cpp.llama_model_get_tok_embd(
            self.model,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if written != element_count:
            raise RuntimeError(
                "LlamaModel.get_tok_embd: failed to copy the complete token "
                f"embedding matrix ({written}/{element_count} elements)"
            )

        return out.reshape(n_vocab, n_embd)

    def rope_freq_scale_train(self) -> float:
        """
        Get the model's RoPE frequency scaling factor
        """
        return llama_cpp.llama_model_rope_freq_scale_train(self.model)

    def model_desc(self) -> str:
        """
        Get a string describing the model type
        """
        buf = ctypes.create_string_buffer(256)
        llama_cpp.llama_model_desc(self.model, buf, 256)
        return buf.value.decode("utf-8")

    def model_ftype(self) -> int:
        """
        Get the model file type (quantization), e.g. LLAMA_FTYPE_MOSTLY_Q8_0
        """
        return llama_cpp.llama_model_ftype(self.model)

    def model_size(self) -> int:
        """
        Returns the total size of all the tensors in the model in bytes
        """
        return llama_cpp.llama_model_size(self.model)

    def model_chat_template(self, name: Optional[bytes] = None) -> Optional[str]:
        """
        Get a chat template from the model.

        If name is None, returns the default chat template.
        Returns None if no chat template is available.
        """
        template = llama_cpp.llama_model_chat_template(self.model, name)
        if template is None:
            return None
        return template.decode("utf-8")

    def n_params(self) -> int:
        """
        Returns the total number of parameters in the model
        """
        return llama_cpp.llama_model_n_params(self.model)

    def has_encoder(self) -> bool:
        """
        Returns true if the model contains an encoder that requires llama_encode() call
        """
        return llama_cpp.llama_model_has_encoder(self.model)

    def has_decoder(self) -> bool:
        """
        Returns true if the model contains a decoder that requires llama_decode() call
        """
        return llama_cpp.llama_model_has_decoder(self.model)

    def decoder_start_token(self) -> int:
        """
        For encoder-decoder models, this function returns id of the token that must be provided
        to the decoder to start generating output sequence. For other models, it returns -1.
        """
        return llama_cpp.llama_model_decoder_start_token(self.model)

    def is_recurrent(self) -> bool:
        """
        Returns true if the model is recurrent (like Mamba, RWKV, etc.)
        """
        return llama_cpp.llama_model_is_recurrent(self.model)

    def is_hybrid(self) -> bool:
        """
        Returns true if the model is hybrid (like Jamba, Granite, etc.)
        """
        return llama_cpp.llama_model_is_hybrid(self.model)

    def is_diffusion(self) -> bool:
        """
        Returns true if the model is diffusion-based (like LLaDA, Dream, etc.)
        """
        return llama_cpp.llama_model_is_diffusion(self.model)

    # Vocab

    def suppress_tokens(self) -> List[int]:
        """Copy the model's suppressed vocabulary IDs out of native storage."""
        if self.vocab is None:
            raise RuntimeError("LlamaModel.suppress_tokens: vocab is None")
        count = ctypes.c_int32()
        tokens = llama_cpp.llama_vocab_get_suppress_tokens(self.vocab, ctypes.byref(count))
        if count.value < 0 or (count.value > 0 and not tokens):
            raise RuntimeError("Invalid native suppress-token list")
        return list(tokens[:count.value]) if count.value else []

    def token_get_text(self, token: int) -> str:
        return llama_cpp.llama_vocab_get_text(self.vocab, token).decode("utf-8")

    def token_get_score(self, token: int) -> float:
        return llama_cpp.llama_vocab_get_score(self.vocab, token)

    def token_get_attr(self, token: int) -> int:
        return llama_cpp.llama_vocab_get_attr(self.vocab, token)

    def token_is_eog(self, token: int) -> bool:
        return llama_cpp.llama_vocab_is_eog(self.vocab, token)

    def token_is_control(self, token: int) -> bool:
        return llama_cpp.llama_vocab_is_control(self.vocab, token)

    # Special tokens

    def token_bos(self) -> int:
        return llama_cpp.llama_vocab_bos(self.vocab)

    def token_eos(self) -> int:
        return llama_cpp.llama_vocab_eos(self.vocab)

    def token_eot(self) -> int:
        return llama_cpp.llama_vocab_eot(self.vocab)

    def token_sep(self) -> int:
        return llama_cpp.llama_vocab_sep(self.vocab)

    def token_nl(self) -> int:
        return llama_cpp.llama_vocab_nl(self.vocab)

    def token_pad(self) -> int:
        return llama_cpp.llama_vocab_pad(self.vocab)

    def token_mask(self) -> int:
        return llama_cpp.llama_vocab_mask(self.vocab)

    def token_fim_pre(self) -> int:
        return llama_cpp.llama_vocab_fim_pre(self.vocab)

    def token_fim_suf(self) -> int:
        return llama_cpp.llama_vocab_fim_suf(self.vocab)

    def token_fim_mid(self) -> int:
        return llama_cpp.llama_vocab_fim_mid(self.vocab)

    def token_fim_pad(self) -> int:
        return llama_cpp.llama_vocab_fim_pad(self.vocab)

    def token_fim_rep(self) -> int:
        return llama_cpp.llama_vocab_fim_rep(self.vocab)

    def token_fim_sep(self) -> int:
        return llama_cpp.llama_vocab_fim_sep(self.vocab)

    def get_add_bos(self) -> bool:
        return llama_cpp.llama_vocab_get_add_bos(self.vocab)

    def get_add_eos(self) -> bool:
        return llama_cpp.llama_vocab_get_add_eos(self.vocab)

    def get_add_sep(self) -> bool:
        return llama_cpp.llama_vocab_get_add_sep(self.vocab)

    # Tokenization

    def tokenize(self, text: bytes, add_bos: bool, special: bool):
        """
        Tokenize a string.
        add_bos forwards native add_special, enabling model-configured BOS/EOS insertion.
        Optimized to use dynamic buffer allocation.
        """
        n_tokens_alloc = len(text) + 2
        tokens = (llama_cpp.llama_token * n_tokens_alloc)()

        n_tokens = llama_cpp.llama_tokenize(
            self.vocab, text, len(text), tokens, n_tokens_alloc, add_bos, special
        )

        if n_tokens == -(1 << 31):
            raise RuntimeError("Tokenization result exceeds int32_t capacity")

        # If the buffer is insufficient (returns a negative number), reallocate the buffer.
        if n_tokens < 0:
            n_tokens_alloc = -n_tokens
            tokens = (llama_cpp.llama_token * n_tokens_alloc)()
            n_tokens = llama_cpp.llama_tokenize(
                self.vocab, text, len(text), tokens, n_tokens_alloc, add_bos, special
            )
            if n_tokens < 0:
                raise RuntimeError(
                    f'Failed to tokenize: text="{text}" n_tokens={n_tokens}'
                )

        return tokens[:n_tokens]  # Slicing a ctypes array already returns a list.

    def token_to_piece(self, token: int, special: bool = False) -> bytes:
        """
        Convert a single token to bytes.
        Optimized to handle dynamic resizing for ultra-long tokens.
        """
        # Reuse the ctypes array type, keeping the actual buffer local to this call.
        buf = _TokenPieceBuffer()
        n = llama_cpp.llama_token_to_piece(self.vocab, token, buf, len(buf), 0, special)

        # If the token is very long (returns a negative number), redistribute it according to the returned size.
        if n < 0:
            size = -n
            buf = (ctypes.c_char * size)()
            n = llama_cpp.llama_token_to_piece(self.vocab, token, buf, size, 0, special)
            if n < 0:
                raise RuntimeError(f"Failed to get piece for token {token}")

        # return a buffer of n size.
        return bytes(buf[:n])

    def detokenize(self, tokens: List[int], special: bool = False) -> bytes:
        """Convert token IDs to bytes, retrying once if the output buffer is too small."""
        if not tokens:
            return b""

        n_tokens = len(tokens)
        if n_tokens > _INT32_MAX:
            raise OverflowError("Token count exceeds int32_t capacity")
        # ctypes passes a matching scalar by reference for a pointer argument.
        if n_tokens == 1:
            token_data = llama_cpp.llama_token(tokens[0])
        else:
            token_data = (llama_cpp.llama_token * n_tokens)(*tokens)

        # Note(JamePeng): Earlier CJK-heavy samples produced 4.0 to 5.04 bytes
        # per token, occasionally reaching 6. Budget five bytes per token plus
        # 32 bytes of slack so most inputs need only one native call. Longer
        # pieces can still use the exact-size retry below. With the Llama SPM
        # vocabulary, all 701 Chinese, Japanese and Korean samples fit on the
        # first call both before and after raising the minimum to 128 bytes.
        buffer_size = n_tokens * 5 + 32
        if buffer_size <= _DETOKENIZE_SMALL_BUFFER_SIZE:
            buffer = _DetokenizeSmallBuffer()
        else:
            buffer = (ctypes.c_char * min(buffer_size, _INT32_MAX))()

        retried = False
        while True:
            n_chars = llama_cpp.llama_detokenize(
                self.vocab, token_data, n_tokens, buffer, len(buffer), False, special
            )
            if n_chars >= 0:
                return buffer[:n_chars]
            if n_chars == -(1 << 31):
                raise OverflowError("Detokenization result exceeds int32_t capacity")
            if retried:
                raise RuntimeError("Failed to detokenize")
            buffer = ctypes.create_string_buffer(-n_chars)
            retried = True

    # Lora

    def load_lora(self, name: str, path: str):
        """Loads a LoRA adapter into VRAM without applying it yet."""
        # Skip if it's already loaded
        if name in self._lora_registry:
            return

        adapter = LlamaLoraAdapter(self.model, path)
        self._lora_registry[name] = adapter

        self._exit_stack.callback(adapter.free)

        if self.verbose:
            print(f"Loaded LoRA '{name}' into memory.")

    def unload_lora(self, name: str):
        """Actively unloads a specific LoRA to free up VRAM."""
        if name in self._lora_registry:
            adapter = self._lora_registry.pop(name)
            adapter.free()
            if self.verbose:
                print(f"Unloaded LoRA '{name}' and freed memory.")

    @property
    def loaded_lora_count(self) -> int:
        """
        Returns the total number of LoRA adapters currently loaded in VRAM.
        """
        return len(self._lora_registry)

    def list_loras(self) -> List[str]:
        """
        Returns a list of all registered LoRA names.
        """
        return list(self._lora_registry.keys())

    def unload_all_loras(self):
        """
        Iterates through the registry and forces VRAM release for all loaded LoRAs.
        """
        if not self._lora_registry:
            return

        # Cast keys to a list first to avoid RuntimeError:
        # 'dictionary changed size during iteration' when pop() is called inside unload_lora.
        loaded_names = list(self._lora_registry.keys())

        for name in loaded_names:
            self.unload_lora(name)

        if self.verbose:
            print(f"Successfully unloaded all {len(loaded_names)} LoRA adapters and cleared the registry.")

    # Extra

    def metadata_value(self, key: str) -> Optional[str]:
        """Read one GGUF metadata value without enumerating the model's keys."""
        encoded = key.encode("utf-8")
        buf = ctypes.create_string_buffer(128)
        size = llama_cpp.llama_model_meta_val_str(self.model, encoded, buf, len(buf))
        if size < 0:
            return None
        if size >= len(buf):
            buf = ctypes.create_string_buffer(size + 1)
            llama_cpp.llama_model_meta_val_str(self.model, encoded, buf, len(buf))
        return buf.value.decode("utf-8")

    def metadata(self) -> Dict[str, str]:
        metadata: Dict[str, str] = {}
        # Pre-allocate a 16KB buffer. This is large enough to handle almost all
        # metadata values (including gpt-oss large chat templates ~15KB) in a single pass,
        # eliminating the need for resize-and-retry in most cases.
        buffer_size = 16384
        buffer = ctypes.create_string_buffer(buffer_size)

        # Caching function references reduces the overhead of property lookups within loops.
        get_key_by_index = llama_cpp.llama_model_meta_key_by_index
        get_val_by_index = llama_cpp.llama_model_meta_val_str_by_index
        metadata_count = llama_cpp.llama_model_meta_count(self.model)
        # iterate over model keys
        for i in range(metadata_count):
            # 1. Get Key
            nbytes = get_key_by_index(self.model, i, buffer, buffer_size)
            # Handle buffer resize if the key exceeds current size
            if nbytes > buffer_size:
                buffer_size = nbytes + 1024
                buffer = ctypes.create_string_buffer(buffer_size)
                # Retry with the larger buffer
                nbytes = get_key_by_index(self.model, i, buffer, buffer_size)
            key = buffer.value.decode("utf-8")

            # 2. Get Value
            nbytes = get_val_by_index(self.model, i, buffer, buffer_size)
            # Handle buffer resize if the value exceeds current size
            if nbytes > buffer_size:
                buffer_size = nbytes + 1024
                buffer = ctypes.create_string_buffer(buffer_size)
                # Retry with the larger buffer
                nbytes = get_val_by_index(self.model, i, buffer, buffer_size)
            value = buffer.value.decode("utf-8")

            metadata[key] = value
        return metadata

    @staticmethod
    def default_params():
        """Get the default llama_model_params."""
        return llama_cpp.llama_model_default_params()


class LlamaLoraAdapter:
    """Wrapper for llama_adapter_lora_p to safely manage C++ memory lifecycle."""
    def __init__(self, model: llama_cpp.llama_model_p, path: str):
        """
        Initializes and loads the LoRA adapter into memory.

        Args:
            model: The pointer to the base Llama model.
            path: The file path to the LoRA adapter (.gguf).
        """
        self.path = path
        # Load the LoRA adapter from file into memory via llama.cpp API
        # Note: The path string must be encoded to UTF-8 bytes for ctypes compatibility.
        self.adapter = llama_cpp.llama_adapter_lora_init(
            model,
            path.encode("utf-8")
        )
        if not self.adapter:
            raise RuntimeError(f"Failed to load LoRA from {path}")

    def free(self):
        """
        Explicitly frees the underlying C++ memory allocated for the LoRA adapter.
        Should be called when the adapter is actively unloaded to instantly release VRAM.
        """
        # Check if the adapter exists and hasn't been freed yet
        if getattr(self, "adapter", None) is not None:
            llama_cpp.llama_adapter_lora_free(self.adapter)
            self.adapter = None
        self.path = None

    def __del__(self):
        self.free()

    @property
    def alora_invocation_tokens(self) -> List[int]:
        """
        Retrieves the list of invocation (trigger) tokens if this adapter is an ALoRA (Activation LoRA).
        Returns an empty list for standard LoRA adapters.
        """
        if getattr(self, "adapter", None) is None:
            return []

        # 1. Query the C++ backend for the exact number of trigger tokens
        n_tokens = llama_cpp.llama_adapter_get_alora_n_invocation_tokens(self.adapter)
        if n_tokens == 0:
            return []

        # 2. Retrieve the underlying C pointer to the contiguous array of tokens
        tokens_ptr = llama_cpp.llama_adapter_get_alora_invocation_tokens(self.adapter)

        # 3. Safely iterate through the C memory block and convert it into a native Python list
        return [tokens_ptr[i] for i in range(n_tokens)]


class LlamaContext:
    """Own a native ``llama_context`` and expose its low-level operations.

    The context stores runtime state such as the KV/recurrent memory, pending
    backend work, output buffers, samplers, and applied adapters. Most callers
    should use :class:`Llama`; this wrapper is intended for internal and
    advanced low-level use. Pointers returned by output accessors are owned by
    llama.cpp and remain valid only until the context reuses those buffers.
    Output and state-transfer accessors synchronize pending backend work;
    operations performed through the native memory handle do not generally add
    an implicit synchronization boundary.
    """

    def __init__(
        self,
        *,
        model: LlamaModel,
        params: llama_cpp.llama_context_params,
        verbose: bool = True,
    ):
        """Create a context for ``model`` using native context ``params``.

        Retaining params preserves its ctypes storage, but raw pointers cannot
        retain their Python owners. The caller must keep ctx_other and initial
        sampler owners alive until this context is closed, as required by C API.
        """
        self.model = model
        self.params = params
        self.verbose = verbose
        self._exit_stack = ExitStack()
        self.ctx = None

        ctx = llama_cpp.llama_init_from_model(self.model.model, self.params)

        if not ctx:
            raise RuntimeError(
                "Failed to create llama context with model. "
                "This may indicate that llama_context_params is out of sync with "
                "the bundled llama.cpp version, or that required context parameters "
                "were not initialized correctly."
            )

        if params.n_rs_seq > 0:
            n_rs_seq = llama_cpp.llama_n_rs_seq(ctx)
            n_ubatch = llama_cpp.llama_n_ubatch(ctx)
            if n_rs_seq > 0 and n_ubatch <= n_rs_seq + 1:
                llama_cpp.llama_free(ctx)
                raise ValueError(
                    f"Recurrent rollback requires n_ubatch > n_rs_seq + 1 "
                    f"(got n_ubatch={n_ubatch}, n_rs_seq={n_rs_seq})"
                )

        self.ctx = ctx

        self._loras_applied: bool = False
        self._lora_refs = ()
        self._cvec_applied: bool = False
        self._threadpool_refs = None
        # llama.cpp borrows callbacks and their user data. Keep callbacks from
        # the initial params alive just as set_abort_callback() does.
        self._abort_callback_ref = (
            self.params.abort_callback if bool(self.params.abort_callback) else None
        )
        self._abort_callback_data_ref = self.params.abort_callback_data
        # The native context borrows attached sampler pointers. Keep the Python
        # wrappers alive until they are detached or the context is closed.
        self._sampler_refs: Dict[int, "LlamaSampler"] = {}

    def close(self):
        """Release all resources, reporting the first error after cleanup."""
        errors = []

        def release(action):
            try:
                action()
            except Exception as exc:
                errors.append(exc)

        for batch in list(getattr(self, "_batch_ext_refs", ())):
            release(batch.close)
        for cache in list(getattr(self, "_checkpoint_caches", ())):
            release(cache.close)
        if hasattr(self, "_checkpoint_caches"):
            self._checkpoint_caches.clear()
        if getattr(self, "ctx", None) is not None:
            native = self.ctx
            self.ctx = None
            release(lambda: llama_cpp.llama_free(native))
        self.params = None

        if getattr(self, "_exit_stack", None) is not None and hasattr(self._exit_stack, "close"):
            release(self._exit_stack.close)
            self._exit_stack = None

        # The context no longer needs to keep its parent model alive once the
        # native context and its callbacks have been released.
        self.model = None
        self._lora_refs = ()
        self._loras_applied = False
        self._cvec_applied = False
        self._sampler_refs = {}
        self._threadpool_refs = None
        self._abort_callback_ref = None
        self._abort_callback_data_ref = None
        if errors:
            raise errors[0]

    def __del__(self):
        """Release native resources when the wrapper is garbage-collected."""
        try:
            self.close()
        except Exception:
            pass

    def _assert_ctx(self):
        """Raise when an operation is attempted on a closed context."""
        if not getattr(self, "ctx", None):
            raise RuntimeError(
                "LlamaContext is not initialized or has already been closed. "
                "Context-dependent llama.cpp operations cannot continue."
            )

    def n_ctx(self) -> int:
        """Return the total configured context capacity in tokens."""
        self._assert_ctx()
        return llama_cpp.llama_n_ctx(self.ctx)

    def n_ctx_seq(self) -> int:
        """Return the effective context capacity available to each sequence."""
        self._assert_ctx()
        return llama_cpp.llama_n_ctx_seq(self.ctx)

    def n_batch(self) -> int:
        """Return the maximum logical batch size accepted by the context."""
        self._assert_ctx()
        return llama_cpp.llama_n_batch(self.ctx)

    def n_ubatch(self) -> int:
        """Return the maximum physical micro-batch size used for graph execution."""
        self._assert_ctx()
        return llama_cpp.llama_n_ubatch(self.ctx)

    def n_spans_max(self) -> int:
        """Return the native span limit for one physical microbatch."""
        self._assert_ctx()
        return llama_cpp.llama_n_spans_max(self.ctx)

    def n_seq_max(self) -> int:
        """Return the maximum number of sequences supported by one batch."""
        self._assert_ctx()
        return llama_cpp.llama_n_seq_max(self.ctx)

    def n_rs_seq(self) -> int:
        """Return the configured recurrent-state snapshot capacity per sequence."""
        self._assert_ctx()
        return llama_cpp.llama_n_rs_seq(self.ctx)

    def pooling_type(self) -> int:
        """Return the active ``llama_pooling_type`` value."""
        self._assert_ctx()
        return llama_cpp.llama_pooling_type(self.ctx)

    # // Memory API

    def _register_checkpoint_cache(self, cache):
        """Track a borrower without extending its lifetime."""
        self._assert_ctx()
        if not hasattr(self, "_checkpoint_caches"):
            self._checkpoint_caches = weakref.WeakSet()
        self._checkpoint_caches.add(cache)
        cache._context_ref = weakref.ref(self)

    def _invalidate_checkpoints(
        self, seq_id: int = -1, *, suffix_start: Optional[int] = None,
        keep_seq_id: Optional[int] = None, device_only: bool = False,
    ) -> None:
        """Invalidate registered partial snapshots, not draft engine state.

        Raw C API calls and automatic SWA eviction bypass this bookkeeping.
        Callers still own token/output synchronization and shared-KV dependencies.
        """
        for cache in list(getattr(self, "_checkpoint_caches", ())):
            if device_only and not cache.on_device:
                continue
            cache._invalidate_memory(seq_id, suffix_start, keep_seq_id)

    def get_memory(self):
        """Return the context-owned native memory/KV-cache handle.

        The handle is non-owning and must not be freed by Python. Operations on
        it do not implicitly wait for pending graph execution.
        """
        self._assert_ctx()
        return llama_cpp.llama_get_memory(self.ctx)

    def memory_clear(self, data: bool):
        """Clear memory metadata and optionally zero the backing data buffers.

        This method does not synchronize pending backend work. Callers use it
        at reset or other established context boundaries.
        """
        memory = self.get_memory()
        self._invalidate_checkpoints()
        llama_cpp.llama_memory_clear(memory, data)

    def memory_seq_rm(self, seq_id: int, p0: int, p1: int) -> bool:
        """Remove sequence cells in ``[p0, p1)``.

        Negative bounds follow llama.cpp conventions: ``p0 < 0`` starts at
        zero and ``p1 < 0`` extends through the sequence end. Returns ``False``
        when the selected memory implementation cannot remove only that range.
        The operation does not synchronize pending backend work.
        """
        memory = self.get_memory()
        try:
            removed = llama_cpp.llama_memory_seq_rm(memory, seq_id, p0, p1)
        except BaseException:
            self._invalidate_checkpoints(seq_id)
            raise
        if removed and (p1 < 0 or p1 > max(0, p0)):
            self._invalidate_checkpoints(
                seq_id, suffix_start=max(0, p0) if p1 < 0 else None
            )
        return removed

    def memory_seq_cp(self, seq_id_src: int, seq_id_dst: int, p0: int, p1: int):
        """Copy source-sequence memory cells in ``[p0, p1)`` to a destination.

        Negative bounds follow the same convention as ``memory_seq_rm()``.
        This operation does not synchronize pending backend work.
        """
        memory = self.get_memory()
        if seq_id_src != seq_id_dst and (p1 < 0 or p1 > max(0, p0)):
            self._invalidate_checkpoints(seq_id_dst)
        llama_cpp.llama_memory_seq_cp(memory, seq_id_src, seq_id_dst, p0, p1)

    def memory_seq_keep(self, seq_id: int):
        """Keep only memory cells assigned to ``seq_id`` without synchronizing."""
        memory = self.get_memory()
        self._invalidate_checkpoints(keep_seq_id=seq_id)
        llama_cpp.llama_memory_seq_keep(memory, seq_id)

    def memory_seq_add(self, seq_id: int, p0: int, p1: int, delta: int):
        """Add ``delta`` to positions in ``[p0, p1)`` without synchronizing."""
        memory = self.get_memory()
        if delta != 0 and (p1 < 0 or p1 > max(0, p0)):
            self._invalidate_checkpoints(seq_id)
        llama_cpp.llama_memory_seq_add(memory, seq_id, p0, p1, delta)

    def memory_seq_div(self, seq_id: int, p0: int, p1: int, d: int):
        """Integer-divide positions in ``[p0, p1)`` without synchronizing."""
        memory = self.get_memory()
        if d != 1 and (p1 < 0 or p1 > max(0, p0)):
            self._invalidate_checkpoints(seq_id)
        llama_cpp.llama_memory_seq_div(memory, seq_id, p0, p1, d)

    def memory_seq_pos_max(self, seq_id: int) -> int:
        """Return the greatest cached position for ``seq_id``, or native sentinel."""
        return llama_cpp.llama_memory_seq_pos_max(self.get_memory(), seq_id)

    def memory_seq_pos_min(self, seq_id: int) -> int:
        """Return the smallest cached position for ``seq_id``, or native sentinel."""
        return llama_cpp.llama_memory_seq_pos_min(self.get_memory(), seq_id)

    def memory_can_shift(self) -> bool:
        """Return whether the active memory implementation supports position shifts."""
        return llama_cpp.llama_memory_can_shift(self.get_memory())

    # // State / sessions API

    def get_state_size(self) -> int:
        """Return the current full-state size in bytes for serialization.

        This is the actual save size, not a guaranteed upper bound for loading
        an arbitrary state produced by another context.
        """
        self._assert_ctx()
        return llama_cpp.llama_state_get_size(self.ctx)

    def get_state_data(self, dst:ctypes.Array[ctypes.c_uint8], size: int) -> int:
        """Synchronize and copy the complete context state into ``dst``.

        Returns the number of bytes written. ``dst`` must provide at least
        ``size`` writable bytes.
        """
        self._assert_ctx()
        return llama_cpp.llama_state_get_data(self.ctx, dst, size)

    def set_state_data(self, src:ctypes.Array[ctypes.c_uint8], size: int) -> int:
        """Synchronize, restore complete state from ``src``, and return bytes read."""
        self._assert_ctx()
        self._invalidate_checkpoints()
        return llama_cpp.llama_state_set_data(self.ctx, src, size)

    def load_state_file(
        self,
        path_session: bytes,
        tokens_out: ctypes.Array[llama_cpp.llama_token],
        n_token_capacity: ctypes.c_size_t,
        n_token_count_out: CtypesPointer[ctypes.c_size_t]
    ) -> bool:
        """Synchronize, then load complete state and token history from a file."""
        self._assert_ctx()
        self._invalidate_checkpoints()
        return llama_cpp.llama_state_load_file(self.ctx, path_session, tokens_out, n_token_capacity, n_token_count_out)

    def save_state_file(
        self,
        path_session: bytes,
        tokens: ctypes.Array[llama_cpp.llama_token],
        n_token_count: ctypes.c_size_t
    ) -> bool:
        """Synchronize, then save complete state and token history to a file."""
        self._assert_ctx()
        return llama_cpp.llama_state_save_file(self.ctx, path_session, tokens, n_token_count)

    def uses_kv_rows(self) -> bool:
        """Query the active KV rows path after context creation."""
        self._assert_ctx()
        return llama_cpp.llama_uses_kv_rows(self.ctx)

    def state_seq_compat_id(self) -> int:
        """Return the native compatibility ID for sequence layout and RoPE settings."""
        self._assert_ctx()
        return llama_cpp.llama_state_seq_compat_id(self.ctx)

    def get_state_seq_size(self, seq_id: int) -> int:
        """Return the exact host-serialized state size for one sequence."""
        self._assert_ctx()
        return llama_cpp.llama_state_seq_get_size(self.ctx, seq_id)

    def get_state_seq_data(self, dst: ctypes.Array[ctypes.c_uint8], size: int, seq_id: int) -> int:
        """Synchronize and copy one sequence state into ``dst``."""
        self._assert_ctx()
        return llama_cpp.llama_state_seq_get_data(self.ctx, dst, size, seq_id)

    def set_state_seq_data(self, src: ctypes.Array[ctypes.c_uint8], size: int, dest_seq_id: int) -> int:
        """Synchronize and restore serialized state into ``dest_seq_id``."""
        self._assert_ctx()
        self._invalidate_checkpoints(dest_seq_id)
        return llama_cpp.llama_state_seq_set_data(self.ctx, src, size, dest_seq_id)

    def load_state_seq_file(
        self,
        filepath: bytes,
        dest_seq_id: int,
        tokens_out: ctypes.Array[llama_cpp.llama_token],
        n_token_capacity: ctypes.c_size_t,
        n_token_count_out: CtypesPointer[ctypes.c_size_t]
    ) -> int:
        """Synchronize, then load sequence state and tokens into ``dest_seq_id``."""
        self._assert_ctx()
        self._invalidate_checkpoints(dest_seq_id)
        return llama_cpp.llama_state_seq_load_file(self.ctx, filepath, dest_seq_id, tokens_out, n_token_capacity, n_token_count_out)

    def save_state_seq_file(
        self,
        filepath: bytes,
        seq_id: int,
        tokens: ctypes.Array[llama_cpp.llama_token],
        n_token_count: ctypes.c_size_t
    ) -> int:
        """Synchronize, then save one sequence state and tokens to a file."""
        self._assert_ctx()
        return llama_cpp.llama_state_seq_save_file(self.ctx, filepath, seq_id, tokens, n_token_count)

    def get_state_seq_size_ext(self, seq_id: int, flags: llama_cpp.llama_state_seq_flags) -> int:
        """Return the sequence-state size for an extended serialization mode.

        ``flags`` can restrict the snapshot to partial/recurrent state and can
        request device-resident snapshots. Device snapshots are opaque and a
        subsequent capture for the same sequence invalidates the prior one.
        """
        self._assert_ctx()
        return llama_cpp.llama_state_seq_get_size_ext(self.ctx, seq_id, flags)

    def get_state_seq_data_ext(
        self,
        dst:ctypes.Array[ctypes.c_uint8],
        size: int,
        seq_id: int,
        flags: llama_cpp.llama_state_seq_flags
    ) -> int:
        """Synchronize and capture one sequence according to ``flags``.

        Returns the number of bytes or opaque handle bytes written to ``dst``.
        """
        self._assert_ctx()
        if flags & llama_cpp.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE:
            self._invalidate_checkpoints(seq_id, device_only=True)
        return llama_cpp.llama_state_seq_get_data_ext(self.ctx, dst, size, seq_id, flags)

    def set_state_seq_data_ext(
        self,
        src:ctypes.Array[ctypes.c_uint8],
        size: int,
        dest_seq_id: int,
        flags: llama_cpp.llama_state_seq_flags
    ) -> int:
        """Synchronize and restore an extended snapshot into ``dest_seq_id``."""
        self._assert_ctx()
        self._invalidate_checkpoints(dest_seq_id)
        return llama_cpp.llama_state_seq_set_data_ext(self.ctx, src, size, dest_seq_id, flags)

    # // Decoding API

    def encode(self, batch: Union[LlamaBatch, LlamaBatchExt], *, start: int = 0, count: Optional[int] = None):
        """Run an encoder batch without using the decoder KV cache.

        Raises ``RuntimeError`` for every nonzero native return code. On a
        native error, llama.cpp restores memory to its pre-call state.
        Extended batches support explicit logical ranges via start/count.
        """
        self._assert_ctx()
        if isinstance(batch, LlamaBatchExt):
            native = batch.render(self, start=start, count=count)
            return_code = llama_cpp.llama_process(self.ctx, llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_ENCODE, native)
        else:
            if start != 0 or count is not None:
                raise ValueError("Range submission requires LlamaBatchExt")
            return_code = llama_cpp.llama_encode(self.ctx, batch.batch)
        if return_code != 0:
            raise RuntimeError(f"llama_encode returned {return_code}")

    def decode(self, batch: Union[LlamaBatch, LlamaBatchExt], *, start: int = 0, count: Optional[int] = None) -> int:
        """
        Evaluate the batch of tokens using the transformer model.

        This method submits the decoder forward pass and updates context memory.
        A successful return does not establish a host-visible completion
        boundary; call ``synchronize()`` or an output accessor before consuming
        results or measuring completed device time. If memory is fragmented or
        out of space, it may return 1, indicating that the caller should reduce
        the batch size or evict idle sequences.

        Returns:
            0: Success.
            1: No KV slot available (Recoverable). The caller should implement a
               fallback strategy, such as reducing the batch size and retrying.
        For LlamaBatchExt, start/count select a logical input range; the builder
        is preserved so the caller can retry without editing native counters.

        Raises:
            ValueError: If the submission exceeds n_batch, or a non-causal
                submission exceeds n_ubatch.
            LlamaDecodeAbort: If the native abort callback interrupts decoding.
                Already processed micro-batches may remain in context memory.
            RuntimeError: If a fatal, non-recoverable error occurs during decoding.
        """
        self._assert_ctx()
        # Construction errors happen before processing and cannot mutate memory.
        extended = isinstance(batch, LlamaBatchExt)
        if extended:
            native = batch.render(self, start=start, count=count)
        elif start != 0 or count is not None:
            raise ValueError("Range submission requires LlamaBatchExt")
        elif batch.batch.n_tokens > self.n_batch():
            # Extended ranges already check this in render(). Older DLLs assert
            # on oversized legacy batches before they can return an error.
            raise ValueError("Batch exceeds context.n_batch(); submit a smaller batch")
        if not self.get_causal_attn():
            n_tokens = len(batch.submitted_indices) if extended else batch.batch.n_tokens
            n_ubatch = self.n_ubatch()
            if n_tokens > n_ubatch:
                raise ValueError(f"Non-causal decode requires n_ubatch >= submitted entries ({n_ubatch} < {n_tokens})")
        try:
            if extended:
                return_code = llama_cpp.llama_process(self.ctx, llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_DECODE, native)
            else:
                return_code = llama_cpp.llama_decode(self.ctx, batch.batch)
        except Exception as e:
            self._invalidate_checkpoints()
            raise RuntimeError(
                "llama_decode raised a native exception before returning a status code. "
                "This may indicate an invalid batch, invalid token id, corrupted context, "
                "backend memory issue, or native access violation."
            ) from e

        if return_code not in (0, 1):
            self._invalidate_checkpoints()

        if return_code == 0:
            return 0

        # 1 means "No KV slot available".
        # We explicitly return 1 instead of raising an exception so that the caller
        # can gracefully handle it via dynamic batch sizing (batch_size //= 2).
        elif return_code == 1:
            return 1

        # An abort is an expected control-flow signal, not a fatal backend
        # failure. Keep it distinct so the high-level wrapper can discard any
        # partially committed ubatches and finish the request normally.
        elif return_code == 2:
            raise LlamaDecodeAbort("llama_decode aborted by user callback")

        # Any other code indicates a fatal failure.
        error_map = {
            -1: "Invalid input batch (e.g. n_tokens == 0 or exceeding capacity)",
            -2: "Could not allocate space for the compute graph (VRAM exhausted)",
            -3: "Graph computation failed internally",
        }

        msg = error_map.get(return_code, "Unknown fatal internal error")
        raise RuntimeError(f"llama_decode failed (code {return_code}): {msg}")

    def process(self, batch: LlamaBatchExt, process_type: int, *, start: int = 0, count: Optional[int] = None) -> int:
        """Submit an extended batch, preserving encode/decode error semantics.

        This submits one logical range only. llama.cpp handles micro-batches;
        the caller controls retries and any splitting across process calls.
        """
        if not isinstance(batch, LlamaBatchExt):
            raise TypeError("process requires LlamaBatchExt")
        if process_type == llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_ENCODE:
            self.encode(batch, start=start, count=count)
            return 0
        if process_type == llama_cpp.llama_process_type.LLAMA_PROCESS_TYPE_DECODE:
            return self.decode(batch, start=start, count=count)
        raise ValueError(f"Invalid process type: {process_type}")

    def set_n_threads(self, n_threads: int, n_threads_batch: int):
        """
        Set the number of threads used for decoding

        Args:
            n_threads: the number of threads used for generation (single token)
            n_threads_batch: the number of threads used for prompt and batch processing (multiple tokens)
        """
        self._assert_ctx()
        llama_cpp.llama_set_n_threads(self.ctx, n_threads, n_threads_batch)

    def attach_threadpool(self, threadpool, threadpool_batch=None) -> None:
        """Attach externally owned ggml threadpools to this context.

        When ``threadpool_batch`` is omitted, llama.cpp uses ``threadpool`` for
        both generation and batch processing. The wrapper retains the supplied
        Python objects but does not take ownership of the native pools.
        """
        self._assert_ctx()
        if not threadpool:
            raise ValueError("threadpool must be a non-null ggml threadpool handle")
        self.synchronize()
        llama_cpp.llama_attach_threadpool(self.ctx, threadpool, threadpool_batch)
        self._threadpool_refs = (
            threadpool,
            threadpool if threadpool_batch is None else threadpool_batch,
        )

    def detach_threadpool(self) -> None:
        """Synchronize and detach externally owned ggml threadpools."""
        self._assert_ctx()
        self.synchronize()
        llama_cpp.llama_detach_threadpool(self.ctx)
        self._threadpool_refs = None

    def set_abort_callback(
        self,
        abort_callback: Optional[Callable[[ctypes.c_void_p], bool]],
        abort_callback_data: Optional[ctypes.c_void_p] = None,
    ) -> None:
        """Set or clear the callback checked during backend execution.

        Returning ``True`` requests that llama.cpp abort the current decode.
        The native context borrows the callback and data pointer, so both are
        retained until replacement, clearing, or context shutdown.
        """
        self._assert_ctx()
        if abort_callback is None:
            callback_ref = llama_cpp.ggml_abort_callback()
            data_ref = None
        elif isinstance(abort_callback, llama_cpp.ggml_abort_callback):
            callback_ref = abort_callback
            data_ref = abort_callback_data
        else:
            callback_ref = llama_cpp.ggml_abort_callback(abort_callback)
            data_ref = abort_callback_data

        llama_cpp.llama_set_abort_callback(self.ctx, callback_ref, data_ref)
        self._abort_callback_ref = None if abort_callback is None else callback_ref
        self._abort_callback_data_ref = data_ref

    def n_threads(self) -> int:
        """Get the number of threads used for generation of a single token."""
        self._assert_ctx()
        return llama_cpp.llama_n_threads(self.ctx)

    def n_threads_batch(self) -> int:
        """Get the number of threads used for prompt and batch processing (multiple token)."""
        self._assert_ctx()
        return llama_cpp.llama_n_threads_batch(self.ctx)

    def set_causal_attn(self, causal_attn: bool):
        """
        Set whether to use causal attention or not
        If set to true, the model will only attend to the past tokens
        """
        self._assert_ctx()
        llama_cpp.llama_set_causal_attn(self.ctx, causal_attn)

    def get_causal_attn(self) -> bool:
        """
        Returns whether the context is currently using causal attention
        """
        self._assert_ctx()
        return llama_cpp.llama_get_causal_attn(self.ctx)

    def synchronize(self):
        """Wait for all pending backend computation to finish.

        Output and state accessors synchronize implicitly, so an explicit call
        is normally unnecessary. It is useful when measuring phases or before
        sharing context-owned results with another backend/context.
        """
        self._assert_ctx()
        llama_cpp.llama_synchronize(self.ctx)

    def graph_reserve(self, n_tokens: int, n_seqs: int, n_outputs: int):
        """Reserve backend compute buffers for a prospective microbatch.

        llama.cpp rounds tokens up to a multiple of sequences. This resets
        the scheduler, so pending computation is synchronized first. It does
        not submit a batch or change sequence memory.

        The returned graph is borrowed from this context. Do not free it or
        keep using it after another reservation (including an internal one
        during evaluation) or context closure. This staging API requires a
        library exporting ``llama_graph_reserve``; missing symbols propagate
        the low-level binding's RuntimeError.
        """
        self._assert_ctx()
        dimensions = []
        for name, value in (("n_tokens", n_tokens), ("n_seqs", n_seqs),
                            ("n_outputs", n_outputs)):
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} must be an integer")
            value = operator.index(value)
            if not 1 <= value <= 0x7FFFFFFF:
                raise ValueError(f"{name} must be between 1 and INT32_MAX")
            dimensions.append(value)
        n_tokens, n_seqs, n_outputs = dimensions
        if n_seqs > self.n_seq_max():
            raise ValueError("n_seqs exceeds the context sequence capacity")
        rounded_tokens = ((n_tokens + n_seqs - 1) // n_seqs) * n_seqs
        if rounded_tokens > 0x7FFFFFFF:
            raise ValueError("rounded token count exceeds INT32_MAX")
        if n_outputs > rounded_tokens:
            raise ValueError("n_outputs exceeds the reserved token count")
        self.synchronize()
        graph = llama_cpp.llama_graph_reserve(self.ctx, n_tokens, n_seqs, n_outputs)
        if not graph:
            raise RuntimeError("LlamaContext.graph_reserve: failed to reserve graph")
        return graph

    def get_logits(self):
        """
        Token logits obtained from the last call to llama_decode()
        The logits for which llama_batch.logits[i] != 0 are stored contiguously
        in the order they have appeared in the batch.
        Rows: number of tokens for which llama_batch.logits[i] != 0
        Cols: n_vocab

        This accessor synchronizes pending backend work. The returned pointer
        references a context-owned buffer and must not be freed by Python.

        Returns:
            Pointer to the logits buffer of shape ``(n_outputs, n_vocab)``.
        """
        self._assert_ctx()
        logits = llama_cpp.llama_get_logits(self.ctx)
        if not logits:
            raise RuntimeError(f"LlamaContext.get_logits: failed to get logits")
        return logits

    def get_logits_ith(self, i: int):
        """
        Return logits for output row ``i`` from the last ``decode()`` call.

        Note:
            This accessor synchronizes and lazily restores user batch order.
            Negative indices count from the final output row. If a backend
            sampler is attached to the context, llama.cpp may return its compact
            sampled-logits row instead of a full ``n_vocab`` row; speculative
            callers query the corresponding sampled candidate/count APIs first.
            Without a backend sampler, the row contains ``n_vocab`` floats.
            The pointer is context-owned and may be invalidated by a later
            evaluation.
        """
        self._assert_ctx()
        logits = llama_cpp.llama_get_logits_ith(self.ctx, i)
        if not logits:
            raise RuntimeError(f"LlamaContext.get_logits_ith: invalid logits index {i}")
        return logits

    # // Backend sampling API

    def set_sampler(
        self, seq_id: int, sampler: Optional["LlamaSampler"]
    ) -> bool:
        """Attach or detach a backend sampler for ``seq_id``.

        The context borrows the native sampler pointer, so this wrapper retains
        a strong reference while it is attached. Passing ``None`` detaches the
        sampler. Changing an attached sampler can force graph reallocation.
        Pending backend work is synchronized before changing borrowed pointers.

        Returns:
            Whether llama.cpp accepted the sampler change.
        """
        self._assert_ctx()
        sampler_ptr = None
        if sampler is not None:
            sampler_ptr = getattr(sampler, "sampler", None)
            if not sampler_ptr:
                raise RuntimeError("Cannot attach a closed or invalid sampler")

        self.synchronize()
        changed = bool(llama_cpp.llama_set_sampler(self.ctx, seq_id, sampler_ptr))
        if changed and sampler is not None:
            self._sampler_refs[seq_id] = sampler
        else:
            # Native rejection also detaches the previous sampler. Exceptions
            # above leave ownership unchanged because completion is unknown.
            self._sampler_refs.pop(seq_id, None)
        return changed

    def get_sampled_token_ith(self, i: int) -> int:
        """Synchronize and return the backend-sampled token for output ``i``.

        Returns ``LLAMA_TOKEN_NULL`` when no backend token was sampled.
        """
        self._assert_ctx()
        return int(llama_cpp.llama_get_sampled_token_ith(self.ctx, i))

    def get_sampled_probs_ith(self, i: int):
        """Synchronize and return sampled probabilities for output ``i``.

        The context owns the returned pointer. It can be null when the attached
        sampler did not produce probabilities; use the matching count accessor
        before constructing a view.
        """
        self._assert_ctx()
        return llama_cpp.llama_get_sampled_probs_ith(self.ctx, i)

    def get_sampled_probs_count_ith(self, i: int) -> int:
        """Synchronize and return the sampled-probability count for output ``i``."""
        self._assert_ctx()
        return int(llama_cpp.llama_get_sampled_probs_count_ith(self.ctx, i))

    def get_sampled_logits_ith(self, i: int):
        """Synchronize and return sampled logits for output ``i``.

        The context owns the returned pointer. It can be null when the attached
        sampler did not retain logits; use the matching count accessor before
        constructing a view.
        """
        self._assert_ctx()
        return llama_cpp.llama_get_sampled_logits_ith(self.ctx, i)

    def get_sampled_logits_count_ith(self, i: int) -> int:
        """Synchronize and return the sampled-logit count for output ``i``."""
        self._assert_ctx()
        return int(llama_cpp.llama_get_sampled_logits_count_ith(self.ctx, i))

    def get_sampled_candidates_ith(self, i: int):
        """Synchronize and return sampled candidate token IDs for output ``i``.

        The pointer is context-owned. Only the prefix reported by
        ``get_sampled_candidates_count_ith()`` belongs to the sampled candidate
        set.
        """
        self._assert_ctx()
        return llama_cpp.llama_get_sampled_candidates_ith(self.ctx, i)

    def get_sampled_candidates_count_ith(self, i: int) -> int:
        """Synchronize and return the sampled-candidate count for output ``i``."""
        self._assert_ctx()
        return int(llama_cpp.llama_get_sampled_candidates_count_ith(self.ctx, i))

    def set_embeddings(self, embeddings: bool):
        """Enable or disable embedding output for subsequent graph evaluations."""
        self._assert_ctx()
        llama_cpp.llama_set_embeddings(self.ctx, embeddings)

    def get_embeddings(self):
        """Synchronize and return all unpooled output embeddings.

        The returned context-owned pointer is laid out as
        ``(n_outputs, n_embd_out)`` and may be invalidated by later evaluations.
        """
        self._assert_ctx()
        return llama_cpp.llama_get_embeddings(self.ctx)

    def get_embeddings_ith(self, i: int):
        """Synchronize and return the context-owned embedding row ``i``.

        Negative indices address rows from the end; an invalid index produces
        the native null pointer.
        """
        self._assert_ctx()
        return llama_cpp.llama_get_embeddings_ith(self.ctx, i)

    def get_embeddings_seq(self, seq_id: int):
        """Synchronize and return the pooled embedding for ``seq_id``."""
        self._assert_ctx()
        return llama_cpp.llama_get_embeddings_seq(self.ctx, seq_id)

    def get_embeddings_pool_span(self, span: int):
        """Borrow a span's output from the last evaluation, or NULL if absent.

        Copy n_embd_out floats for a pooled embedding or one float for an
        option score before evaluating another batch on this context.
        """
        self._assert_ctx()
        return llama_cpp.llama_get_embeddings_pool_span(self.ctx, span)

    def set_embeddings_nextn(self, enabled: bool, masked: bool) -> None:
        """Configure auxiliary NextN/DFlash output for subsequent evaluations.

        With ``masked=True``, rows are retained only for batch entries whose
        ``logits`` flag is set. With ``masked=False``, every batch row is
        retained. The meaning of each row is model-specific: it may contain an
        MTP hidden state, DFlash confidence, or a packed DFlash2 selector lattice.
        """
        self._assert_ctx()
        llama_cpp.llama_set_embeddings_nextn(self.ctx, enabled, masked)

    def set_embeddings_nextn_dev(self, enabled: bool) -> bool:
        """Request unmasked NextN device output, falling back to host if unavailable."""
        self._assert_ctx()
        return llama_cpp.llama_set_embeddings_nextn_dev(self.ctx, enabled)

    def set_ctx_state_src(self, source: Optional[LlamaContext]) -> bool:
        """Borrow a peer's NextN device state buffer, or detach with None."""
        self._assert_ctx()
        if source is not None:
            source._assert_ctx()
        return llama_cpp.llama_set_ctx_state_src(self.ctx, None if source is None else source.ctx)

    def _check_nextn_rows(self, row0: int, n_rows: int) -> None:
        """Bound transfers to batch rows plus one pending row per sequence."""
        if row0 < 0 or n_rows < 0 or row0 + n_rows > self.n_batch() + self.n_seq_max():
            raise ValueError("NextN row range exceeds the device buffer")

    def get_embeddings_nextn_rows(self, row0: int, n_rows: int) -> npt.NDArray[np.float32]:
        """Copy original-batch device rows into an owned float32 matrix."""
        self._assert_ctx()
        row0, n_rows = operator.index(row0), operator.index(n_rows)
        self._check_nextn_rows(row0, n_rows)
        rows = np.empty((n_rows, self.model.n_embd_nextn()), dtype=np.float32)
        if not llama_cpp.llama_get_embeddings_nextn_rows(
            self.ctx, row0, n_rows, rows.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ):
            raise RuntimeError("NextN device rows are unavailable or out of range")
        return rows

    def set_embeddings_nextn_rows(self, row0: int, rows) -> None:
        """Upload a matrix of hidden states into the NextN device buffer."""
        self._assert_ctx()
        row0 = operator.index(row0)
        data = np.ascontiguousarray(rows, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != self.model.n_embd_nextn():
            raise ValueError("NextN rows must have shape (n_rows, n_embd_nextn)")
        self._check_nextn_rows(row0, len(data))
        if not llama_cpp.llama_set_embeddings_nextn_rows(
            self.ctx, row0, len(data), data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ):
            raise RuntimeError("NextN device rows are unavailable or out of range")

    def get_embeddings_nextn(self):
        """Synchronize and return the complete auxiliary NextN output buffer.

        The pointer is context-owned and contains rows of ``n_embd_nextn`` floats.
        In masked mode rows follow enabled output rows; in unmasked mode they
        follow every raw batch token. The buffer may be invalidated by the next
        encode/decode call. ``set_embeddings_nextn()`` must have enabled it.
        """
        self._assert_ctx()
        embeddings = llama_cpp.llama_get_embeddings_nextn(self.ctx)
        if not embeddings:
            raise RuntimeError("LlamaContext.get_embeddings_nextn: output is unavailable")
        return embeddings

    def get_embeddings_nextn_ith(self, i: int):
        """Synchronize and return auxiliary NextN output row ``i``.

        In masked mode ``i`` uses ordinary output-row resolution and negative
        indices count from the last output. In unmasked mode ``i`` is a
        non-negative raw batch-token index. The returned pointer is owned by
        the context and may be invalidated by a later evaluation.
        """
        self._assert_ctx()
        embeddings = llama_cpp.llama_get_embeddings_nextn_ith(self.ctx, i)
        if not embeddings:
            raise RuntimeError(
                f"LlamaContext.get_embeddings_nextn_ith: invalid output index {i}"
            )
        return embeddings

    def set_embeddings_layer_inp(self, layer_id: int, enabled: bool) -> None:
        """Enable or disable capture of a target layer's input activations.

        ``layer_id`` is a model graph layer index. Some speculative models also
        use the terminal layer index as the final head-input tap when supported
        by the native graph builder. Changing this setting marks the backend
        scheduler for graph re-reservation; configure all taps before decoding.
        """
        self._assert_ctx()
        if layer_id < 0:
            raise ValueError("layer_id must be non-negative")
        llama_cpp.llama_set_embeddings_layer_inp(self.ctx, layer_id, enabled)

    def set_embeddings_layer_inp_attn(self, enabled: bool) -> bool:
        """Select attention inputs for all enabled taps before decoding, if supported."""
        self._assert_ctx()
        return llama_cpp.llama_set_embeddings_layer_inp_attn(self.ctx, enabled)

    def get_embeddings_layer_inp(self, layer_id: int):
        """Synchronize and return captured input activations for ``layer_id``.

        Capture is dense: rows correspond to every token in the most recent
        batch, independent of its ``logits`` flags, and each row has the target
        model's ``n_embd`` width. This is the layout consumed by DFlash feature
        gathering. The context owns and may reuse the returned buffer.
        """
        self._assert_ctx()
        if layer_id < 0:
            raise ValueError("layer_id must be non-negative")
        embeddings = llama_cpp.llama_get_embeddings_layer_inp(self.ctx, layer_id)
        if not embeddings:
            raise RuntimeError(
                f"LlamaContext.get_embeddings_layer_inp: layer {layer_id} output is unavailable"
            )
        return embeddings

    def set_embeddings_layer_inp_dev(self, enabled: bool) -> None:
        """Capture enabled layer inputs in a reusable device buffer.

        Configure before decoding. Rows follow input batch indices and layers
        follow ascending IDs. Host layer-input accessors are unavailable while
        this mode is enabled. Changing the setting synchronizes native work.
        """
        self._assert_ctx()
        llama_cpp.llama_set_embeddings_layer_inp_dev(self.ctx, enabled)

    def supports_embd_row(self) -> bool:
        """Whether this context can decode device rows captured by ctx_other."""
        self._assert_ctx()
        return llama_cpp.llama_supports_embd_row(self.ctx)

    def set_nextn_layer_offset(self, offset: int) -> None:
        """Select the appended NextN block used by a DECODER_MTP graph.

        The selected layer is ``n_layer() + offset``. Speculative decoding uses
        this to chain multiple trained NextN heads; zero selects the first head.
        """
        self._assert_ctx()
        if offset < 0:
            raise ValueError("NextN layer offset must be non-negative")
        llama_cpp.llama_set_nextn_layer_offset(self.ctx, offset)

    def get_ctx_other(self):
        """Return the optional non-owning peer context configured as ``ctx_other``.

        MTP and DFlash-family draft graphs use this association to access or
        share target-context resources. The returned native pointer must not be
        freed by this wrapper.
        """
        self._assert_ctx()
        return llama_cpp.llama_get_ctx_other(self.ctx)

    def reset_timings(self):
        """Start a new llama.cpp performance-counter interval.

        This resets the prompt-evaluation, token-evaluation, and graph-reuse
        counters and updates the interval start time.  It does not reset the
        model load time or lifetime graph-reallocation counters, and does not
        synchronize queued backend work; callers
        that cross an asynchronous decode boundary must synchronize first.
        """
        self._assert_ctx()
        llama_cpp.llama_perf_context_reset(self.ctx)

    def print_timings(self):
        """Print the current llama.cpp performance-counter interval.

        The native print function only reads the counters.  It does not
        synchronize queued backend work, so the caller must first ensure that
        the relevant decode output has been consumed or explicitly synchronize
        at an otherwise asynchronous boundary.
        """
        self._assert_ctx()
        llama_cpp.llama_perf_context_print(self.ctx)

    def perf_context(self) -> llama_cpp.llama_perf_context_data:
        """Return interval stats and lifetime graph-reallocation totals without syncing."""
        self._assert_ctx()
        return llama_cpp.llama_perf_context(self.ctx)

    # LoRA / ALoRA Dynamic Routing Methods

    def has_active_adapters(self) -> bool:
        return self._loras_applied or self._cvec_applied

    def clear_loras(self):
        """
        Clears all currently applied LoRA weights from the context.
        Restores the computational graph to the base model state.
        """
        self._assert_ctx()
        if not self._loras_applied:
            return
        if llama_cpp.llama_set_adapters_lora(self.ctx, None, 0, None) != 0:
            raise RuntimeError("LlamaContext.clear_loras: native detach failed")
        self._loras_applied = False
        self._lora_refs = ()

    def apply_loras(self, active_loras: List[Tuple["LlamaLoraAdapter", float]]):
        """
        Dynamically mounts a combination of LoRAs and their scales to the current context.
        This must be called immediately before evaluating/decoding the computation graph.

        Args:
            active_loras: A list of tuples containing (LlamaLoraAdapter instance, scale float).

        Successfully attached adapter objects are retained until replacement,
        detachment or context shutdown. Do not explicitly free attached adapters.
        """
        self._assert_ctx()
        # If no LoRAs are requested, ensure the context is wiped clean to prevent contamination
        if not active_loras:
            self.clear_loras()
            return

        n_adapters = len(active_loras)

        # 1. Dynamically construct contiguous C-array types required by the C++ backend
        AdapterArrayType = llama_cpp.llama_adapter_lora_p_ctypes * n_adapters
        ScaleArrayType = ctypes.c_float * n_adapters

        # 2. Instantiate the arrays in memory
        c_adapters = AdapterArrayType()
        c_scales = ScaleArrayType()

        # 3. Populate the C-arrays with the underlying adapter pointers and float scales
        for i, (adapter_obj, scale) in enumerate(active_loras):
            if not getattr(adapter_obj, "adapter", None):
                raise RuntimeError("Cannot attach a closed or invalid LoRA adapter")
            c_adapters[i] = adapter_obj.adapter
            c_scales[i] = scale

        # 4. Atomically apply the requested adapters to the computation graph
        ret = llama_cpp.llama_set_adapters_lora(
            self.ctx,
            c_adapters,
            n_adapters,
            c_scales
        )

        if ret != 0:
            raise RuntimeError("LlamaContext(apply_loras): Failed to set LoRA adapters dynamically.")

        self._loras_applied = True
        # Native loras stores borrowed adapter pointers, not ownership.
        self._lora_refs = tuple(adapter for adapter, _ in active_loras)

        if self.verbose:
            print(f"LlamaContext(apply_loras): Successfully applied {n_adapters} LoRA adapter(s) to the compute graph.")

    # Control Vector (CVec) Methods

    def clear_cvec(self):
        """
        Clears the currently loaded control vector from the context.
        Passing NULL (None) and zeros safely resets the graph.
        """
        self._assert_ctx()
        if not self._cvec_applied:
            return
        if llama_cpp.llama_set_adapter_cvec(self.ctx, None, 0, 0, 0, 0) != 0:
            raise RuntimeError("LlamaContext.clear_cvec: native detach failed")
        self._cvec_applied = False

    def apply_cvec(self, data: List[float], n_embd: int, il_start: int, il_end: int):
        """
        Dynamically applies a Control Vector (CVec) to the specified layer range.

        Args:
            data: Flattened 1D list of floats.
                  [CRITICAL_LAYOUT_RULE]: Based on llama.cpp source, the data buffer
                  is strictly mapped starting from Layer 1. Even if il_start > 1,
                  the `data` array must contain zero-padding for the skipped early layers.
                  Total length MUST be >= n_embd * il_end.
            n_embd: The embedding dimension of the model.
            il_start: The starting layer to apply the vector (inclusive, 1-indexed).
            il_end: The ending layer to apply the vector (inclusive).
        """
        self._assert_ctx()
        if not data:
            self.clear_cvec()
            return

        length = len(data)

        # Strictly validate length based on C++ buffer mapping rules
        # The C++ backend uses offset: off = n_embd * (il - 1).
        # To successfully write up to il_end, the buffer length must be at least n_embd * il_end.
        minimum_required_len = n_embd * il_end
        if length < minimum_required_len:
            raise ValueError(
                f"LlamaContext(apply_cvec): "
                f"[Memory Layout Error] Control vector data length ({length}) is too short. "
                f"llama.cpp requires the buffer to map continuously from Layer 1. "
                f"To apply up to layer {il_end}, length must be at least {minimum_required_len}."
            )

        # 1. Convert to C Array
        CFloatArrayType = ctypes.c_float * length
        c_data = CFloatArrayType(*data)

        # 2. Inject into graph
        ret = llama_cpp.llama_set_adapter_cvec(
            self.ctx,
            c_data,
            length,
            n_embd,
            il_start,
            il_end
        )

        # 3. Handle specific C++ boolean false (converted to -1)
        if ret != 0:
            raise RuntimeError(
                f"LlamaContext(apply_cvec): "
                f"C++ backend rejected the Control Vector. "
                f"Usually indicates n_embd ({n_embd}) does not match the model's actual embedding dimension."
            )

        self._cvec_applied = True

        if self.verbose:
            print(f"LlamaContext(apply_cvec): Applied Control Vector to layers {il_start}-{il_end} (Buffer size matched C++ layout).")

    # Utility functions

    @staticmethod
    def default_params():
        """Get the default llama_context_params."""
        return llama_cpp.llama_context_default_params()


@dataclass(frozen=True)
class LlamaBatchEntry:
    """One logical input. Position and row index are independent.

    Input embeddings and states are owned, contiguous float32 storage, shared by row views for
    bulk additions. Treat the exposed arrays as read-only.
    """

    token: Optional[int]
    embedding: Optional[npt.NDArray[np.float32]]
    position: Tuple[int, ...]
    seq_ids: Tuple[int, ...]
    output: bool = False
    pool_span: int = 0
    state: Optional[npt.NDArray[np.float32]] = None
    embd_row: Optional[int] = None
    state_row: Optional[int] = None
    attn_scope: int = 0



class LlamaBatchExt:
    """Build per-entry inputs for multimodal prompts and MTP decoding.

    Unlike the parallel arrays in ``LlamaBatch``, entries may carry different
    inputs when the native model/context supports interleaving:

    * ``add_token(s)``: vocabulary IDs resolved through the model's lookup table.
    * ``add_embedding(s)``: external features; media encoding is done separately.
    * ``add_token_embedding``: an ID and a token embedding for one entry.
      Paired entries cannot share a submitted range with unpaired entries.
    * ``state=`` / ``states=``: separate hidden states, e.g. from the MTP target.
      A submitted range must carry states on every entry or on none.
    * ``state_row=`` / ``state_rows=``: hidden rows borrowed from the context's
      state source. All submitted entries require one; host states cannot mix.
    * ``add_embd_row``: borrowed device features from ctx_other. Every entry in
      the submitted range must be a device row; consume before the peer decodes.
    * ``set_pool_span(index, span)`` assigns an entry to a pooling span.
      ``set_pool_span_type(span, role)`` configures the entire span. Unset
      roles use context pooling. Pass explicit IDs to retrieve outputs.
    * ``set_attn_scope(index, scope)`` assigns an attention scope to an entry.
    * ``attn_scope=`` / ``attn_scopes=``: for packed questions in a
      context without memory. Group 0 is shared state, positive IDs identify
      questions within the sequence.

    Single-entry methods append one input; bulk methods append a validated span.
    Text/paired positions are scalar; embedding positions have one or four axes
    depending on RoPE. Bulk positions are entry-major. ``output=True`` explicitly
    requests an output row; all entries default to False.

    Append operations do not run the model. Submit with ``ctx.decode(batch)`` or
    ``ctx.encode(batch)``. Logical size may exceed ``capacity()``; submit explicit
    ``start``/``count`` ranges that fit. There is no automatic chunking.
    ``submitted_indices`` and ``output_indices`` map the last rendered range.

    Embeddings are copied into owned float32 storage, then copied during native
    rendering. ``render()`` returns a borrowed pointer valid until render/reset/
    close. Context outputs must be consumed before subsequent processing.
    ``reset()`` clears inputs but retains native capacity; ``close()`` frees both.
    Closing the context closes its batches. Prefer a context manager for cleanup;
    the builder and context are not safe for concurrent use.
    """

    def __init__(self, *, context: LlamaContext):
        """Allocate a reusable native batch bound to an open context.

        Args:
            context (LlamaContext): Owning inference context, passed by keyword.
                Supplies the model, batch/sequence limits, and position layout.
                Kept alive until batch closure; submissions must use this context.
        """
        self._native = None
        self._finalizer = None
        self._entries: List[LlamaBatchEntry] = []
        self._pool_span_types: Dict[int, int] = {}
        self._pos_buffer = (llama_cpp.llama_pos * 4)()
        self.submitted_indices: Tuple[int, ...] = ()
        self.output_indices: Tuple[int, ...] = ()
        context._assert_ctx()
        self._context = context  # keep the context/model alive
        self._ctx = context.ctx
        self._capacity = context.n_batch()
        self._n_seq_max = context.n_seq_max()
        self._n_vocab = context.model.n_vocab()
        self._n_pos = 4 if context.model.rope_type() in (
            llama_cpp.llama_rope_type.LLAMA_ROPE_TYPE_MROPE,
            llama_cpp.llama_rope_type.LLAMA_ROPE_TYPE_IMROPE,
        ) else 1
        self._native = llama_cpp.llama_batch_ext_init(context.ctx)
        if not self._native:
            raise MemoryError("llama_batch_ext_init failed")
        try:
            # Capture the free function and pointer, never self. This also
            # handles cycles and interpreter shutdown without module lookups.
            self._finalizer = weakref.finalize(
                self, llama_cpp.llama_batch_ext_free, self._native
            )
        except BaseException:
            llama_cpp.llama_batch_ext_free(self._native)
            self._native = None
            raise
        if not hasattr(context, "_batch_ext_refs"):
            context._batch_ext_refs = weakref.WeakSet()
        context._batch_ext_refs.add(self)

    @staticmethod
    def _integer(value, name: str) -> int:
        """Convert an integer-like value to int; reject booleans and nonintegers."""
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be an integer")
        try:
            return operator.index(value)
        except TypeError as exc:
            raise ValueError(f"{name} must be an integer") from exc

    def _require_open(self):
        """Require a live native batch and its original open context."""
        if not self._native:
            raise RuntimeError("LlamaBatchExt has been closed")
        self._context._assert_ctx()
        if self._context.ctx != self._ctx:
            raise RuntimeError("LlamaBatchExt context has changed")

    def _seq_ids(self, seq_ids):
        """Deduplicate sequence IDs and validate them against context capacity."""
        ids = tuple(dict.fromkeys(self._integer(s, "seq_id") for s in seq_ids))
        if not ids or any(s < 0 or s >= self._n_seq_max for s in ids):
            raise ValueError("seq_ids must be nonempty and within context sequence capacity")
        return ids

    def _entry(self, token, embedding, position, seq_ids, output, pool_span, *, attn_scope, state=None, embd_row=None, state_row=None, validated_seq_ids=None):
        """Validate input metadata and construct a logical entry without copying features."""
        if token is not None:
            token = self._integer(token, "token")
            if not 0 <= token < self._n_vocab:
                raise ValueError("token is outside the context vocabulary")
        if embd_row is not None:
            embd_row = self._integer(embd_row, "embd_row")
            if not 0 <= embd_row <= 2**31 - 1:
                raise ValueError("embd_row must be a nonnegative int32")
            if token is not None or embedding is not None:
                raise ValueError("A device row cannot carry a token or embedding")
        if token is None and embedding is None and embd_row is None:
            raise ValueError("An entry requires a token, embedding or device row")
        if state_row is not None:
            state_row = self._integer(state_row, "state_row")
            if not 0 <= state_row <= 2**31 - 1 or state is not None:
                raise ValueError("state_row must be a nonnegative int32 without a host state")
        ids = self._seq_ids(seq_ids) if validated_seq_ids is None else validated_seq_ids
        n_pos = 1 if token is not None else self._n_pos
        if isinstance(position, (int, np.integer)):
            pos = (self._integer(position, "position"),)
        else:
            pos = tuple(self._integer(p, "position") for p in position)
        if len(pos) != n_pos or any(p < 0 or p > 2**31 - 1 for p in pos):
            raise ValueError(f"position requires {n_pos} nonnegative int32 values")
        span = self._nonnegative_int32(pool_span, "pool_span")
        scope = self._nonnegative_int32(attn_scope, "attn_scope")
        return LlamaBatchEntry(token, embedding, pos, ids, bool(output), span, state, embd_row, state_row, scope)

    @classmethod
    def _nonnegative_int32(cls, value, name: str) -> int:
        value = cls._integer(value, name)
        if not 0 <= value <= 2**31 - 1:
            raise ValueError(f"{name} must be a nonnegative int32")
        return value

    @staticmethod
    def _embedding(data, name="embedding"):
        """Copy a nonempty vector/matrix to owned, read-only contiguous float32 storage."""
        array = np.array(data, dtype=np.float32, order="C", copy=True)
        if array.ndim not in (1, 2) or array.size == 0:
            raise ValueError(f"{name} must be a nonempty vector or matrix")
        array.setflags(write=False)
        return array

    @classmethod
    def _states(cls, states, count):
        """Copy one state matrix and share its rows across a bulk insertion."""
        if states is None:
            return repeat(None, count)
        data = cls._embedding(states, "states")
        if data.ndim != 2 or len(data) != count:
            raise ValueError("states must be a 2-D matrix with one row per entry")
        return data

    @staticmethod
    def _entry_values(values, count, name):
        if values is None:
            return repeat(0, count)
        if len(values) != count:
            raise ValueError(f"{name} must have one value per entry")
        return values

    @property
    def entries(self) -> Tuple[LlamaBatchEntry, ...]:
        """Return a tuple snapshot of entries; their embedding arrays remain shared."""
        return tuple(self._entries)

    def _entry_index(self, index: int) -> int:
        self._require_open()
        index = self._integer(index, "index")
        if not 0 <= index < len(self):
            raise IndexError("Batch entry index out of range")
        return index

    def set_pool_span(self, index: int, span: int) -> None:
        """Assign a logical entry to an explicit span; zero clears its assignment."""
        index = self._entry_index(index)
        span = self._nonnegative_int32(span, "pool_span")
        self._entries[index] = replace(self._entries[index], pool_span=span)

    def set_pool_span_type(self, span: int, span_type: int) -> None:
        """Set the role of a positive span ID for subsequent renders until reset."""
        self._require_open()
        span = self._integer(span, "span")
        if not 1 <= span <= 2**31 - 1:
            raise ValueError("span must be a positive int32")
        role = llama_cpp.llama_pool_span_type(self._integer(span_type, "span_type"))
        if role:
            self._pool_span_types[span] = role
        else:
            self._pool_span_types.pop(span, None)

    def set_attn_scope(self, index: int, scope: int) -> None:
        """Set a logical entry's attention scope. Zero is shared across scopes."""
        index = self._entry_index(index)
        scope = self._nonnegative_int32(scope, "attn_scope")
        self._entries[index] = replace(self._entries[index], attn_scope=scope)

    def _render_pool_spans(self, entries, start: int) -> None:
        """Validate and assign spans within the submitted range only."""
        limit = self._context.n_spans_max()
        seen = set()
        idx = 0
        for span, run in groupby(entries, key=lambda e: e.pool_span):
            if span:
                if span in seen:
                    raise ValueError(f"Pool span {span} must occupy one contiguous run")
                seen.add(span)
                if len(seen) > limit:
                    raise ValueError(f"Too many pooling spans for one microbatch (n_spans_max={limit})")
                role = self._pool_span_types.get(span)
                if role:
                    self._check(llama_cpp.llama_batch_ext_set_pool_span_type(self._native, span, role),
                                "pool span type", start + idx)
            sequence = entries[idx].seq_ids
            for entry in run:
                if span:
                    if entry.seq_ids != sequence and set(entry.seq_ids) != set(sequence):
                        raise ValueError(f"Pool span {span} must have the same sequence IDs throughout")
                    self._check(llama_cpp.llama_batch_ext_set_pool_span(self._native, idx, span),
                                "pool span", start + idx)
                idx += 1

    def __len__(self) -> int:
        """Return the logical entry count, including embedding-only entries."""
        return len(self._entries)

    def n_tokens(self) -> int:
        """Return the logical entry count, as in len(self)."""
        return len(self)

    def capacity(self) -> int:
        """Return the maximum entries per native submission (context.n_batch())."""
        return self._capacity

    def add_token(self, token: int, position: int, seq_ids: Sequence[int] = (0,), output: bool = False, *, pool_span: int = 0, attn_scope: int = 0, state=None, state_row: Optional[int] = None) -> int:
        """Append one text entry and return its logical index (int).

        token (int): Vocabulary ID; position (int): Scalar model position.
        seq_ids (Sequence[int]): Context sequences sharing this entry, default (0,).
        output (bool): Request an output row, default False.
        pool_span (int): Pooling span ID, or zero for an unassigned entry.
        attn_scope (int): Shared state (0) or a packed question ID (> 0).
        state (array-like or None): Separate hidden state, copied when supplied.
        state_row (int or None): Borrow a NextN device state row instead of state."""
        self._require_open()
        state = None if state is None else self._embedding(state, "state")
        entry = self._entry(token, None, position, seq_ids, output, pool_span, attn_scope=attn_scope, state=state, state_row=state_row)
        self._entries.append(entry)
        return len(self) - 1

    def add_embd_row(
        self, row: int, position, seq_ids: Sequence[int] = (0,), output: bool = False,
        *, pool_span: int = 0, attn_scope: int = 0,
        state=None, state_row: Optional[int] = None,
    ) -> int:
        """Reference a device feature row from ctx_other; return its entry index.

        row (int): Nonnegative index in the peer's latest input batch.
        position (int or Sequence[int]): Scalar or four axes for M-RoPE.
        state (array-like or None): Separate hidden state, copied when supplied.
        state_row (int or None): Borrow a NextN device state row instead of state.
        The features are borrowed, without a host copy. Submit before the peer
        decodes again. Use valid source row indices; native processing checks
        whether the backend can read the peer's buffer.
        """
        self._require_open()
        state = None if state is None else self._embedding(state, "state")
        entry = self._entry(
            None, None, position, seq_ids, output, pool_span,
            attn_scope=attn_scope, embd_row=row, state=state, state_row=state_row,
        )
        self._entries.append(entry)
        return len(self) - 1

    def add_embedding(
        self, embedding, position, seq_ids: Sequence[int] = (0,), output: bool = False,
        *, pool_span: int = 0, attn_scope: int = 0,
        state=None, state_row: Optional[int] = None,
    ) -> int:
        """Copy one external feature entry and return its logical index (int).

        embedding (array-like): Vector or matrix forming one entry's payload.
        position (int or Sequence[int]): Scalar, or four axes for M-RoPE/IM-RoPE.
        seq_ids (Sequence[int]): Sequences sharing the entry, default (0,).
        output (bool): Request an output row, default False.
        state (array-like or None): Separate hidden state, copied when supplied.
        state_row (int or None): Borrow a NextN device state row instead of state."""
        self._require_open()
        state = None if state is None else self._embedding(state, "state")
        entry = self._entry(
            None, self._embedding(embedding), position, seq_ids, output, pool_span,
            attn_scope=attn_scope, state=state, state_row=state_row,
        )
        self._entries.append(entry)
        return len(self) - 1

    def add_token_embedding(
        self, token: int, embedding, position: int, seq_ids: Sequence[int] = (0,), output: bool = False,
        *, pool_span: int = 0, attn_scope: int = 0,
        state=None, state_row: Optional[int] = None,
    ) -> int:
        """Append a token ID and token embedding; return its logical index (int).

        token (int): Vocabulary ID; embedding (array-like): Copied feature payload.
        position (int): Scalar model position.
        seq_ids (Sequence[int]): Sequences sharing the entry, default (0,).
        output (bool): Request an output row, default False.
        state (array-like or None): Separate hidden state, copied when supplied.
        state_row (int or None): Borrow a NextN device state row instead of state.
        For MTP token IDs plus hidden states, use add_token(..., state=hidden).
        All entries submitted with this entry must also be paired."""
        self._require_open()
        state = None if state is None else self._embedding(state, "state")
        entry = self._entry(
            token, self._embedding(embedding), position, seq_ids, output, pool_span,
            attn_scope=attn_scope, state=state, state_row=state_row,
        )
        self._entries.append(entry)
        return len(self) - 1

    def add_tokens(
        self, tokens: Sequence[int], *, positions: Sequence[int], seq_ids: Sequence[int] = (0,),
        outputs: Optional[Sequence[bool]] = None, pool_spans: Optional[Sequence[int]] = None,
        attn_scopes: Optional[Sequence[int]] = None, states=None, state_rows: Optional[Sequence[int]] = None,
    ) -> Tuple[int, ...]:
        """Append a validated text span; return logical indices (Tuple[int, ...]).

        tokens (Sequence[int]): Vocabulary IDs; positions (Sequence[int]):
            One scalar model position per token.
        seq_ids (Sequence[int]): Common sequence IDs, default (0,).
        outputs (Optional[Sequence[bool]]): One flag per token; None means all False.
        pool_spans (Optional[Sequence[int]]): One pooling span ID per token, default 0.
        attn_scopes (Optional[Sequence[int]]): One attention scope per token, default 0.
        states (array-like or None): Matrix [entries, state_width], copied once.
        state_rows (Sequence[int] or None): One borrowed device row per entry, instead of states.
        Lengths must match; validation failure leaves existing entries unchanged."""
        self._require_open()
        return self._add_span(tokens, None, positions, seq_ids, outputs, pool_spans,
                              attn_scopes, states, state_rows)

    def add_embeddings(
        self, embeddings, *, positions: Sequence, seq_ids: Sequence[int] = (0,),
        outputs: Optional[Sequence[bool]] = None, pool_spans: Optional[Sequence[int]] = None,
        attn_scopes: Optional[Sequence[int]] = None, states=None, state_rows: Optional[Sequence[int]] = None,
    ) -> Tuple[int, ...]:
        """Copy a feature span once; return logical indices (Tuple[int, ...]).

        embeddings (array-like): Matrix [entries, width], one entry per row.
        positions (Sequence): Scalars, or [entries, 4] for M-RoPE/IM-RoPE.
        seq_ids (Sequence[int]): Common sequence IDs, default (0,).
        outputs (Optional[Sequence[bool]]): One flag per entry; None means all False.
        pool_spans (Optional[Sequence[int]]): One pooling span ID per entry, default 0.
        attn_scopes (Optional[Sequence[int]]): One attention scope per entry, default 0.
        states (array-like or None): Matrix [entries, state_width], copied once.
        state_rows (Sequence[int] or None): One borrowed device row per entry, instead of states.
        Lengths must match; validation failure leaves existing entries unchanged."""
        self._require_open()
        data = self._embedding(embeddings)
        if data.ndim != 2:
            raise ValueError("Bulk embeddings require a 2-D matrix")
        return self._add_span(None, data, positions, seq_ids, outputs, pool_spans,
                              attn_scopes, states, state_rows)

    def _add_span(self, tokens, embeddings, positions, seq_ids, outputs, pool_spans,
                  attn_scopes, states, state_rows):
        count = len(tokens) if tokens is not None else len(embeddings)
        if len(positions) != count or (outputs is not None and len(outputs) != count):
            name = "tokens" if tokens is not None else "embeddings"
            raise ValueError(f"{name}, positions and outputs must have equal lengths")
        ids = self._seq_ids(seq_ids)
        host_states = self._states(states, count)
        if state_rows is not None and (len(state_rows) != count or any(row is None for row in state_rows)):
            raise ValueError("state_rows must have one row index per entry")
        rows = repeat(None, count) if state_rows is None else state_rows
        flags = repeat(False, count) if outputs is None else outputs
        spans = self._entry_values(pool_spans, count, "pool_spans")
        scopes = self._entry_values(attn_scopes, count, "attn_scopes")
        entries_with_metadata = zip(
            repeat(None, count) if tokens is None else tokens,
            repeat(None, count) if embeddings is None else embeddings,
            positions, flags, spans, scopes, host_states, rows,
        )
        entries = [
            self._entry(
                token, embedding, pos, ids, output, span,
                attn_scope=scope, state=state, state_row=row, validated_seq_ids=ids,
            )
            for token, embedding, pos, output, span, scope, state, row in entries_with_metadata
        ]
        start = len(self)
        self._entries.extend(entries)
        return tuple(range(start, len(self)))

    def render(self, context: Optional[LlamaContext] = None, *, start: int = 0, count: Optional[int] = None):
        """Prepare a native range without processing; return a borrowed batch pointer.

        context (Optional[LlamaContext]): None or the original owning context.
        start (int): First logical index, default 0.
        count (Optional[int]): Entry count; None selects all remaining entries.
        The range must be nonempty and fit capacity(). Construction failures clear
        partial native rows; Python inputs survive. The pointer is valid until
        render/reset/close. Native processing checks architecture support."""
        self._require_open()
        if context is not None and context is not self._context:
            raise ValueError("Cannot submit LlamaBatchExt to a different context")
        start = self._integer(start, "start")
        count = len(self) - start if count is None else self._integer(count, "count")
        if start < 0 or count <= 0 or start + count > len(self):
            raise ValueError("Invalid or empty batch range")
        if count > self._capacity:
            raise ValueError("Batch range exceeds context.n_batch(); submit a smaller range")
        entries = self._entries[start:start + count]
        has_spans = any(e.pool_span for e in entries)
        if has_spans and count > self._context.n_ubatch():
            raise ValueError("A range with pooling spans must fit in one n_ubatch")
        if any(e.attn_scope for e in entries) and self._context.get_memory():
            raise ValueError("Nonzero attn_scope requires a context without memory")
        device_rows = sum(e.embd_row is not None for e in entries)
        if device_rows and device_rows != count:
            raise ValueError("Device rows cannot mix with token or embedding entries")
        state_rows = sum(e.state_row is not None for e in entries)
        if state_rows and (state_rows != count or any(e.state is not None for e in entries)):
            raise ValueError("Device state rows must be present on every entry without host states")
        widths = {e.embedding.size for e in entries if e.embedding is not None}
        if len(widths) > 1:
            raise ValueError("All submitted embeddings must have the same flattened width")
        paired = sum(e.token is not None and e.embedding is not None for e in entries)
        if paired and paired != count:
            raise ValueError("Paired token/embedding entries cannot mix with other entry types")
        state_widths = {e.state.size for e in entries if e.state is not None}
        if state_widths and any(e.state is None for e in entries):
            raise ValueError("State embeddings must be present on all submitted entries or on none")
        if len(state_widths) > 1:
            raise ValueError("All submitted state embeddings must have the same flattened width")
        self.submitted_indices = self.output_indices = ()
        llama_cpp.llama_batch_ext_clear(self._native)
        try:
            for i, e in enumerate(entries):
                embd = None
                if e.embedding is not None:
                    data = e.embedding
                    embd = llama_cpp.llama_embd(
                        data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        1 if data.ndim == 1 else data.shape[0], data.shape[-1],
                    )
                if e.embd_row is not None:
                    idx = llama_cpp.llama_batch_ext_add_embd_row(self._native, e.seq_ids[0], e.embd_row)
                elif e.token is not None:
                    idx = llama_cpp.llama_batch_ext_add_token(self._native, e.seq_ids[0], e.token)
                else:
                    idx = llama_cpp.llama_batch_ext_add_embd(self._native, e.seq_ids[0], embd)
                if idx != i:
                    raise RuntimeError(f"Native batch add failed at logical entry {start + i}: {idx}")
                for sid in e.seq_ids[1:]:
                    self._check(llama_cpp.llama_batch_ext_add_seq(self._native, idx, sid), "sequence", start + i)
                if e.token is not None and embd is not None:
                    self._check(llama_cpp.llama_batch_ext_set_embd_token(self._native, idx, embd), "embedding", start + i)
                if e.state is not None:
                    data = e.state
                    state = llama_cpp.llama_embd(
                        data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        1 if data.ndim == 1 else data.shape[0], data.shape[-1],
                    )
                    self._check(llama_cpp.llama_batch_ext_set_embd_state(self._native, idx, state), "state embedding", start + i)
                if e.state_row is not None:
                    self._check(llama_cpp.llama_batch_ext_set_embd_state_row(self._native, idx, e.state_row), "state row", start + i)
                pos = self._pos_buffer
                for j, value in enumerate(e.position):
                    pos[j] = value
                self._check(llama_cpp.llama_batch_ext_set_pos(self._native, idx, pos), "position", start + i)
                # Fresh native entries default to output=False.
                if e.output:
                    self._check(llama_cpp.llama_batch_ext_set_output_logits(self._native, idx, True), "output", start + i)
                if e.attn_scope:
                    self._check(llama_cpp.llama_batch_ext_set_attn_scope(self._native, idx, e.attn_scope),
                                "attention scope", start + i)
            if has_spans:
                self._render_pool_spans(entries, start)
        except BaseException:
            llama_cpp.llama_batch_ext_clear(self._native)
            raise
        self.submitted_indices = tuple(range(start, start + count))
        self.output_indices = tuple(start + i for i, e in enumerate(entries) if e.output)
        return self._native

    @staticmethod
    def _check(ok, field: str, index: int):
        """Raise RuntimeError with the logical index if a native setter rejects input."""
        if not ok:
            raise RuntimeError(f"Native batch rejected {field} at logical entry {index}")

    def reset(self):
        """Clear inputs and index mappings, retaining native capacity; also exposed as clear()."""
        self._require_open()
        llama_cpp.llama_batch_ext_clear(self._native)
        self._entries.clear()
        self._pool_span_types.clear()
        self.submitted_indices = self.output_indices = ()

    clear = reset

    def close(self):
        """Release native storage, Python inputs, and the context reference.

        Repeated calls are harmless. Python cleanup completes even if native free
        raises, and native ownership is disarmed to prevent a second free."""
        finalizer = self._finalizer
        self._finalizer = None
        self._native = None
        try:
            if finalizer is not None:
                finalizer()
        finally:
            self._entries.clear()
            self._pool_span_types.clear()
            self.submitted_indices = self.output_indices = ()
            context = getattr(self, "_context", None)
            if context is not None:
                refs = getattr(context, "_batch_ext_refs", None)
                if refs is not None:
                    refs.discard(self)
            self._context = None
            self._ctx = None

    def __enter__(self):
        """Require an open batch and return self for use in a with statement."""
        self._require_open()
        return self

    def __exit__(self, *_):
        """Close the batch on leaving a with statement; do not suppress exceptions."""
        self.close()

class LlamaBatch:
    def __init__(
        self,
        *,
        n_tokens: int,
        embd: int,
        n_seq_max: int,
        mixed: bool = False,
        verbose: bool = True
    ):
        # logical validity of parameters
        if n_tokens <= 0:
            raise ValueError(f"LlamaBatch[__init__]: n_tokens must be positive, got {n_tokens}")
        if embd < 0:
            raise ValueError(f"LlamaBatch[__init__]: embd must be non-negative, got {embd}")
        if n_seq_max <= 0:
            raise ValueError(f"LlamaBatch[__init__]: n_seq_max must be positive, got {n_seq_max}")
        if mixed and embd <= 0:
            raise ValueError("LlamaBatch[__init__]: mixed batch requires embd > 0.")

        self.n_tokens_capacity = n_tokens
        self.embd = embd
        self.n_seq_max = n_seq_max
        self.mixed = mixed
        self.verbose = verbose
        self._token_buf = None
        self._owns_token = False
        self._embd_view = None
        self._native_pos = None
        self._mrope_pos_buf = None
        self._exit_stack = ExitStack()
        self.batch = None

        # llama_batch_init allocates either batch.token or batch.embd:
        #
        #   embd == 0 -> token batch
        #   embd > 0  -> embedding batch
        #
        # Some llama.cpp paths, such as EAGLE3/MTP, manually create mixed
        # token+embd batches after initialization. This wrapper keeps that
        # possibility open, but add_token/add_sequence only support token input.
        batch = llama_cpp.llama_batch_init(
            self.n_tokens_capacity,
            self.embd,
            self.n_seq_max,
        )

        if batch is None:
            raise MemoryError(
                f"Failed to allocate memory for llama_batch via "
                f"llama_batch_init({n_tokens},{embd},{n_seq_max})"
            )

        # Take ownership before validating or allocating supplementary Python
        # buffers so close() can release the native allocation on every failure.
        self.batch = batch
        try:
            if mixed:
                if bool(batch.token):
                    raise RuntimeError(
                        "LlamaBatch[__init__]: expected batch.token to be NULL for "
                        "mixed embedding batch initialized with embd > 0."
                    )
                if not bool(batch.embd):
                    raise RuntimeError(
                        "LlamaBatch[__init__]: expected batch.embd to be non-NULL "
                        "for mixed batch."
                    )

                self._token_buf = (
                    llama_cpp.llama_token * self.n_tokens_capacity
                )()
                batch.token = self._token_buf
                self._owns_token = True

            if self.embd > 0:
                # Keep a 2-D NumPy view over the native embedding buffer. MTP
                # hidden rows are already contiguous float32 arrays, so assigning
                # through this view performs one native copy instead of one
                # Python/ctypes write per hidden element.
                self._embd_view = np.ctypeslib.as_array(
                    batch.embd,
                    shape=(self.n_tokens_capacity * self.embd,),
                ).reshape(self.n_tokens_capacity, self.embd)
        except BaseException:
            self.close()
            raise

    def close(self):
        """Manually free LlamaBatch resources."""
        # Drop the NumPy view before freeing the native storage it references.
        self._embd_view = None
        if getattr(self, "batch", None) is not None:
            try:
                if getattr(self, "_owns_token", False):
                    # batch.token points to a Python-owned ctypes buffer in mixed mode.
                    # llama_batch_free() would call free(batch.token), so clear it first.
                    self.batch.token = None
                if getattr(self, "_native_pos", None) is not None:
                    # Restore the malloc-owned pointer before llama_batch_free().
                    self.batch.pos = ctypes.cast(
                        ctypes.c_void_p(self._native_pos),
                        ctypes.POINTER(llama_cpp.llama_pos),
                    )
                llama_cpp.llama_batch_free(self.batch)
            except Exception:
                pass
            self.batch = None

        self._token_buf = None
        self._owns_token = False
        self._native_pos = None
        self._mrope_pos_buf = None

        if getattr(self, "_exit_stack", None) is not None and hasattr(self._exit_stack, "close"):
            self._exit_stack.close()
            self._exit_stack = None

    def __del__(self):
        self.close()

    def n_tokens(self) -> int:
        """
        Current number of tokens stored in the batch.
        """
        if self.batch is None: return 0
        return self.batch.n_tokens

    def capacity(self) -> int:
        """
        Total capacity of the batch.
        """
        return self.n_tokens_capacity

    def space_left(self) -> int:
        """
        Returns the number of empty slots remaining in the batch.
        Throws a RuntimeError if internal state implies an overflow.
        """
        if self.batch is None: return 0
        elif self.n_tokens_capacity >= self.batch.n_tokens:
            return self.n_tokens_capacity - self.batch.n_tokens
        else:
            raise RuntimeError(
                f"LlamaBatch Critical Error: n_tokens ({self.batch.n_tokens}) exceeds capacity "
                f"({self.n_tokens_capacity}). This implies a buffer overflow or "
                "corrupted internal state."
            )

    def reset(self):
        """
        Reset the logical batch counter.

        This does not free or clear the underlying C buffers. llama_decode only
        reads entries in [0, batch.n_tokens), so resetting n_tokens is enough and
        matches llama.cpp's reusable batch pattern.
        """
        if self.batch is None:
            return
        self.batch.n_tokens = 0

    def _require_open(self, where: str) -> None:
        if self.batch is None:
            raise RuntimeError(f"LlamaBatch.{where}: batch has been closed.")

    def _require_token_buffer(self, where: str) -> None:
        """
        Require that batch.token is available.

        llama_batch_init allocates batch.token only when embd == 0. Some advanced
        llama.cpp paths manually create mixed token+embd batches, but this Python
        token API should only write token ids when batch.token is non-null.
        """
        self._require_open(where)

        if self.mixed:
            raise RuntimeError(
                f"LlamaBatch.{where} is for token-only batches. "
                "Use add_token_embedding for mixed batches."
            )

        if not bool(self.batch.token):
            raise RuntimeError(
                f"LlamaBatch.{where} requires a token buffer, but batch.token is NULL. "
                "This batch was likely initialized as an embedding batch. Use a "
                "separate embedding or mixed-batch path instead."
            )

    def _validate_seq_ids(self, seq_ids: Sequence[int], where: str) -> int:
        n_seq_id = len(seq_ids)

        if n_seq_id <= 0:
            raise ValueError(f"LlamaBatch.{where}: seq_ids must not be empty.")

        if n_seq_id > self.n_seq_max:
            raise ValueError(
                f"LlamaBatch.{where}: token belongs to {n_seq_id} sequences, "
                f"but this batch was initialized with n_seq_max={self.n_seq_max}. "
                f"Increase n_seq_max to at least {n_seq_id} when constructing "
                "Llama, LlamaEmbedding, or LlamaBatch."
            )

        for seq_id in seq_ids:
            if not isinstance(seq_id, int):
                raise ValueError(
                    f"LlamaBatch.{where}: seq_id must be int, got "
                    f"{type(seq_id).__name__}."
                )

            if seq_id < 0:
                raise ValueError(
                    f"LlamaBatch.{where}: invalid seq_id {seq_id}; "
                    "sequence IDs must be non-negative integers."
                )

            if seq_id >= self.n_seq_max:
                required_n_seq_max = seq_id + 1
                raise ValueError(
                    f"LlamaBatch.{where}: seq_id={seq_id} exceeds the configured "
                    f"sequence capacity (n_seq_max={self.n_seq_max}; valid IDs "
                    f"are 0 through {self.n_seq_max - 1}). For parallel batching, "
                    f"initialize Llama or LlamaEmbedding with "
                    f"n_seq_max>={required_n_seq_max}, or create LlamaBatch "
                    "with that value. Use seq_id=0 when processing only one "
                    "sequence."
                )

        return n_seq_id

    def add_token(self, token: int, pos: int, seq_ids: Sequence[int], logits: bool):
        """
        Adds a single token to the batch.
        This is a high-performance method for appending a single token during the generation loop,
        avoiding the overhead of creating temporary lists required by add_sequence.

        Args:
            token: The integer ID of the token to add.
            pos: The logical sequence position (n_past) of this token.
            seq_ids: A sequence of sequence IDs this token belongs to (e.g., [0] for a standard single chat).
                     A single token can be part of multiple sequences simultaneously.
            logits: A boolean flag indicating whether the backend should compute logits for this token.
        """
        self._require_token_buffer("add_token")

        idx = self.batch.n_tokens
        if idx >= self.n_tokens_capacity:
            raise IndexError(f"LlamaBatch overflow[add_token]: Cannot add token. Capacity {self.n_tokens_capacity} reached.")

        self.batch.token[idx] = token
        self.batch.pos[idx] = pos

        n_seq_id = self._validate_seq_ids(seq_ids, "add_token")

        self.batch.n_seq_id[idx] = n_seq_id

        for i, seq_id in enumerate(seq_ids):
            self.batch.seq_id[idx][i] = seq_id
        self.batch.logits[idx] = logits

        self.batch.n_tokens += 1

    def add_sequence(
        self,
        token_array: Sequence[int],
        pos_array: Sequence[int],
        seq_ids: Sequence[int],
        logits_array: Sequence[bool]
    ):
        """
        Adds a sequence of tokens to the batch.

        Args:
            token_array: Token ids to evaluate.
            pos_array: Logical positions for each token.
            seq_ids: Sequence ids shared by every token in this call, usually [0].
                    A token can belong to multiple sequences, for example [0, 1],
                    matching llama.cpp's per-token seq_id list.
            logits_array: Whether to request logits/output for each token.
        """
        self._require_token_buffer("add_sequence")

        n_tokens = len(token_array)
        current_count = self.batch.n_tokens

        if len(pos_array) != n_tokens:
            raise ValueError(
                f"LlamaBatch.add_sequence: pos_array length mismatch: "
                f"{len(pos_array)} != {n_tokens}."
            )

        if len(logits_array) != n_tokens:
            raise ValueError(
                f"LlamaBatch.add_sequence: logits_array length mismatch: "
                f"{len(logits_array)} != {n_tokens}."
            )

        if current_count + n_tokens > self.n_tokens_capacity:
            raise IndexError(
                f"LlamaBatch overflow[add_sequence]: Cannot add {n_tokens} tokens. "
                f"Space left: {self.n_tokens_capacity - current_count}"
            )

        n_seq_id = self._validate_seq_ids(seq_ids, "add_sequence")

        for i in range(n_tokens):
            j = current_count + i

            self.batch.token[j] = token_array[i]
            self.batch.pos[j] = pos_array[i]

            self.batch.n_seq_id[j] = n_seq_id
            for k, seq_id in enumerate(seq_ids):
                self.batch.seq_id[j][k] = seq_id

            self.batch.logits[j] = logits_array[i]

        self.batch.n_tokens += n_tokens

    def _require_embedding_buffer(self, where: str) -> None:
        self._require_open(where)

        if self.mixed:
            raise RuntimeError(
                f"LlamaBatch.{where} is for embedding-only batches. "
                "Use add_token_embedding for mixed batches."
            )

        if self.embd <= 0:
            raise RuntimeError(
                f"LlamaBatch.{where} requires an embedding batch, but embd={self.embd}."
            )

        if not bool(self.batch.embd):
            raise RuntimeError(
                f"LlamaBatch.{where} requires batch.embd, but batch.embd is NULL."
            )

    def add_embedding(
        self,
        embedding: Sequence[float],
        pos: int,
        seq_ids: Sequence[int],
        logits: bool = False,
    ) -> None:
        """
        Add one embedding row to an embedding batch.

        This is for embd-only llama_batch input:
            batch.token == NULL
            batch.embd  != NULL

        Args:
            embedding: One embedding vector of length self.embd.
            pos: Logical sequence position.
            seq_ids: Sequence ids this embedding belongs to, usually [0].
            logits: Whether to request output for this row.
        """
        self._require_embedding_buffer("add_embedding")

        if len(embedding) != self.embd:
            raise ValueError(
                f"LlamaBatch.add_embedding: embedding length mismatch: "
                f"{len(embedding)} != embd({self.embd})."
            )

        idx = self.batch.n_tokens
        if idx >= self.n_tokens_capacity:
            raise IndexError(
                f"LlamaBatch overflow[add_embedding]: capacity "
                f"{self.n_tokens_capacity} reached."
            )

        n_seq_id = self._validate_seq_ids(seq_ids, "add_embedding")

        assert self._embd_view is not None
        self._embd_view[idx, :] = embedding

        self.batch.pos[idx] = pos
        self.batch.n_seq_id[idx] = n_seq_id

        for i, seq_id in enumerate(seq_ids):
            self.batch.seq_id[idx][i] = seq_id

        self.batch.logits[idx] = logits
        self.batch.n_tokens += 1

    def add_embeddings(
        self,
        embeddings: Sequence[float],
        *,
        pos_array: Sequence[int],
        seq_ids: Sequence[int],
        logits_array: Optional[Sequence[bool]] = None,
    ) -> None:
        """
        Add multiple embedding rows to an embedding batch.

        embeddings layout:
            row-major [n_tokens, self.embd]

        The number of rows is inferred from pos_array. This method supports
        embedding-only llama_batch inputs:

            batch.token == NULL
            batch.embd  != NULL

        It only supports one logical position per embedding row. Use
        add_embeddings_mrope for four-plane M-RoPE positions.
        """
        self._require_embedding_buffer("add_embeddings")

        n_tokens = len(pos_array)
        if n_tokens <= 0:
            raise ValueError("LlamaBatch.add_embeddings: pos_array must not be empty.")

        if logits_array is None:
            logits_array = [False] * n_tokens
        elif len(logits_array) != n_tokens:
            raise ValueError(
                f"LlamaBatch.add_embeddings: logits_array length mismatch: "
                f"{len(logits_array)} != {n_tokens}."
            )

        expected = n_tokens * self.embd
        if len(embeddings) != expected:
            raise ValueError(
                f"LlamaBatch.add_embeddings: embeddings length mismatch: "
                f"{len(embeddings)} != n_tokens({n_tokens}) * embd({self.embd}) = {expected}."
            )

        current_count = self.batch.n_tokens
        if current_count + n_tokens > self.n_tokens_capacity:
            raise IndexError(
                f"LlamaBatch overflow[add_embeddings]: cannot add {n_tokens} rows. "
                f"Space left: {self.n_tokens_capacity - current_count}."
            )

        n_seq_id = self._validate_seq_ids(seq_ids, "add_embeddings")

        assert self._embd_view is not None
        self._embd_view[
            current_count : current_count + n_tokens, :
        ] = np.asarray(embeddings, dtype=np.float32).reshape(n_tokens, self.embd)

        for i in range(n_tokens):
            j = current_count + i

            self.batch.pos[j] = int(pos_array[i])
            self.batch.n_seq_id[j] = n_seq_id

            for k, seq_id in enumerate(seq_ids):
                self.batch.seq_id[j][k] = int(seq_id)

            self.batch.logits[j] = int(logits_array[i])

        self.batch.n_tokens += n_tokens

    def enable_mrope_positions(self) -> None:
        """Replace the scalar position view with four Python-owned RoPE planes."""
        self._require_embedding_buffer("enable_mrope_positions")
        if self._mrope_pos_buf is not None:
            return

        self._native_pos = ctypes.cast(
            self.batch.pos, ctypes.c_void_p
        ).value
        self._mrope_pos_buf = (
            llama_cpp.llama_pos * (4 * self.n_tokens_capacity)
        )()
        self.batch.pos = ctypes.cast(
            self._mrope_pos_buf,
            ctypes.POINTER(llama_cpp.llama_pos),
        )

    def add_embeddings_mrope(
        self,
        embeddings: Sequence[float],
        *,
        pos_array: Sequence[Sequence[int]],
        seq_ids: Sequence[int],
        logits_array: Optional[Sequence[bool]] = None,
    ) -> None:
        """Add an embedding batch with four plane-major M-RoPE positions."""
        self._require_embedding_buffer("add_embeddings_mrope")
        if self.batch.n_tokens != 0:
            raise RuntimeError(
                "LlamaBatch.add_embeddings_mrope requires an empty batch"
            )

        positions = np.asarray(pos_array, dtype=np.int32)
        if positions.ndim != 2 or positions.shape[0] != 4:
            raise ValueError(
                "LlamaBatch.add_embeddings_mrope: pos_array must have shape "
                "[4, n_tokens]"
            )
        n_tokens = int(positions.shape[1])
        if n_tokens <= 0:
            raise ValueError(
                "LlamaBatch.add_embeddings_mrope: pos_array must not be empty."
            )
        if n_tokens > self.n_tokens_capacity:
            raise IndexError(
                f"LlamaBatch overflow[add_embeddings_mrope]: cannot add {n_tokens} rows. "
                f"Capacity: {self.n_tokens_capacity}."
            )
        if logits_array is None:
            logits_array = [False] * n_tokens
        elif len(logits_array) != n_tokens:
            raise ValueError(
                "LlamaBatch.add_embeddings_mrope: logits_array length mismatch: "
                f"{len(logits_array)} != {n_tokens}."
            )

        expected = n_tokens * self.embd
        if len(embeddings) != expected:
            raise ValueError(
                "LlamaBatch.add_embeddings_mrope: embeddings length mismatch: "
                f"{len(embeddings)} != n_tokens({n_tokens}) * embd({self.embd}) = {expected}."
            )
        n_seq_id = self._validate_seq_ids(seq_ids, "add_embeddings_mrope")
        self.enable_mrope_positions()

        assert self._embd_view is not None
        self._embd_view[:n_tokens, :] = np.asarray(
            embeddings, dtype=np.float32
        ).reshape(n_tokens, self.embd)
        pos_view = np.ctypeslib.as_array(
            self.batch.pos,
            shape=(4 * self.n_tokens_capacity,),
        )
        pos_view[: 4 * n_tokens] = positions.reshape(-1)

        for i in range(n_tokens):
            self.batch.n_seq_id[i] = n_seq_id
            for k, seq_id in enumerate(seq_ids):
                self.batch.seq_id[i][k] = int(seq_id)
            self.batch.logits[i] = int(logits_array[i])
        self.batch.n_tokens = n_tokens

    def _require_mixed_buffer(self, where: str) -> None:
        self._require_open(where)

        if not self.mixed:
            raise RuntimeError(
                f"LlamaBatch.{where} requires mixed=True batch."
            )

        if self.embd <= 0:
            raise RuntimeError(
                f"LlamaBatch.{where} requires mixed token+embedding batch, "
                f"but embd={self.embd}."
            )

        if not bool(self.batch.token):
            raise RuntimeError(
                f"LlamaBatch.{where} requires batch.token, but batch.token is NULL."
            )

        if not bool(self.batch.embd):
            raise RuntimeError(
                f"LlamaBatch.{where} requires batch.embd, but batch.embd is NULL."
            )

    def add_token_embedding(
        self,
        token: int,
        embedding: Sequence[float],
        pos: int,
        seq_ids: Sequence[int],
        logits: bool,
    ) -> None:
        """
        Add one mixed token+embedding row.

        This is for EAGLE3/MTP-style decoder inputs where each batch row contains:
            token id
            embedding vector
            position
            seq ids
            logits flag
        """
        self._require_mixed_buffer("add_token_embedding")

        if len(embedding) != self.embd:
            raise ValueError(
                f"LlamaBatch.add_token_embedding: embedding length mismatch: "
                f"{len(embedding)} != embd({self.embd})."
            )

        idx = self.batch.n_tokens
        if idx >= self.n_tokens_capacity:
            raise IndexError(
                f"LlamaBatch overflow[add_token_embedding]: capacity "
                f"{self.n_tokens_capacity} reached."
            )

        n_seq_id = self._validate_seq_ids(seq_ids, "add_token_embedding")

        self.batch.token[idx] = token

        assert self._embd_view is not None
        self._embd_view[idx, :] = embedding

        self.batch.pos[idx] = pos
        self.batch.n_seq_id[idx] = n_seq_id

        for i, seq_id in enumerate(seq_ids):
            self.batch.seq_id[idx][i] = seq_id

        self.batch.logits[idx] = logits
        self.batch.n_tokens += 1

class LlamaTokenDataArray:
    """
    Performance-optimized wrapper for llama_token_data_array.
    This class minimizes Python overhead by caching memory views and avoiding
    redundant memory allocations during the inference loop.
    """
    def __init__(self, *, n_vocab: int):
        self.n_vocab = n_vocab

        # Define the structure of llama_token_data to match the C++ memory layout.
        # id: token identifier (int32)
        # logit: raw prediction score (float32)
        # p: probability score (float32)
        self.candidates_data = np.empty(
            self.n_vocab,
            dtype=np.dtype(
                [("id", np.intc), ("logit", np.single), ("p", np.single)],
                align=True
            ),
        )

        # Optimization: Cache field views to bypass NumPy's expensive field lookup overhead.
        # Using these cached views allows for direct memory access in the inference loop.
        self._id_view = self.candidates_data["id"]
        self._logit_view = self.candidates_data["logit"]
        self._p_view = self.candidates_data["p"]

        # Initialization: Pre-generate a standard token ID sequence (0 to n_vocab - 1).
        # This acts as the 'golden' reference to reset the buffer after sorting operations.
        self._default_ids = np.arange(self.n_vocab, dtype=np.intc)
        self._id_view[:] = self._default_ids

        # Keep the original allocation separate from the sampler's mutable window.
        self._base_ptr = self.candidates_data.ctypes.data_as(llama_cpp.llama_token_data_p)
        self.candidates = llama_cpp.llama_token_data_array(
            data=self._base_ptr,
            size=self.n_vocab,
            selected=-1,
            sorted=False,
        )

    def copy_logits(self, logits: npt.NDArray[np.single]):
        """Restore the full vocabulary before sampling or grammar resampling."""
        self._logit_view[:] = logits
        self._id_view[:] = self._default_ids
        # Samplers can reorder candidates and XTC can also advance data.
        self.candidates.data = self._base_ptr
        self.candidates.size = self.n_vocab
        self.candidates.sorted = False
        self.candidates.selected = -1

    def selected_token(self) -> int:
        candidates = self.candidates
        selected = candidates.selected
        if not 0 <= selected < candidates.size:
            raise RuntimeError("Sampler did not select a valid candidate")
        return int(candidates.data[selected].id)

    def close(self):
        """
        Release internal NumPy buffers and C-structure references.
        """
        # Main structured NumPy buffer holding token data (id, logit, prob)
        self.candidates_data = None

        # Cached NumPy field views (avoid dangling references)
        self._id_view = None
        self._logit_view = None
        self._p_view = None

        # Precomputed default token id array
        self._default_ids = None

        # Setting to None ensures no stale pointer references remain.
        self.candidates = None
        self._base_ptr = None

    def __del__(self):
        # Ensures memory cleanup in case close() was not called explicitly.
        try:
            self.close()
        except Exception:
            pass


# Python wrappers over common/sampling structs
# common/common.h common_params_sampling

# enum common_sampler_type {
#     COMMON_SAMPLER_TYPE_NONE        = 0,
#     COMMON_SAMPLER_TYPE_DRY         = 1,
#     COMMON_SAMPLER_TYPE_TOP_K       = 2,
#     COMMON_SAMPLER_TYPE_TOP_P       = 3,
#     COMMON_SAMPLER_TYPE_MIN_P       = 4,
#   //COMMON_SAMPLER_TYPE_TFS_Z       = 5,
#     COMMON_SAMPLER_TYPE_TYPICAL_P   = 6,
#     COMMON_SAMPLER_TYPE_TEMPERATURE = 7,
#     COMMON_SAMPLER_TYPE_XTC         = 8,
#     COMMON_SAMPLER_TYPE_INFILL      = 9,
#     COMMON_SAMPLER_TYPE_PENALTIES   = 10,
#     COMMON_SAMPLER_TYPE_TOP_N_SIGMA = 11,
#     COMMON_SAMPLER_TYPE_ADAPTIVE_P  = 12,
# };

class CommonSamplerType(enum.IntEnum):
    NONE        = 0
    DRY         = 1
    TOP_K       = 2
    TOP_P       = 3
    MIN_P       = 4
    TYPICAL_P   = 6
    TEMPERATURE = 7
    XTC         = 8
    INFILL      = 9
    PENALTIES   = 10
    TOP_N_SIGMA = 11
    ADAPTIVE_P  = 12

    CUSTOM      = 99


# common/reasssoning-budget.h
#
# enum common_reasoning_budget_state {
#     REASONING_BUDGET_IDLE,         // waiting for start sequence
#     REASONING_BUDGET_COUNTING,     // counting down tokens
#     REASONING_BUDGET_FORCING,      // forcing budget message + end sequence
#     REASONING_BUDGET_WAITING_UTF8, // budget exhausted, waiting for UTF-8 completion
#     REASONING_BUDGET_DONE,         // passthrough forever
# };
class ReasoningBudgetState(enum.IntEnum):
    """
    State machine for the generic first-reasoning-block budget controller.

    This sampler only controls the first reasoning block. Once the first block
    naturally ends or is forcibly closed, the sampler enters DONE and becomes a
    permanent passthrough.
    """

    IDLE = 0          # Waiting for the first reasoning_start sequence.
    COUNTING = 1      # Counting generated tokens inside the first reasoning block.
    FORCING = 2       # Forcing reasoning_budget_message + reasoning_end.
    WAITING_UTF8 = 3  # Budget exhausted; waiting for a complete UTF-8 boundary.
    DONE = 4          # Permanent passthrough; later reasoning tags are ignored.


class TokenMatcher:
    """
    Incremental matcher for a multi-token sequence.
    Accepts None as tokens to represent no matcher.
    """
    def __init__(self, tokens: Optional[Sequence[int]]):
        # If None, matcher never matches anything
        self.tokens = list(tokens) if tokens is not None else []
        self.pos = 0

    def advance(self, token: int) -> bool:
        if not self.tokens:
            return False
        if token == self.tokens[self.pos]:
            self.pos += 1
            if self.pos >= len(self.tokens):
                self.pos = 0
                return True
        else:
            self.pos = 0
            if token == self.tokens[0]:
                self.pos = 1
        return False

    def reset(self) -> None:
        self.pos = 0


@dataclass
class LlamaSamplingParams:
    seed: int = llama_cpp.LLAMA_DEFAULT_SEED  # the seed used to initialize llama_sampler

    n_prev: int = 64                 # number of previous tokens to remember
    n_probs: int = 0                 # if greater than 0, output the probabilities of top n_probs tokens.
    min_keep: int = 0                # minimum candidates retained by probability filters; 0 adds no minimum
    top_k: int = 40                  # <= 0 to use vocab size
    top_p: float = 0.95              # 1.0 = disabled
    min_p: float = 0.05              # 0.0 = disabled
    xtc_probability: float = 0.0     # 0.0 = disabled
    xtc_threshold: float = 0.1       # > 0.5 disables XTC
    typical_p: float = 1.00          # typical_p, 1.0 = disabled
    temp: float = 0.80               # <= 0.0 to sample greedily, 0.0 to not output probabilities
    dynatemp_range: float = 0.00     # 0.0 = disabled
    dynatemp_exponent: float = 1.00  # controls how entropy maps to temperature in dynamic temperature sampler

    penalty_last_n: int = 64         # last n tokens to penalize (0 = disable penalty)
    penalty_repeat: float = 1.0      # 1.0 = disabled
    penalty_freq: float = 0.00       # 0.0 = disabled
    penalty_present: float = 0.00    # 0.0 = disabled

    dry_multiplier: float = 0.0      # 0.0 = disabled;      DRY repetition penalty for tokens extending repetition:
    dry_base: float = 1.75           # < 1.0 disables DRY; multiplier * base ^ (repeat length - allowed length)
    dry_allowed_length: int = 2      # tokens extending repetitions beyond this receive penalty
    dry_penalty_last_n: int = 64     # how many tokens to scan for repetitions (0 = disable penalty)

    adaptive_target: float = -1.0    # select tokens near this probability (valid range 0.0 to 1.0; negative = disabled)
    adaptive_decay: float = 0.90     # EMA decay for adaptation; history ≈ 1/(1-decay) tokens (0.0 - 0.99)
    mirostat: int = 0                # 0 = disabled, 1 = mirostat, 2 = mirostat 2.0
    top_n_sigma: float = -1.00       # -1.0 = disabled
    mirostat_tau: float = 5.00       # target entropy
    mirostat_eta: float = 0.10       # learning rate

    ignore_eos: bool = False
    no_perf: bool = False            # skip native sampler timing, keep the accept count
    timing_per_token: bool = False
    backend_sampling: bool = False
    user_sampling_config: int = 0    # bitfield to track user-specified samplers

    dry_sequence_breakers: List[str] = field(
        default_factory=lambda: ["\n", ":", "\"", "*"]  # default sequence breakers for DRY
    )

    # Reasoning Budget Params
    #
    # Generic first-reasoning-block budget control.
    #
    # This is intentionally model-agnostic:
    # - It does not infer model families.
    # - It does not guess reasoning tags from chat templates.
    # - Downstream code should pass reasoning_start / reasoning_end explicitly
    #   for models that do not use the default <think>...</think> tags.
    #
    # The sampler only controls the first visible reasoning block. After that
    # block naturally ends or is forcibly closed, later reasoning tags are ignored.
    # Matches llama.cpp CLI semantics:
    #   --reasoning-budget N
    reasoning_budget: int = -1       # -1 = unrestricted / disabled, 0 = immediate end, N > 0 = token budget

    # Token/text sequence that marks the beginning of the first reasoning block.
    # This sequence is tokenized with add_bos=False, special=True before building
    # the ReasoningBudgetSampler.
    reasoning_start: str = "<think>"

    # Token/text sequence that marks the natural end of the reasoning block.
    # When the budget is exhausted, the sampler forces:
    #   reasoning_budget_message + reasoning_end
    reasoning_end: str = "</think>"

    # Optional message injected before reasoning_end when the budget is exhausted.
    # Mirrors llama.cpp CLI semantics:
    #   --reasoning-budget-message MESSAGE
    #
    # Example forced text:
    #   "[reasoning budget exhausted]\n</think>"
    reasoning_budget_message: Optional[str] = None

    # True when the prompt/chat template has already inserted reasoning_start.
    #
    # In that case, the sampler will not see the start tag during generation, so
    # it must start directly in COUNTING state from the first generated token.
    reasoning_start_in_prompt: bool = False

    # Safety window for non-reasoning models.
    #
    # If reasoning_start is not generated within this many output tokens, the
    # sampler permanently switches to DONE and becomes a no-op. This prevents
    # later literal mentions of "<think>" in normal answer text from accidentally
    # activating the budget controller.
    #
    # Ignored when reasoning_start_in_prompt=True because counting starts from
    # the first generated token.
    #
    # Set to None to keep waiting for reasoning_start indefinitely.
    reasoning_start_max_tokens: Optional[int] = 32

    custom_samplers: List['CustomSampler'] = field(default_factory=list)

    samplers: List[CommonSamplerType] = field(
        default_factory=lambda: [
            CommonSamplerType.PENALTIES,
            CommonSamplerType.DRY,
            CommonSamplerType.TOP_N_SIGMA,
            # CommonSamplerType.CUSTOM,  # When logits_processor is used, CommonSamplerType.CUSTOM is automatically injected into the samplers.
            CommonSamplerType.TOP_K,
            CommonSamplerType.TYPICAL_P,
            CommonSamplerType.TOP_P,
            CommonSamplerType.MIN_P,
            CommonSamplerType.XTC,
            CommonSamplerType.TEMPERATURE,
        ]
    )

    grammar: str = ""
    grammar_lazy: bool = False
    grammar_triggers: List[Any] = field(default_factory=list)
    preserved_tokens: Set[int] = field(default_factory=set)

    logit_bias: List[llama_cpp.llama_logit_bias] = field(default_factory=list)
    logit_bias_eog: List[llama_cpp.llama_logit_bias] = field(default_factory=list)
    grammar_root: str = "root"

    @property
    def has_logit_bias(self) -> bool:
        return len(self.logit_bias) > 0

    def print_params(self) -> str:
        result = (
            f"\trepeat_last_n = {self.penalty_last_n}, repeat_penalty = {self.penalty_repeat:.3f}, "
            f"frequency_penalty = {self.penalty_freq:.3f}, present_penalty = {self.penalty_present:.3f}\n"

            f"\tdry_multiplier = {self.dry_multiplier:.3f}, dry_base = {self.dry_base:.3f}, "
            f"dry_allowed_length = {self.dry_allowed_length}, dry_penalty_last_n = {self.dry_penalty_last_n}\n"

            f"\ttop_k = {self.top_k}, top_p = {self.top_p:.3f}, min_p = {self.min_p:.3f}, "
            f"xtc_probability = {self.xtc_probability:.3f}, xtc_threshold = {self.xtc_threshold:.3f}, "
            f"typical_p = {self.typical_p:.3f}, top_n_sigma = {self.top_n_sigma:.3f}, temp = {self.temp:.3f}\n"

            f"\tmirostat = {self.mirostat}, mirostat_lr = {self.mirostat_eta:.3f}, "
            f"mirostat_ent = {self.mirostat_tau:.3f}, adaptive_target = {self.adaptive_target:.3f}, "
            f"adaptive_decay = {self.adaptive_decay:.3f}\n"

            f"\treasoning_budget = {self.reasoning_budget}, "
            f"reasoning_start = {self.reasoning_start!r}, reasoning_end = {self.reasoning_end!r}\n"

            f"\treasoning_budget_message = {self.reasoning_budget_message!r}, "
            f"reasoning_start_in_prompt = {self.reasoning_start_in_prompt}, "
            f"reasoning_start_max_tokens = {self.reasoning_start_max_tokens}"
        )
        return result

    def __repr__(self) -> str:
        return self.print_params()

class GrammarSampler:

    def __init__(self, model, grammar_str, lazy=False, triggers=None, root="root"):

        self.grammar = None
        self.model = None
        self.vocab = None

        if model is None:
            raise ValueError("model must not be None")

        self.model = model
        self.vocab = model.vocab

        definition = LlamaGrammar.from_string(grammar_str, root=root, triggers=triggers)
        triggers = definition.triggers

        if lazy:
            if not triggers:
                raise ValueError("lazy grammar requires at least one trigger")
            patterns, tokens = [], []
            for trigger in triggers or []:
                if isinstance(trigger, str):
                    if '\x00' in trigger:
                        raise ValueError("trigger patterns must contain no NUL characters")
                    patterns.append(trigger.encode("utf-8"))
                elif type(trigger) is int:
                    tokens.append(trigger)
                else:
                    raise TypeError("grammar triggers must be regex strings or token integers")
            c_patterns = (ctypes.c_char_p * len(patterns))(*patterns)
            c_tokens = (llama_cpp.llama_token * len(tokens))(*tokens)
            self.grammar = llama_cpp.llama_sampler_init_grammar_lazy_patterns(
                self.vocab, grammar_str.encode("utf-8"), root.encode("utf-8"),
                c_patterns, len(patterns), c_tokens, len(tokens),
            )
        else:
            self.grammar = llama_cpp.llama_sampler_init_grammar(
                self.vocab, grammar_str.encode("utf-8"), root.encode("utf-8")
            )

        if not self.grammar:
            raise RuntimeError("Failed to initialize grammar sampler")

    def apply(self, token_data):
        self._require_open()
        llama_cpp.llama_sampler_apply(self.grammar, token_data)

    def accept(self, token):
        self._require_open()
        llama_cpp.llama_sampler_accept(self.grammar, token)

    def reset(self):
        self._require_open()
        llama_cpp.llama_sampler_reset(self.grammar)

    def _require_open(self):
        if not self.grammar:
            raise RuntimeError("Grammar sampler is closed")

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        if self.grammar:
            try:
                llama_cpp.llama_sampler_free(self.grammar)
            except Exception:
                pass

        self.model = None
        self.vocab = None
        self.grammar = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

@dataclass
class LlamaSamplingContext:
    """
    High-level Python wrapper that manages the lifecycle and configuration
    of the llama.cpp sampler chain.
    """
    def __init__(
        self,
        params: LlamaSamplingParams = field(default_factory=LlamaSamplingParams),
        model: Optional[LlamaModel] = None,
        _existing_sampler: Optional[LlamaSampler] = None, # Internal use for cloning
    ):
        if model is None:
            raise RuntimeError("LlamaSamplingContext: model must not be None")
        self.model = model

        self.params = params
        # Initialize every resource-bearing attribute before performing work
        # that can fail. This keeps close() safe for partially initialized
        # instances.
        self.prev = None
        self._cur_p = None
        self.sampler_chain = None
        self.grammar_sampler = None
        self.reasoning_budget_sampler: Optional[ReasoningBudgetSampler] = None
        self._logits_view = None
        self._logits_ptr_addr = None
        self._single_token = None
        self._single_array = None

        self.vocab = llama_cpp.llama_model_get_vocab(model.model)
        self.n_vocab = model.n_vocab()

        # Llama resolves -1 against its runtime context before reaching here.
        # Standalone internal callers only have the model's training capacity.
        for name in ("penalty_last_n", "dry_penalty_last_n"):
            if getattr(self.params, name) == -1:
                setattr(self.params, name, self.model.n_ctx_train())

        # params.sampling.n_prev = std::max(params.sampling.n_prev, params.sampling.penalty_last_n);
        if self.params.penalty_last_n > 0:
            self.params.n_prev = max(
                self.params.n_prev,
                self.params.penalty_last_n
            )
        self.prev = deque(maxlen=max(self.params.n_prev, 32))

        self._single_token = llama_cpp.llama_token_data()
        self._single_array = llama_cpp.llama_token_data_array(
            data=ctypes.pointer(self._single_token),
            size=1,
            selected=-1,
            sorted=False,
        )

        # Sampler chain
        if _existing_sampler:
            self.sampler_chain = _existing_sampler
        else:
            self.sampler_chain = LlamaSampler(no_perf=params.no_perf)
            self._build_sampler_chain()

        # Grammar sampler
        if params.grammar:
            self.grammar_sampler = GrammarSampler(
                model,
                params.grammar,
                params.grammar_lazy,
                params.grammar_triggers,
                root=params.grammar_root,
            )

    def _build_sampler_chain(self):
        """
        Build sampler chain aligned with llama.cpp common_sampler_init
        Grammar is intentionally NOT part of the chain.
        """

        s = self.sampler_chain
        p = self.params
        m = self.model

        if m is None:
            raise RuntimeError("LlamaSamplingContext: Model required to build sampler chain firstly")

        if p.mirostat not in (0, 1, 2):
            raise ValueError("mirostat_mode must be 0, 1, or 2")
        use_adaptive_p = p.adaptive_target >= 0

        # --- 1. Logit Bias and Model Suppression ---
        # Match common_sampler_init: user biases followed by model suppression.
        # Keep params unchanged so cloning/rebuilding cannot accumulate entries.
        logit_bias = list(p.logit_bias)
        logit_bias.extend(
            llama_cpp.llama_logit_bias(token, float("-inf"))
            for token in m.suppress_tokens()
        )
        if logit_bias:
            s.add_logit_bias(m.n_vocab(), logit_bias)

        # --- 2. Penalties (Repetition) ---
        # Note: In some implementations, penalties come before other samplers
        if p.mirostat == 0 and CommonSamplerType.PENALTIES in p.samplers:
            s.add_penalties(
                self.n_vocab,
                p.penalty_last_n,
                p.penalty_repeat,
                p.penalty_freq,
                p.penalty_present
            )

        # --- 3. DRY (Don't Repeat Yourself) ---
        if p.mirostat == 0 and CommonSamplerType.DRY in p.samplers and m:
            s.add_dry(
                m,
                p.dry_multiplier,
                p.dry_base,
                p.dry_allowed_length,
                p.dry_penalty_last_n,
                p.dry_sequence_breakers
            )

        # --- 4. Reasoning Budget ---
        #
        # Install before top-k/top-p/min-p filters so the forced end token cannot
        # be removed from the candidate set before forcing happens.
        # This sampler only controls the first reasoning block. Later blocks are ignored.
        if p.reasoning_budget < -1:
            raise ValueError(
                "LlamaSamplingContext: reasoning_budget must be -1, 0, or a positive integer"
            )

        if p.reasoning_budget >= 0:
            start_tokens = None
            if not p.reasoning_start_in_prompt:
                start_tokens = m.tokenize(
                    p.reasoning_start.encode("utf-8"),
                    add_bos=False,
                    special=True,
                )
                if not start_tokens:
                    raise ValueError("LlamaSamplingContext: reasoning_start produced no tokens")

            end_tokens = m.tokenize(
                p.reasoning_end.encode("utf-8"),
                add_bos=False,
                special=True,
            )
            if not end_tokens:
                raise ValueError("LlamaSamplingContext: reasoning_end produced no tokens")

            forced_text = (p.reasoning_budget_message or "") + p.reasoning_end
            forced_tokens = m.tokenize(
                forced_text.encode("utf-8"),
                add_bos=False,
                special=True,
            )
            if not forced_tokens:
                raise ValueError("LlamaSamplingContext: reasoning forced text produced no tokens")

            rb_sampler = ReasoningBudgetSampler(
                model=m,
                reasoning_budget=p.reasoning_budget,
                start_tokens=start_tokens,
                end_tokens=end_tokens,
                forced_tokens=forced_tokens,
                initial_state=(
                    ReasoningBudgetState.COUNTING
                    if p.reasoning_start_in_prompt
                    else ReasoningBudgetState.IDLE
                ),
                start_max_tokens=p.reasoning_start_max_tokens,
                wait_utf8=True,
                verbose=getattr(m, "verbose", False),
            )

            # Keep a direct Python reference so force_reasoning_budget() can
            # manually transition COUNTING -> FORCING at runtime.
            self.reasoning_budget_sampler = rb_sampler

            s.add_custom(rb_sampler)

        # --- 5. Core Sampling Strategies (The "Filter" Loop) ---
        # We iterate through the list to preserve user-defined order for these specific samplers
        for stype in p.samplers:
            # Mirostat uses plain temperature and its own selection algorithm.
            # Keep Python callbacks active, but bypass the ordinary native filters.
            if p.mirostat != 0 and stype != CommonSamplerType.CUSTOM:
                continue
            if stype == CommonSamplerType.CUSTOM:
                if p.custom_samplers:
                    for cs in p.custom_samplers:
                        s.add_custom(cs)

            elif stype == CommonSamplerType.TOP_K:
                s.add_top_k(p.top_k)

            elif stype == CommonSamplerType.TOP_P:
                s.add_top_p(p.top_p, p.min_keep)

            elif stype == CommonSamplerType.MIN_P:
                s.add_min_p(p.min_p, p.min_keep)

            elif stype == CommonSamplerType.TYPICAL_P:
                s.add_typical(p.typical_p, p.min_keep)

            elif stype == CommonSamplerType.TEMPERATURE:
                s.add_temp_ext(p.temp, p.dynatemp_range, p.dynatemp_exponent)

            elif stype == CommonSamplerType.XTC:
                s.add_xtc(p.xtc_probability, p.xtc_threshold, p.min_keep, p.seed)

            elif stype == CommonSamplerType.TOP_N_SIGMA:
                s.add_top_n_sigma(p.top_n_sigma)

            elif stype == CommonSamplerType.INFILL:
                s.add_infill(m)

            elif stype == CommonSamplerType.ADAPTIVE_P:
                use_adaptive_p = True

        # --- 6. Final Distribution / Selection ---
        # Mirostat overrides standard greedy/dist sampling
        if p.mirostat == 1 and m:
            s.add_temp(p.temp)
            s.add_mirostat(m.n_vocab(), p.seed, p.mirostat_tau, p.mirostat_eta, 100)
        elif p.mirostat == 2:
            s.add_temp(p.temp)
            s.add_mirostat_v2(p.seed, p.mirostat_tau, p.mirostat_eta)
        else:
            if use_adaptive_p:
                s.add_adaptive_p(p.adaptive_target, p.adaptive_decay, p.seed)
            else:
                if p.temp == 0 and p.dynatemp_range <= 0:
                    s.add_greedy()
                else:
                    s.add_dist(p.seed)

    def reset(self):
        """
        Resets the internal state of all samplers in the chain.
        """
        self.prev.clear()

        if self.grammar_sampler:
            self.grammar_sampler.reset()

        if self.sampler_chain:
            self.sampler_chain.reset()

    def cp(self) -> 'LlamaSamplingContext':
        """
        Creates a deep copy of the sampling context.
        This clones the sampler chain state
        """
        # 1. Clone the sampler chain using llama_sampler_clone
        new_sampler_chain = self.sampler_chain.clone()

        # 2. Create new context wrapping the cloned chain
        new_ctx = LlamaSamplingContext(
            self.params,
            self.model,
            _existing_sampler=new_sampler_chain
        )

        # 3. Copy Python-side history
        new_ctx.prev = self.prev.copy()

        return new_ctx

    def accept(self, token: int, accept_grammar: bool):
        """
        Accepts a token into the sampler state.
        Call after sample() only. sample_and_accept() already updates sampler state.

        Args:
            token: The token ID selected.
        """
        if self.grammar_sampler and accept_grammar:
            self.grammar_sampler.accept(token)
        self.sampler_chain.accept(token)
        self.prev.append(token)

    def sample_and_accept(
        self,
        ctx: LlamaContext,
        idx: int = -1,
        *,
        logits: Optional[npt.NDArray[np.single]] = None,
    ) -> int:
        """Sample one generation output and advance the sampler exactly once."""
        if (
            logits is None
            and self.grammar_sampler is None
            and not self.params.custom_samplers
            and self.params.reasoning_budget < 0
            and not ctx._sampler_refs
        ):
            # llama_sampler_sample reuses the chain's candidates and accepts
            # the token internally. Only the Python history remains to update.
            token = self.sampler_chain.sample(ctx, idx)
            self.prev.append(token)
        else:
            token = self.sample(ctx, idx=idx, logits=logits)
            self.accept(token, accept_grammar=True)
        return token

    def sample(
        self,
        ctx: LlamaContext,
        idx: int = -1,
        grammar_first: bool = True,
        logits: Optional[npt.NDArray[np.single]] = None,
    ) -> int:

        # 1. Backend sampler shortcut. The accessor synchronizes pending work.
        sampled = ctx.get_sampled_token_ith(idx) if logits is None else llama_cpp.LLAMA_TOKEN_NULL
        if sampled != llama_cpp.LLAMA_TOKEN_NULL:
            if self.grammar_sampler:
                raise RuntimeError("Backend sampling + grammar unsupported")
            return int(sampled)

        # 2. Build cur_p from the full-vocabulary fallback logits.
        if logits is None:
            logits_ptr = ctx.get_logits_ith(idx)
            cur_addr = ctypes.addressof(logits_ptr.contents)
            if self._logits_ptr_addr != cur_addr:
                self._logits_view = np.ctypeslib.as_array(
                    logits_ptr, shape=(self.n_vocab,),
                )
                self._logits_ptr_addr = cur_addr
            logits_array = self._logits_view
        else:
            # A full native memory restore does not restore context outputs.
            # Sample the independently owned snapshot without consulting any
            # stale backend sampled token or output pointer.
            if logits.shape != (self.n_vocab,):
                raise ValueError("Sampling logits must contain the full vocabulary")
            logits_array = logits
        # 3. Prepare CPU candidates and copy logits.
        # Backend sampling returns before this point. Allocate the full-vocabulary
        # CPU candidate array only when a CPU sampler/grammar fallback actually
        # needs it; this matters for vocabularies with hundreds of thousands of
        # entries.
        if self._cur_p is None:
            self._cur_p = LlamaTokenDataArray(n_vocab=self.n_vocab)
        cur_p = self._cur_p

        cur_p.copy_logits(logits_array)

        # 4. grammar first
        if self.grammar_sampler and grammar_first:
            llama_cpp.llama_sampler_apply(
                self.grammar_sampler.grammar,
                ctypes.byref(cur_p.candidates)
            )

        # 5. sampling chain
        llama_cpp.llama_sampler_apply(
            self.sampler_chain.sampler,
            ctypes.byref(cur_p.candidates)
        )

        token = cur_p.selected_token()

        # 6. grammar rejection sampling
        if self.grammar_sampler and not grammar_first:

            self._single_token.id = token
            self._single_token.logit = 1.0
            self._single_token.p = 0.0
            self._single_array.selected = -1
            self._single_array.sorted = False

            llama_cpp.llama_sampler_apply(
                self.grammar_sampler.grammar,
                ctypes.byref(self._single_array)
            )

            if not np.isneginf(self._single_token.logit):
                return token

            # 7. resample
            cur_p.copy_logits(logits_array)

            llama_cpp.llama_sampler_apply(
                self.grammar_sampler.grammar,
                ctypes.byref(cur_p.candidates)
            )

            llama_cpp.llama_sampler_apply(
                self.sampler_chain.sampler,
                ctypes.byref(cur_p.candidates)
            )

            token = cur_p.selected_token()

        return token

    def close(self):
        """
        Release all sampling-related resources and break references
        to large buffers to allow Python GC to reclaim memory.

        This method must be called when the sampling context is no longer needed,
        especially in long-running services, to prevent memory retention.
        """

        # Free grammar sampler if it was initialized.
        # This releases underlying llama.cpp sampler memory.
        if getattr(self, "grammar_sampler", None):
            self.grammar_sampler.close()
            self.grammar_sampler = None

        # Free the sampler chain and all attached C samplers.
        if getattr(self, "sampler_chain", None):
            self.sampler_chain.close()
            self.sampler_chain = None

        # Clear the convenience reference used for manual reasoning-budget force.
        # The actual sampler lifetime is owned by sampler_chain.close().
        self.reasoning_budget_sampler = None

        # Release large token data buffer used during sampling.
        # Important for high-vocab models to avoid memory retention.
        if getattr(self, "_cur_p", None) is not None:
            try:
                self._cur_p.close()
            except Exception:
                pass
            self._cur_p = None

        # Clear token history deque to drop references.
        if getattr(self, "prev", None) is not None:
            self.prev.clear()
            self.prev = None

        # Remove NumPy view pointing to llama logits buffer.
        self._logits_view = None
        self._logits_ptr_addr = None

        # Break references to small C structs used in grammar rejection sampling.
        self._single_token = None
        self._single_array = None

        # A closed sampling context must not keep the model or configuration
        # graph alive merely because the wrapper itself is still referenced.
        self.vocab = None
        self.model = None
        self.params = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # --- Utilities ---

    def last(self) -> Optional[int]:
        """Returns the last sampled token."""
        return self.prev[-1] if self.prev else None

    def prev_str(self, ctx_main: LlamaContext, n: int) -> str:
        """
        Decodes the last n tokens into a string.
        Useful for debugging what the sampler chain "sees" as context.
        """
        if not self.prev:
            return ""
        # Get the last n tokens
        last_n_tokens = self.prev[-n:]
        # Use the model linked to the context to detokenize
        return ctx_main.model.detokenize(last_n_tokens).decode("utf-8", errors="replace")

    def force_reasoning_budget(self) -> bool:
        """
        Manually force the active reasoning-budget sampler to end thinking.

        This mirrors llama.cpp's common_sampler_reasoning_budget_force()
        behavior at the Python sampling-context level.

        Returns:
            True if the sampler was actively COUNTING inside the first reasoning
            block and was transitioned to FORCING.

            False if:
            - no reasoning-budget sampler is installed
            - the sampler is IDLE
            - the sampler is WAITING_UTF8
            - the sampler is already FORCING
            - the sampler is DONE

        Important:
            Calling this while already FORCING must not rewind force_pos. The
            underlying ReasoningBudgetSampler.force() handles this by allowing
            only COUNTING -> FORCING.
        """
        if self.reasoning_budget_sampler is None:
            return False

        return self.reasoning_budget_sampler.force()


class CustomSampler:
    """
    CPU sampler adapter backed by Python callbacks.

    Responsibilities:
    - Expose Python apply, accept, reset, free, and clone functions through
      llama_sampler_i callbacks.
    - Keep callback references alive while llama.cpp holds their function
      pointers.
    - Release the native sampler and break callback reference cycles on close.

    Backend sampling is intentionally unsupported. Every backend hook in
    llama_sampler_i is explicitly initialized to NULL, including backend_reset
    and copy_state, so llama.cpp keeps this sampler on the CPU callback path.
    """

    def __init__(
        self,
        apply_func: Callable[[llama_cpp.llama_token_data_array], None],
        accept_func: Optional[Callable] = None,
        reset_func: Optional[Callable] = None,
        free_func: Optional[Callable] = None,
        clone_func: Optional[Callable] = None,
        name: str = "custom",
    ):
        if not callable(apply_func):
            raise TypeError("apply_func must be callable")

        self.apply_func = apply_func
        # Convert the name to bytes for C compatibility
        self.name_bytes = name.encode("utf-8")

        # Define internal Python callbacks
        def _cb_name(_):
            return self.name_bytes

        def _cb_apply(_, cur_p):
            if cur_p:
                self.apply_func(cur_p.contents)

        def _cb_accept(_, token):
            if accept_func:
                accept_func(token)

        def _cb_reset(_):
            if reset_func:
                reset_func()

        def _cb_free(_):
            if free_func:
                free_func()

        def _cb_clone(_):
            if clone_func:
                return clone_func()
            return None

        self._cb_name_ref = llama_cpp.llama_sampler_name_fn(_cb_name)
        self._cb_apply_ref = llama_cpp.llama_sampler_apply_fn(_cb_apply)
        self._cb_accept_ref = llama_cpp.llama_sampler_accept_fn(_cb_accept)
        self._cb_reset_ref = llama_cpp.llama_sampler_reset_fn(_cb_reset)
        self._cb_free_ref = llama_cpp.llama_sampler_free_fn(_cb_free)
        self._cb_clone_ref = llama_cpp.llama_sampler_clone_fn(_cb_clone)

        # Build the CPU-facing llama_sampler_i callback table.
        self.llama_sampler_i = llama_cpp.llama_sampler_i()

        self.llama_sampler_i.name = self._cb_name_ref
        self.llama_sampler_i.apply = self._cb_apply_ref
        self.llama_sampler_i.accept = self._cb_accept_ref
        self.llama_sampler_i.reset = self._cb_reset_ref
        self.llama_sampler_i.free = self._cb_free_ref
        self.llama_sampler_i.clone = self._cb_clone_ref

        # Explicitly disable every backend hook instead of relying on ctypes
        # zero-initialization. Python-backed samplers operate through the CPU
        # callbacks above and do not own backend sampling graph state.
        self.llama_sampler_i.backend_init = ctypes.cast(
            0, llama_cpp.llama_sampler_backend_init_fn
        )
        self.llama_sampler_i.backend_accept = ctypes.cast(
            0, llama_cpp.llama_sampler_backend_accept_fn
        )
        self.llama_sampler_i.backend_apply = ctypes.cast(
            0, llama_cpp.llama_sampler_backend_apply_fn
        )
        self.llama_sampler_i.backend_set_input = ctypes.cast(
            0, llama_cpp.llama_sampler_backend_set_input_fn
        )
        self.llama_sampler_i.backend_reset = ctypes.cast(
            0, llama_cpp.llama_sampler_backend_reset_fn
        )
        self.llama_sampler_i.copy_state = ctypes.cast(
            0, llama_cpp.llama_sampler_copy_state_fn
        )

        self.sampler_p = llama_cpp.llama_sampler_init(
            ctypes.pointer(self.llama_sampler_i),
            None
        )

        if not self.sampler_p:
            raise RuntimeError("Failed to initialize custom sampler")

    def get_sampler(self) -> llama_cpp.llama_sampler_p:
        """Returns the underlying C pointer to the initialized sampler."""
        return self.sampler_p

    def close(self):
        """Safely releases C memory and breaks Python reference cycles."""
        if hasattr(self, 'sampler_p') and self.sampler_p:
            try:
                llama_cpp.llama_sampler_free(self.sampler_p)
            except Exception:
                pass
            self.sampler_p = None

        self.llama_sampler_i = None
        self._cb_name_ref = None
        self._cb_apply_ref = None
        self._cb_accept_ref = None
        self._cb_reset_ref = None
        self._cb_free_ref = None
        self._cb_clone_ref = None
        self.apply_func = None

    def __del__(self):
        """Fallback cleanup if the object is GC before close() is called."""
        self.close()


class ReasoningBudgetSampler(CustomSampler):
    """
    Generic first-reasoning-block budget sampler.

    This sampler is intentionally model-agnostic. It does not infer model
    families, inspect chat templates, or guess reasoning tags. The caller is
    responsible for passing the correct reasoning_start and reasoning_end token
    sequences.

    Behavior:
        1. Wait for the first reasoning_start token sequence, unless the prompt
           already inserted it and initial_state is COUNTING.
        2. Count accepted tokens inside the first reasoning block.
        3. If reasoning_end appears naturally, switch to DONE.
        4. If the budget is exhausted first, force:
               reasoning_budget_message + reasoning_end
           token by token.
        5. Once DONE, remain passthrough forever. Later reasoning tags are ignored.

    This mirrors the core idea of llama.cpp's reasoning-budget sampler while
    keeping the Python API small and explicit.

    As a CustomSampler subclass, this remains CPU/Python-backed. Its backend
    hooks, including backend_reset and copy_state, stay disabled; runtime state
    is managed by the regular _accept(), _apply(), _reset(), and _clone()
    callbacks instead.
    """

    def __init__(
        self,
        *,
        model: LlamaModel,
        reasoning_budget: int,
        start_tokens: Optional[Sequence[int]],
        end_tokens: Sequence[int],
        forced_tokens: Sequence[int],
        initial_state: ReasoningBudgetState = ReasoningBudgetState.IDLE,
        start_max_tokens: Optional[int] = 32,
        wait_utf8: bool = True,
        verbose: bool = False,
    ):
        """
        Initialize the reasoning budget sampler.

        Args:
            model:
                The active LlamaModel wrapper. Used for token_to_piece() when
                checking UTF-8 boundaries.

            reasoning_budget:
                Token budget inside the first reasoning block.
                Must be >= 0 here. The disabled value -1 is handled before this
                sampler is created.

                0:
                    Force the end sequence immediately after reasoning starts.

                N > 0:
                    Allow at most N accepted tokens inside the reasoning block.

            start_tokens:
                Token sequence that starts reasoning budget counting.
                Must be provided when initial_state is IDLE.
                Can be None when initial_state is COUNTING, which is used when
                the prompt/chat template has already inserted reasoning_start.

            end_tokens:
                Token sequence that naturally ends the reasoning block.

            forced_tokens:
                Token sequence forced when the budget is exhausted. This should
                normally be tokenized from:
                    reasoning_budget_message + reasoning_end

            initial_state:
                Initial state of the sampler.
                IDLE:
                    Wait for start_tokens during generation.
                COUNTING:
                    Start counting from the first generated token. Use this when
                    reasoning_start is already present in the prompt.

            start_max_tokens:
                Safety window for non-reasoning models. If start_tokens are not
                observed within this many generated tokens, the sampler switches
                to DONE and becomes a no-op. Set to None to wait indefinitely.

            wait_utf8:
                If True, when the budget is exhausted on an incomplete UTF-8
                token piece, wait until a complete UTF-8 boundary before forcing
                the end sequence.

            verbose:
                If True, print high-level reasoning-budget state transitions to
                stderr. Logging is intentionally limited to transitions instead
                of per-token events to avoid noisy generation output.
        """
        if model is None:
            raise ValueError("model must not be None")

        if reasoning_budget < 0:
            raise ValueError("reasoning_budget must be >= 0")

        self.model = model

        # Maximum number of tokens allowed inside the first reasoning block.
        # The disabled value (-1) should be handled before constructing this sampler.
        self.reasoning_budget = int(reasoning_budget)

        # Remaining tokens in the active reasoning block.
        self.remaining = int(reasoning_budget)

        # Incremental matcher for the first reasoning_start sequence.
        # Empty matcher is allowed only when initial_state=COUNTING.
        self.start_matcher = TokenMatcher(start_tokens)

        # Incremental matcher for the natural reasoning_end sequence.
        self.end_matcher = TokenMatcher(end_tokens)

        # Token sequence forced after budget exhaustion:
        #   reasoning_budget_message + reasoning_end
        self.forced_tokens = list(forced_tokens)

        if initial_state == ReasoningBudgetState.IDLE and not self.start_matcher.tokens:
            raise ValueError(
                "start_tokens must not be empty when initial_state=IDLE"
            )

        if not self.end_matcher.tokens:
            raise ValueError("end_tokens must not be empty")

        if not self.forced_tokens:
            raise ValueError("forced_tokens must not be empty")

        # State used by reset(). This is important for templates that already
        # insert reasoning_start into the prompt: reset must return to COUNTING,
        # not always IDLE.
        self.initial_state = ReasoningBudgetState(initial_state)

        # Current runtime state.
        self.state = ReasoningBudgetState(initial_state)

        # Index of the next token in forced_tokens to force.
        self.force_pos = 0

        # Count of generated tokens observed by this sampler.
        # Used only in IDLE to enforce start_max_tokens.
        self.generated_tokens = 0

        # Maximum number of generated tokens to wait for reasoning_start.
        # None means wait indefinitely.
        self.start_max_tokens = start_max_tokens

        # Whether to delay forcing until a complete UTF-8 boundary.
        self.wait_utf8 = wait_utf8

        # Whether to print high-level state transition logs.
        # This follows the model/runtime verbose flag and avoids per-token spam.
        self.verbose = verbose

        # Keep cloned Python sampler objects alive when llama.cpp clones the
        # sampler chain. Without this, cloned Python callbacks could be garbage
        # collected while C still holds function pointers to them.
        self._clone_keep_alive: List["ReasoningBudgetSampler"] = []

        if self.state == ReasoningBudgetState.COUNTING and self.remaining <= 0:
            self.state = ReasoningBudgetState.FORCING

        super().__init__(
            apply_func=self._apply,
            accept_func=self._accept,
            reset_func=self._reset,
            clone_func=self._clone,
            name="reasoning-budget",
        )

        if self.verbose:
            print(
                f"ReasoningBudgetSampler: initialized "
                f"(state={self.state.name}, budget={self.reasoning_budget}, "
                f"start_max_tokens={self.start_max_tokens}, wait_utf8={self.wait_utf8}).",
                file=sys.stderr,
            )

    def _log(self, message: str) -> None:
        """Print a verbose reasoning-budget state transition message."""
        if self.verbose:
            print(f"ReasoningBudgetSampler: {message}", file=sys.stderr)

    def force(self) -> bool:
        """
        Manually transition the active reasoning block into forced ending.

        This method is useful for external interruption scenarios, such as:
        - user clicks "stop thinking"
        - server-side thinking timeout
        - UI wants to skip the rest of the reasoning block while still allowing
        the model to continue with the final answer

        The transition is allowed only from COUNTING. This matches llama.cpp's
        common_reasoning_budget_force() behavior and avoids unsafe rewinding when
        the sampler is already FORCING.
        """
        if self.state != ReasoningBudgetState.COUNTING:
            return False

        self.state = ReasoningBudgetState.FORCING
        self.force_pos = 0
        self.end_matcher.reset()
        self._log("manual force requested; entering FORCING state.")
        return True

    def _token_utf8_complete(self, token: int) -> bool:
        """
        Return whether the token piece is a complete UTF-8 byte sequence.

        This is a safety feature. If the budget is exhausted in the middle of a
        multi-byte UTF-8 sequence, the sampler waits until a complete boundary
        before forcing reasoning_budget_message + reasoning_end.
        """
        if not self.wait_utf8:
            return True

        try:
            piece = self.model.token_to_piece(token, special=False)
            if not piece:
                return True
            piece.decode("utf-8")
            return True
        except UnicodeDecodeError:
            return False
        except Exception:
            # Avoid getting stuck forever if token_to_piece behaves unexpectedly.
            return True

    def _start_counting(self) -> None:
        """
        Enter COUNTING state and initialize the budget window.

        If reasoning_budget is 0, immediately enter FORCING state.
        """
        self.state = ReasoningBudgetState.COUNTING
        self.remaining = self.reasoning_budget
        self.end_matcher.reset()
        self.force_pos = 0
        self._log(f"reasoning_start matched; entering COUNTING state (budget={self.reasoning_budget}).")

        if self.remaining <= 0:
            self.state = ReasoningBudgetState.FORCING
            self._log("budget is 0; entering FORCING state immediately.")

    def _accept(self, token: int) -> None:
        """
        Update sampler state after one token has been accepted.

        This method does not modify logits. It only tracks:
            - whether reasoning_start has appeared
            - whether reasoning_end has appeared
            - how much budget remains
            - where we are in the forced token sequence
        """
        self.generated_tokens += 1

        if self.state == ReasoningBudgetState.IDLE:
            if self.start_matcher.advance(token):
                self._start_counting()
                return

            # Safety for non-reasoning models:
            #
            # If no reasoning_start appears near the beginning, assume this
            # completion has no visible reasoning block. Switch to DONE forever
            # so later literal mentions of reasoning_start do not accidentally
            # activate the budget controller.
            if (
                self.start_max_tokens is not None
                and self.generated_tokens >= self.start_max_tokens
            ):
                self.state = ReasoningBudgetState.DONE
                self._log(
                    f"reasoning_start not found within {self.start_max_tokens} generated tokens; "
                    "switching to DONE passthrough."
                )
            return

        if self.state in (
            ReasoningBudgetState.COUNTING,
            ReasoningBudgetState.WAITING_UTF8,
        ):
            if self.end_matcher.advance(token):
                self.state = ReasoningBudgetState.DONE
                self._log("reasoning_end matched naturally; switching to DONE passthrough.")
                return

            utf8_complete = self._token_utf8_complete(token)

            if self.state == ReasoningBudgetState.WAITING_UTF8:
                if utf8_complete:
                    self.state = ReasoningBudgetState.FORCING
                    self.force_pos = 0
                    self.end_matcher.reset()
                    self._log("UTF-8 boundary reached; entering FORCING state.")
                return

            self.remaining -= 1
            if self.remaining <= 0:
                if utf8_complete:
                    self.state = ReasoningBudgetState.FORCING
                    self.force_pos = 0
                    self.end_matcher.reset()
                    self._log("reasoning budget exhausted; entering FORCING state.")
                else:
                    self.state = ReasoningBudgetState.WAITING_UTF8
                    self.end_matcher.reset()
                    self._log("reasoning budget exhausted; waiting for UTF-8 boundary before forcing.")
            return

        if self.state == ReasoningBudgetState.FORCING:
            self.force_pos += 1
            if self.force_pos >= len(self.forced_tokens):
                self.state = ReasoningBudgetState.DONE
                self._log("forced end sequence completed; switching to DONE passthrough.")
            return

        if self.state == ReasoningBudgetState.DONE:
            # Only the first reasoning block is budget-controlled.
            # Later reasoning tags are normal generated text.
            return

    def _apply(self, cur_p: llama_cpp.llama_token_data_array) -> None:
        """
        Apply logits forcing before sampling.

        In FORCING state, all other candidate logits are set to -inf. Preserve
        the forced token's score, including an existing suppression/grammar
        mask, as common_reasoning_budget_apply does in llama.cpp.
        """
        if self.state != ReasoningBudgetState.FORCING:
            return

        if self.force_pos >= len(self.forced_tokens):
            return

        forced = self.forced_tokens[self.force_pos]
        data = cur_p.data
        found = False

        for i in range(cur_p.size):
            if data[i].id == forced:
                found = True
            else:
                data[i].logit = float("-inf")

        cur_p.sorted = False
        cur_p.selected = -1

        if not found:
            raise RuntimeError(
                f"ReasoningBudgetSampler: forced token {forced} is not present "
                "in the candidate array. Move ReasoningBudgetSampler earlier in "
                "the sampler chain."
            )

    def _reset(self) -> None:
        """
        Reset the sampler to its configured initial state.

        Uses self.initial_state to determine whether to start in:
        - IDLE: wait for reasoning_start token sequence
        - COUNTING: prompt already contains start token, begin counting immediately

        Also resets internal counters and matchers:
        - remaining budget
        - generated_tokens
        - start_matcher / end_matcher positions
        - force_pos
        """
        self.state = self.initial_state
        self.remaining = self.reasoning_budget
        self.generated_tokens = 0
        self.force_pos = 0

        if self.start_matcher:
            self.start_matcher.reset()
        self.end_matcher.reset()

        # If initial_state = COUNTING and budget is zero, immediately enter FORCING
        if self.state == ReasoningBudgetState.COUNTING and self.remaining <= 0:
            self.state = ReasoningBudgetState.FORCING

        self._log(f"reset to {self.state.name} state.")

    def _clone(self):
        """
        Clone the full runtime state.

        This mirrors the newer llama.cpp reasoning-budget sampler behavior where
        clone copies the full sampler context, not only the static configuration.
        """
        cloned = ReasoningBudgetSampler(
            model=self.model,
            reasoning_budget=self.reasoning_budget,
            start_tokens=self.start_matcher.tokens,
            end_tokens=self.end_matcher.tokens,
            forced_tokens=self.forced_tokens,
            initial_state=self.initial_state,
            start_max_tokens=self.start_max_tokens,
            wait_utf8=self.wait_utf8,
            verbose=self.verbose,
        )

        cloned.remaining = self.remaining
        cloned.state = self.state
        cloned.force_pos = self.force_pos
        cloned.generated_tokens = self.generated_tokens
        cloned.start_matcher.pos = self.start_matcher.pos
        cloned.end_matcher.pos = self.end_matcher.pos

        # Keep the cloned Python object alive on the source sampler. The cloned
        # LlamaSampler wrapper does not own this object directly because the C
        # sampler clone is created through the callback.
        self._clone_keep_alive.append(cloned)

        return cloned.get_sampler()

class LlamaSampler:
    def __init__(self, existing_sampler_p: Optional[llama_cpp.llama_sampler_p] = None, *, no_perf: bool = False):
        if existing_sampler_p:
            self.sampler = existing_sampler_p
        else:
            # New chains follow common_params_sampling (no_perf=False by default).
            # An existing chain already carries its native timing setting.
            params = llama_cpp.llama_sampler_chain_default_params()
            params.no_perf = no_perf
            self.sampler = llama_cpp.llama_sampler_chain_init(params)

        self.samplers: List[llama_cpp.llama_sampler_p] = []
        self.custom_samplers: List["CustomSampler"] = []
        self._keep_alive: List[Any] = []

    def _add_sampler(self, sampler: llama_cpp.llama_sampler_p):
        if not sampler:
            raise RuntimeError("Failed to initialize sampler")
        llama_cpp.llama_sampler_chain_add(self.sampler, sampler)
        self.samplers.append(sampler)

    # --- Core Sampling Methods ---

    def accept(self, token: int):
        """
        Updates the sampler state (e.g. repetition penalty history).
        """
        assert self.sampler is not None

        if token is None: raise RuntimeError("Sampler returned None token")

        if token < 0: raise RuntimeError(f"Invalid token sampled: {token}")

        try:
            llama_cpp.llama_sampler_accept(self.sampler, token)
        except Exception as e:
            raise RuntimeError(
                f"Sampler accept crashed. token={token}"
            ) from e

    def clone(self) -> 'LlamaSampler':
        """
        Clones the sampler chain and its internal state.
        """
        if not self.sampler:
            raise RuntimeError("Cannot clone: sampler is closed or not initialized")

        # Call C-level llama.cpp clone
        new_sampler_p = llama_cpp.llama_sampler_clone(self.sampler)
        if not new_sampler_p:
            raise RuntimeError("llama_sampler_clone failed")

        new_sampler = LlamaSampler(existing_sampler_p=new_sampler_p)

        # llama_sampler_clone() clones C samplers internally. For Python-backed
        # custom samplers, the clone_func returns a new C sampler whose Python
        # callback object is kept alive by the original custom sampler. Shallow
        # copying custom_samplers would make the cloned chain close the original
        # Python custom sampler, causing premature close/double-free issues.
        new_sampler._keep_alive = self._keep_alive.copy() if self._keep_alive else []
        new_sampler.custom_samplers = []

        return new_sampler

    def sample(self, ctx: LlamaContext, idx: int = -1) -> int:
        """
        Sample and accept a token from the idx-th output of the last evaluation
        """
        assert self.sampler is not None
        assert ctx.ctx is not None
        return llama_cpp.llama_sampler_sample(self.sampler, ctx.ctx, idx)

    def reset(self):
        """
        Resets the sampler state.
        """
        assert self.sampler is not None
        llama_cpp.llama_sampler_reset(self.sampler)

    def reset_timings(self):
        """
        Reset the performance timings for the sampler chain.
        """
        assert self.sampler is not None
        llama_cpp.llama_perf_sampler_reset(self.sampler)

    def print_timings(self):
        """
        Print the performance timings for each sampler in the chain.
        """
        assert self.sampler is not None
        llama_cpp.llama_perf_sampler_print(self.sampler)

    def close(self):
        if self.sampler:
            # Iterate backwards to safely remove samplers without shifting indices
            for index, custom_sampler in reversed(self.custom_samplers):
                # Detach the custom sampler from the C-level chain
                llama_cpp.llama_sampler_chain_remove(self.sampler, index)

                # Explicitly free the custom sampler's C memory and Python callbacks
                if custom_sampler:
                    custom_sampler.close()

            # Free the main official sampler chain
            llama_cpp.llama_sampler_free(self.sampler)
            self.sampler = None

        # Clear cache lists
        self.samplers.clear()
        self.custom_samplers.clear()
        self._keep_alive.clear()

    def __del__(self):
        self.close()

    # --- Specific Samplers (aligning with llama-sampler.cpp) ---

    def add_greedy(self):
        self._add_sampler(llama_cpp.llama_sampler_init_greedy())

    def add_dist(self, seed: int):
        self._add_sampler(llama_cpp.llama_sampler_init_dist(seed))

    def add_top_k(self, k: int):
        self._add_sampler(llama_cpp.llama_sampler_init_top_k(k))

    def add_top_p(self, p: float, min_keep: int):
        self._add_sampler(llama_cpp.llama_sampler_init_top_p(p, min_keep))

    def add_min_p(self, p: float, min_keep: int):
        self._add_sampler(llama_cpp.llama_sampler_init_min_p(p, min_keep))

    def add_typical(self, p: float, min_keep: int):
        self._add_sampler(llama_cpp.llama_sampler_init_typical(p, min_keep))

    def add_temp(self, temp: float):
        self._add_sampler(llama_cpp.llama_sampler_init_temp(temp))

    def add_temp_ext(self, t: float, delta: float, exponent: float):
        self._add_sampler(llama_cpp.llama_sampler_init_temp_ext(t, delta, exponent))

    def add_xtc(self, p: float, t: float, min_keep: int, seed: int):
        self._add_sampler(llama_cpp.llama_sampler_init_xtc(p, t, min_keep, seed))

    def add_top_n_sigma(self, n: float):
        self._add_sampler(llama_cpp.llama_sampler_init_top_n_sigma(n))

    def add_mirostat(self, n_vocab: int, seed: int, tau: float, eta: float, m: int):
        self._add_sampler(llama_cpp.llama_sampler_init_mirostat(n_vocab, seed, tau, eta, m))

    def add_mirostat_v2(self, seed: int, tau: float, eta: float):
        self._add_sampler(llama_cpp.llama_sampler_init_mirostat_v2(seed, tau, eta))

    def add_grammar(
        self,
        model: LlamaModel,
        grammar_str: str,
        lazy: bool = False,
        triggers: List[Union[str, int]] = None,
        *,
        root: str = "root",
    ):
        """
        Adds a grammar sampler.
        Args:
            grammar_str: The BNF grammar string.
            root: The root rule name.
            lazy: If True, enables lazy evaluation.
            triggers: List of regex patterns (str) or token IDs (int) for lazy evaluation.
        """
        c_grammar_str = grammar_str.encode('utf-8')
        definition = LlamaGrammar.from_string(grammar_str, root=root, triggers=triggers)
        if lazy and not definition.triggers:
            raise ValueError("lazy grammar requires at least one trigger")
        c_root = root.encode('utf-8')

        self._keep_alive.append(c_grammar_str)
        self._keep_alive.append(c_root)

        if not lazy:
            self._add_sampler(llama_cpp.llama_sampler_init_grammar(
                model.vocab, c_grammar_str, c_root
            ))
        else:
            trigger_patterns = []
            trigger_tokens = []
            if triggers:
                for t in triggers:
                    if isinstance(t, str):
                        trigger_patterns.append(t)
                    elif isinstance(t, int):
                        trigger_tokens.append(t)

            c_trigger_patterns = (ctypes.c_char_p * len(trigger_patterns))()
            c_trigger_patterns[:] = [w.encode('utf-8') for w in trigger_patterns]
            c_trigger_tokens = (llama_cpp.llama_token * len(trigger_tokens))(*trigger_tokens)

            self._keep_alive.append(c_trigger_patterns)
            self._keep_alive.append(c_trigger_tokens)

            self._add_sampler(llama_cpp.llama_sampler_init_grammar_lazy_patterns(
                model.vocab, c_grammar_str, c_root,
                c_trigger_patterns, len(trigger_patterns),
                c_trigger_tokens, len(trigger_tokens)
            ))

    def add_penalties(self, n_vocab: int, penalty_last_n: int, penalty_repeat: float, penalty_freq: float, penalty_present: float):
        self._add_sampler(llama_cpp.llama_sampler_init_penalties(n_vocab, penalty_last_n, penalty_repeat, penalty_freq, penalty_present))

    def add_dry(self, model: LlamaModel, multiplier: float, base: float, allowed_len: int, last_n: int, breakers: List[str]):
        """DRY (Don't Repeat Yourself) sampler."""
        # Convert python string list to C char**
        c_breakers = (ctypes.c_char_p * len(breakers))()
        c_breakers[:] = [b.encode('utf-8') for b in breakers]

        self._add_sampler(llama_cpp.llama_sampler_init_dry(
            model.vocab,
            multiplier,
            base,
            allowed_len,
            last_n,
            c_breakers,
            len(breakers)
        ))

    def add_logit_bias(self, n_vocab: int, bias_dict: List[llama_cpp.llama_logit_bias]):
        """Logit bias sampler."""
        if not bias_dict: return

        c_bias = (llama_cpp.llama_logit_bias * len(bias_dict))()
        for i, bias in enumerate(bias_dict):
            c_bias[i].token = bias.token
            c_bias[i].bias = bias.bias

        self._add_sampler(llama_cpp.llama_sampler_init_logit_bias(n_vocab, len(bias_dict), c_bias))

    def add_infill(self, model: LlamaModel):
        self._add_sampler(llama_cpp.llama_sampler_init_infill(model.vocab))

    def add_adaptive_p(self, target: float, decay: float, seed: int):
        self._add_sampler(llama_cpp.llama_sampler_init_adaptive_p(target, decay, seed))

    def add_custom(self, custom_sampler: CustomSampler):
        if not isinstance(custom_sampler, CustomSampler):
            raise TypeError("add_custom expects a CustomSampler instance")

        sampler = custom_sampler.get_sampler()
        self._add_sampler(sampler)

        self.custom_samplers.append(
            [llama_cpp.llama_sampler_chain_n(self.sampler) - 1, custom_sampler]
        )

        # Keep the Python callback object alive while the C sampler chain holds
        # function pointers to it.
        self._keep_alive.append(custom_sampler)

    def get_seed(self) -> int:
        assert self.sampler is not None
        return llama_cpp.llama_sampler_get_seed(self.sampler)
