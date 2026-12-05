"""Chat with Qwen4-35B-A3B using Streamlit and a local split GGUF checkpoint."""

import argparse
import base64
import subprocess
from contextlib import closing, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import cast

import streamlit as st
from PIL import Image

from llama_cpp import Llama
from llama_cpp.llama_chat_format import (
    Jinja2ChatFormatter,
    chat_formatter_to_chat_completion_handler,
)
from llama_cpp.llama_speculative import SpecConfig, SpeculativeType
from llama_cpp.llama_tokenizer import LlamaTokenizer
from llama_cpp.llama_types import ChatCompletionRequestMessage

CONTEXT_SIZE = 20480
THINK_END = "</think>"
ASSISTANT_ICON = ":material/auto_awesome:"
VIDEO_FORMATS = {".mp4": "video/mp4", ".webm": "video/webm"}


def mp4_box_types(data):
    """Read top-level ISO BMFF headers without searching inside compressed frames."""
    types = set()
    offset = 0
    while offset < len(data):
        head = data[offset : offset + 16]
        size = int.from_bytes(head[:4], "big")
        header_size = 16 if size == 1 else 8
        if size == 1:
            size = int.from_bytes(head[8:16], "big")
        elif size == 0:
            size = len(data) - offset
        if len(head) < header_size or size < header_size or offset + size > len(data):
            raise ValueError(
                "The M4S fragment is incomplete. Select the original file."
            )
        types.add(head[4:8])
        offset += size
    return types


def prepare_m4s(files):
    """Remux a standalone M4S or a matching init segment plus ordered fragments."""
    if sum(file.size for file in files) > 32 * 1024**2:
        raise ValueError("The M4S files must total 32 MB or less.")
    init = None
    fragments = []
    has_data = False
    for file in files:
        data = file.getvalue()
        boxes = mp4_box_types(data)
        if b"moov" in boxes:
            if init is not None:
                raise ValueError(
                    "Multiple initialization segments found. Select fragments from one video track."
                )
            init = data
        elif b"moof" in boxes and b"mdat" in boxes:
            fragments.append(data)
        else:
            raise ValueError(
                "Unrecognized M4S fragment. Check that the upload is complete."
            )
        has_data |= b"mdat" in boxes
    if init is None:
        raise ValueError(
            "Include init.mp4 or init.m4s from the same track and add the media fragments in playback order."
        )
    if not has_data:
        raise ValueError(
            "Add at least one M4S media fragment alongside the initialization segment."
        )

    with TemporaryDirectory() as folder:
        source = Path(folder) / "input.mp4"
        target = Path(folder) / "clip.mp4"
        with source.open("wb") as stream:
            stream.write(init)
            stream.writelines(fragments)
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-f",
                    "mov",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a?",
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(target),
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
        except FileNotFoundError as exc:
            raise ValueError(
                "Install ffmpeg and add it to PATH to open M4S video."
            ) from exc
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise ValueError(
                "FFmpeg could not remux the video. Check that the fragments are complete and belong to one video track."
            ) from exc
        return target.read_bytes()


class ChatTokenizer(LlamaTokenizer):
    """Keep Qwen4's reasoning boundary visible in the completion stream."""

    def __init__(self, model):
        super().__init__(model)
        (self.end_id,) = self.tokenize(THINK_END.encode(), add_bos=False, special=True)

    def detokenize(self, tokens, prev_tokens=None, special=False):
        if special or self.end_id not in tokens:
            return super().detokenize(tokens, prev_tokens, special)
        result = bytearray()
        start = 0
        for i, token in enumerate(tokens):
            if token == self.end_id:
                result.extend(super().detokenize(tokens[start:i]))
                result.extend(THINK_END.encode())
                start = i + 1
        result.extend(super().detokenize(tokens[start:]))
        return bytes(result)


@st.cache_resource
def load_model(directory: Path, mode: str):
    def gguf(name: str) -> str:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Check --model-dir and the GGUF filenames."
            )
        return str(path)

    vision = mode == "vision"
    model = Llama(
        model_path=gguf("qwen4-main-Q8_0.gguf"),
        model_shards=[gguf("ple-Q8_0.gguf")],
        mmproj_path=gguf("mmproj-BF16.gguf") if vision else None,
        chat_handler_kwargs={
            "image_max_tokens": 384,
            "video_fps_target": 1.0,
            "video_no_soundtrack": True,
            "verbose": False,
        }
        if vision
        else {},
        speculative=None
        if vision
        else SpecConfig(
            spec_type=SpeculativeType.DRAFT_MTP,
            draft_model_path=gguf("mtp-Q8_0.gguf"),
            draft_n_max=1,
            draft_n_gpu_layers="all",
        ),
        n_gpu_layers="all",
        n_cpu_moe=9 if vision else 10,
        moe_cache_size=0,
        n_ctx=CONTEXT_SIZE,
        n_batch=256,
        n_ubatch=128,
        n_threads=8,
        n_threads_batch=8,
        verbose=False,
    )
    model.tokenizer_ = ChatTokenizer(model)
    text_handlers = {}
    if not vision:
        # The text chat handler formats messages separately from the vision handler.
        template = (model.metadata or {}).get("tokenizer.chat_template")
        if not template:
            model.close()
            raise ValueError("The target GGUF is missing its Qwen4 chat template.")
        eos = model.token_eos()
        bos = model.token_bos()
        formatter = Jinja2ChatFormatter(
            template=template,
            eos_token=model.detokenize([eos], special=True).decode()
            if eos >= 0
            else "",
            bos_token=model.detokenize([bos], special=True).decode()
            if bos >= 0
            else "",
            stop_token_ids=[token for token in (eos, model.token_eot()) if token >= 0],
        )
        text_handlers = {
            enabled: chat_formatter_to_chat_completion_handler(
                partial(formatter, enable_thinking=enabled)
            )
            for enabled in (False, True)
        }
    return model, Lock(), text_handlers


@contextmanager
def turn(role, index):
    with st.container(key=f"qwen_{role}_{index}"):
        if role == "assistant":
            st.html(
                '<div class="q-author"><i class="q-mark" aria-hidden="true"></i>Qwen4</div>'
            )
        yield


def show_message(message, index):
    with turn(message["role"], index):
        if reasoning := message.get("reasoning_content"):
            with st.expander("Reasoning", type="compact", icon=":material/psychology:"):
                st.markdown(reasoning)
        content = message["content"]
        if isinstance(content, str):
            st.markdown(content)
        else:
            for part in content:
                kind = part["type"]
                if kind == "text":
                    st.markdown(part["text"])
                    continue
                header, encoded = part[kind]["url"].split(",", 1)
                media = base64.b64decode(encoded)
                if kind == "video_url":
                    mime = header.removeprefix("data:").split(";", 1)[0]
                    st.video(
                        media,
                        format=mime,
                        alt="Video attached to the message",
                        width=640,
                    )
                else:
                    st.image(
                        media, width="content", alt="Image attached to the message"
                    )


def reply(runtime, messages, thinking, max_tokens, reasoning_budget):
    # All browser sessions share the model. A stream owns its context until it ends.
    model, lock, text_handlers = runtime
    with lock:
        if text_handlers:
            model.chat_handler = text_handlers[thinking]
        else:
            model.chat_handler.extra_template_arguments["enable_thinking"] = thinking
        model.reset()
        with closing(
            model.create_chat_completion(
                messages=cast(list[ChatCompletionRequestMessage], messages),
                stream=True,
                max_tokens=max_tokens,
                temperature=0.0,
                seed=42,
                reasoning_budget=reasoning_budget if thinking else -1,
                reasoning_start_in_prompt=thinking,
            )
        ) as chunks:
            for chunk in chunks:
                text = chunk["choices"][0]["delta"].get("content")
                if text:
                    yield text


def display_reply(stream, thinking):
    if not thinking:
        return "", st.write_stream(stream)
    # The GGUF template already opens <think>. Its closing token can straddle chunks.
    reasoning = ""
    with st.status("Thinking…", type="compact") as status:
        for chunk in stream:
            reasoning += chunk
            if THINK_END in reasoning[-(len(chunk) + len(THINK_END)) :]:
                break
        reasoning, marker, first_text = reasoning.partition(THINK_END)
        if reasoning.strip():
            st.markdown(reasoning.strip())
        status.update(
            label="Reasoning" if marker else "Reasoning interrupted",
            state="complete" if marker else "error",
        )
    if not marker:
        return reasoning, ""

    def answer_chunks():
        yield first_text
        yield from stream

    return reasoning.strip(), st.write_stream(answer_chunks())


st.set_page_config(
    page_title="Qwen4 · Local chat", page_icon=ASSISTANT_ICON, layout="wide"
)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--model-dir",
    type=Path,
    default=Path("models/qwen4"),
    help="Directory containing the split Qwen4 GGUF files (default: models/qwen4)",
)
parser.add_argument(
    "--mode",
    choices=("vision", "text"),
    default="vision",
    help="Use the vision projector or the external MTP text draft",
)
args = parser.parse_args()
directory = args.model_dir.expanduser().resolve()
mode = args.mode
history = st.session_state.setdefault("messages", [])

st.html(Path(__file__).with_name("qwen4-chat.css"))
mode_label = "Multimodal chat" if mode == "vision" else "Text chat"
with st.sidebar:
    st.html(
        '<div class="q-brand"><i class="q-mark" aria-hidden="true"></i>Qwen<span>Local studio</span></div>'
    )
    if st.button(
        "New chat", key="clear", icon=":material/add:", width="stretch", type="primary"
    ):
        history.clear()
    with st.container(key="qwen_settings"):
        st.html('<h2 class="q-label">Model settings</h2>')
        thinking = st.toggle(
            "Thinking mode",
            key="thinking",
            help="Set enable_thinking in the Qwen4 template for the next reply. Turn it off for a direct answer.",
        )
        with st.expander("Generation settings", icon=":material/tune:"):
            max_tokens = st.number_input(
                "Max output tokens",
                min_value=0,
                value=None,
                step=1,
                key="max_tokens",
                placeholder="Remaining context",
                help="Includes reasoning and the answer. Leave blank or enter 0 to use the remaining context.",
            )
            budget = st.number_input(
                "Reasoning budget (tokens)",
                min_value=-1,
                value=None,
                step=1,
                key="reasoning_budget",
                placeholder="No separate limit",
                disabled=not thinking,
                help="Leave blank or enter -1 for no separate limit. Enter 0 to start the answer immediately. The output limit still applies.",
            )
        st.html(f"""<dl class="q-spec"><dt>Model</dt><dd>Qwen4-35B-A3B</dd>
            <dt>Context</dt><dd>{CONTEXT_SIZE:,} tokens</dd>
            <dt>Backend</dt><dd>{"Vision projector" if mode == "vision" else "External MTP"}</dd></dl>""")
    st.html(
        '<div class="q-credit">Built with <a href="https://github.com/JamePeng/llama-cpp-python" '
        'target="_blank" rel="noopener noreferrer">JamePeng llama-cpp-python ↗</a></div>'
    )

st.html(
    f'<header class="q-bar"><span>Chat workspace</span><span><i></i>{mode_label}</span></header>'
)
welcome = st.empty()
first_turn = not history
if first_turn:
    instruction = (
        "Ask a question or attach an image or video."
        if mode == "vision"
        else "Send a message to your local model."
    )
    welcome.html(f"""<section class="q-welcome"><i class="q-mark" aria-hidden="true"></i>
        <h1>What would you like to explore?</h1><p>{instruction}</p></section>""")
transcript = st.container(key="qwen_transcript")
with transcript:
    for index, message in enumerate(history):
        show_message(message, index)

# On the landing page the composer sits beside the invitation. Streamlit docks
# the same input at the bottom once a conversation has started.
with st.container(key="qwen_start_input") if first_turn else nullcontext():
    if mode == "vision":
        prompt = st.chat_input(
            "Message Qwen4 or attach media…",
            key="prompt",
            accept_file="multiple",
            file_type=["png", "jpg", "jpeg", "webp", "mp4", "webm", "m4s"],
            max_upload_size=32,
        )
    else:
        prompt = st.chat_input("Message Qwen4…", key="prompt")
if not prompt:
    st.stop()
if not isinstance(prompt, str):
    question = prompt.text.strip()
    if prompt.files:
        upload = prompt.files[0]
        suffix = Path(upload.name).suffix.lower()
        suffixes = {Path(file.name).suffix.lower() for file in prompt.files}
        if ".m4s" in suffixes and suffixes <= {".mp4", ".m4s"}:
            try:
                data = prepare_m4s(prompt.files)
            except ValueError as exc:
                st.error(str(exc))
                st.stop()
            suffix = ".mp4"
        elif len(prompt.files) == 1:
            data = upload.getvalue()
        else:
            st.error(
                "Attach one image, one video, or a set of M4S fragments from one track."
            )
            st.stop()
        if suffix in VIDEO_FORMATS:
            mime = VIDEO_FORMATS[suffix]
            valid_header = (
                data[4:8] == b"ftyp"
                if suffix == ".mp4"
                else data.startswith(bytes.fromhex("1A45DFA3"))
            )
            if not valid_header:
                st.error(
                    "The file contents do not match the video format. Choose an MP4 or WebM clip."
                )
                st.stop()
            kind = "video_url"
            default_question = (
                "Describe what happens in this video in chronological order."
            )
        else:
            if len(data) > 10 * 1024**2:
                st.error("Choose an image of 10 MB or less.")
                st.stop()
            try:
                with Image.open(upload, formats=["PNG", "JPEG", "WEBP"]) as img:
                    mime = Image.MIME[cast(str, img.format)]
                    img.verify()
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                st.error(
                    "Could not read the image. Choose a valid PNG, JPEG or WebP file."
                )
                st.stop()
            kind = "image_url"
            default_question = "Describe this image."
        encoded = base64.b64encode(data).decode("ascii")
        content = [
            {"type": kind, kind: {"url": f"data:{mime};base64,{encoded}"}},
            {"type": "text", "text": question or default_question},
        ]
    else:
        content = question
else:
    content = prompt.strip()
if not content:
    st.stop()

user = {"role": "user", "content": content}
welcome.empty()
with transcript:
    show_message(user, len(history))
try:
    with st.spinner("Preparing the local model…"):
        runtime = load_model(directory, mode)
    response = reply(
        runtime,
        [*history, user],
        thinking,
        max_tokens or None,
        -1 if budget is None else budget,
    )
    with transcript, turn("assistant", len(history) + 1), closing(response) as stream:
        reasoning, answer = display_reply(stream, thinking)
    if isinstance(answer, str) and answer.strip():
        assistant = {"role": "assistant", "content": answer.strip()}
        if reasoning:
            assistant["reasoning_content"] = reasoning
        history.extend([user, assistant])
        if first_turn:
            st.rerun()
    else:
        st.warning(
            "No final answer was generated. Increase the output limit, reduce the reasoning budget, or shorten the prompt."
        )
except (OSError, RuntimeError, ValueError) as exc:
    st.error(f"Generation failed. {exc}")
    st.caption(
        f"Images, sampled frames and chat history share {CONTEXT_SIZE:,} tokens. For a shorter context, trim the clip or start a new chat."
    )
