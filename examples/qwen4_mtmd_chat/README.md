# Qwen4 multimodal chat with Streamlit

Chat with Qwen4-35B-A3B locally using text, images or video, or use an external
MTP draft for text-only chat.

![Qwen4 reads an uploaded benchmark chart and reports that 10 CPU expert layers are 26.18 tokens per second faster than 16.](chat-preview.png)

## Set the model directory

Pass the folder containing the split GGUF files to `--model-dir`. The default
is `./models/qwen4`, relative to the directory where you launch Streamlit.
If your model is elsewhere, replace `"./models/qwen4"` in either command below
with the actual folder. For example, if your files are in a folder named
`GGUF`, use `--model-dir "D:\Models\Qwen4-35B-A3B\GGUF"` on Windows or
`--model-dir "/data/models/Qwen4-35B-A3B/GGUF"` on Linux. Keep the quotes
around paths containing spaces.

The app looks directly inside that folder for these exact filenames. Use
components from the same checkpoint.

| Expected filename | Component | Required for |
| --- | --- | --- |
| `qwen4-main-Q8_0.gguf` | Main model with PLE and MTP split out | Both modes |
| `ple-Q8_0.gguf` | PLE (n-gram embedding table) | Both modes |
| `mmproj-BF16.gguf` | Vision encoder and projector | Multimodal chat |
| `mtp-Q8_0.gguf` | External MTP draft | Text chat with MTP |

Downloads may include the model name or use a different capitalization.
Check the publisher's file descriptions to identify each component. If its
role and quantization match the table, rename it or create a link using the
expected filename. For a combined checkpoint, first export the separate
components. [Split GGUF conversion flags](../vision_qwen4/README.md#prepare-the-weights)

## Video prerequisites

**MP4, WebM and M4S video chat requires FFmpeg and a video-enabled MTMD build.**
Install the FFmpeg command-line tools and add the directory containing both
`ffmpeg` and `ffprobe` to your `PATH`. On Windows, this is usually the
FFmpeg `bin` folder. Open a new terminal after changing `PATH` and run both
commands there before starting Streamlit. Each should print its version.

```shell
ffmpeg -version
ffprobe -version
```

Text and image chat work without FFmpeg.

## Run the chat

Use Python 3.11 or later with this project's Qwen4-capable native build.
Install Streamlit in the same environment.

```shell
python -m pip install "streamlit>=1.67,<2"
```

From the repository root, run the command for your mode. Keep the standalone
`--` before the app arguments so Streamlit passes them to the chat script.

**Multimodal chat** (text, images and video)

```shell
python -m streamlit run examples/qwen4_mtmd_chat/streamlit_app.py --server.address 127.0.0.1 -- --mode vision --model-dir "./models/qwen4"
```

**Text chat with MTP** (text only)

```shell
python -m streamlit run examples/qwen4_mtmd_chat/streamlit_app.py --server.address 127.0.0.1 -- --mode text --model-dir "./models/qwen4"
```

Open the local URL printed in the terminal. The first message loads the model.
If the app reports `Missing`, check the full path in the error against the
folder and filenames above. To switch modes, stop Streamlit with Ctrl+C and
run the other command.

## Media inputs

- Attach a PNG, JPEG or WebP image (up to 10 MB), or an MP4 or WebM clip
  (up to 32 MB). Ask a follow-up in the same conversation to refer back to
  the attachment. Video analysis uses the sampled frames.
- For M4S, attach a self-contained video file, or select one initialization
  segment (`init.mp4` or `init.m4s`) and media fragments from the same video
  track. Select the media fragments in playback order. The combined limit
  is 32 MB. The app uses FFmpeg to remux the track to MP4 for playback and inference.

## Generation settings

**Thinking mode** sets `enable_thinking` for the next reply. Expand
**Reasoning** to read the reasoning generated for that turn.

| Sidebar control | Effect |
| --- | --- |
| **Max output tokens** | Limits the entire reply, including reasoning. Leave blank or enter `0` to use the remaining context. |
| **Reasoning budget (tokens)** | Limits reasoning when thinking is enabled. Leave blank or enter `-1` for no separate limit. Enter `0` to start the answer immediately. |

Images, sampled video frames, history and the reply share a 20,480-token
context. **New chat** clears the current session's messages and attachments.
The loaded model is shared across browser sessions and serves one request at a time.

For the measurements behind the default CPU expert placements, see the
[image request benchmark](../vision_qwen4/README.md#rtx-5090-image-benchmark)
and the [text decode benchmark with MTP](../vision_qwen4/README.md#cpu-moe-placement-for-short-text-generation).

---

> I built this simple chat interface for my first tests with Qwen4. If you see
> a better way to use it or have a product idea of your own, feel free to build
> on this example and make it yours.
>
> — JamePeng
