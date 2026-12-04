"""Run SystemOne decisions with a local GGUF and an optional media projector.

python -m examples.decision_examples --model model.gguf
python -m examples.decision_examples --model model.gguf --mmproj mmproj.gguf --image parcel.jpg
python -m examples.decision_examples --model d1-omni-600M-BF16.gguf --mmproj mmproj-d1-omni-600M-BF16.gguf --audio clip.wav
"""

import argparse
import base64
from contextlib import closing
import json
import mimetypes
from pathlib import Path

from llama_cpp import Llama


TEXT_QUESTIONS = {
    "department": {
        "type": "choice", "instructions": "Which department should handle this request?",
        "criteria": {"billing": "invoices, payments and refunds",
                     "technical": "software bugs and outages", "other": "everything else"},
    },
    "urgency": {
        "type": "score", "instructions": "How urgent is this request?",
        "criteria": ["not urgent", "soon", "blocking"],
    },
    "churn_risk": {"type": "noul", "instructions": "Does the user threaten to cancel?"},
}

IMAGE_QUESTIONS = {
    "condition": {
        "type": "choice", "instructions": "What is the visible condition of the parcel?",
        "criteria": {"intact": "No visible damage", "damaged": "Visible damage",
                     "unclear": "The parcel or its condition cannot be seen clearly"},
    },
    "review": {"type": "noul", "instructions": "Is there visible damage requiring human review?"},
    "severity": {
        "type": "score", "instructions": "Rate the visible damage to the parcel.",
        "criteria": ["No visible damage", "Minor surface damage", "Severe structural damage"],
    },
}


AUDIO_QUESTIONS = {
    "speech": {"type": "noul", "instructions": "Is someone speaking in this recording?"},
    "sound": {
        "type": "choice", "instructions": "Which sound is most prominent?",
        "criteria": {"speech": "A person talking", "music": "Music", "other": "Other sounds or silence"},
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Decision GGUF; adapter selected from metadata")
    parser.add_argument("--mmproj", help="Matching MTMD projector for images or audio")
    parser.add_argument("--image", type=Path, action="append", default=[], help="Local image; repeat for multiple views")
    parser.add_argument("--audio", type=Path, help="One local audio clip for an audio-capable model")
    parser.add_argument("--state", help="Replace the example's text state")
    parser.add_argument("--questions", type=Path, help="JSON question schema; replaces the example questions")
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-batch", type=int,
                        help="Also sets n_ubatch; default 512 for text, 2048 for media")
    args = parser.parse_args()
    paths = [(path, "image/") for path in args.image]
    if args.audio:
        paths.append((args.audio, "audio/"))
    if paths and not args.mmproj:
        parser.error("provide a matching --mmproj with --image or --audio")
    if len(paths) > 8:
        parser.error("at most eight media files are supported")
    files = []
    for path, expected in paths:
        mime = mimetypes.guess_type(path.name)[0]
        if mime is None or not mime.startswith(expected):
            parser.error(f"expected a {expected} media file: {path}")
        files.append(f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii"))
    if args.image and args.audio:
        questions = {**IMAGE_QUESTIONS, **AUDIO_QUESTIONS}
        state = "Inspect the parcel photos and listen to the recording."
    elif args.audio:
        questions, state = AUDIO_QUESTIONS, "Listen to the recording."
    elif args.image:
        questions, state = IMAGE_QUESTIONS, "Inspect these photos of a delivered parcel."
    else:
        questions, state = TEXT_QUESTIONS, "We were billed twice. Please refund the duplicate today or we will cancel."
    if args.questions:
        questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if args.state is not None:
        state = args.state
    batch = args.n_batch if args.n_batch is not None else (2048 if files else 512)
    with closing(Llama(model_path=args.model, mmproj_path=args.mmproj,
                       n_ctx=args.n_ctx, n_batch=batch, n_ubatch=batch,
                       n_gpu_layers=args.n_gpu_layers, verbose=False,
                       chat_handler_kwargs={"verbose": False})) as llama:
        result = llama.create_decision(state=state, questions=questions, files=files or None)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
