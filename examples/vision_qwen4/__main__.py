"""Ask Qwen4-35B-A3B a question about a local image."""

import argparse
import base64
from contextlib import closing
import mimetypes
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory of split Qwen4 GGUFs")
    parser.add_argument("--image", type=Path, required=True, help="Local PNG, JPEG or WebP image")
    parser.add_argument("--prompt", default="Describe this image briefly.", help="Question about the image")
    parser.add_argument("--max-tokens", type=int, default=128, help="Maximum output length")
    parser.add_argument("--n-cpu-moe", type=int, default=9, help="Keep the first N target layers' experts on CPU")
    parser.add_argument("--draft-tokens", type=int, default=0, help="Maximum MTP proposals per step (0 disables MTP)")
    args = parser.parse_args()
    if args.max_tokens < 1 or args.n_cpu_moe < 0 or args.draft_tokens < 0:
        parser.error("--max-tokens must be positive and both layer and draft counts must be nonnegative")

    target = args.model_dir / "qwen4-main-Q8_0.gguf"
    ple = args.model_dir / "ple-Q8_0.gguf"
    projector = args.model_dir / "mmproj-BF16.gguf"
    draft = args.model_dir / "mtp-Q8_0.gguf"
    files = [args.image, target, ple, projector]
    if args.draft_tokens:
        files.append(draft)
    for path in files:
        if not path.is_file():
            parser.error(f"File not found: {path}")
    mime = mimetypes.guess_type(args.image.name)[0]
    if mime not in ("image/png", "image/jpeg", "image/webp"):
        parser.error("--image must be a PNG, JPEG or WebP file")
    encoded = base64.b64encode(args.image.read_bytes()).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        {"type": "text", "text": args.prompt},
    ]

    from llama_cpp import Llama
    from llama_cpp.llama_speculative import SpecConfig, SpeculativeType

    speculative = None
    if args.draft_tokens:
        speculative = SpecConfig(
            spec_type=SpeculativeType.DRAFT_MTP,
            draft_model_path=str(draft),
            draft_n_max=args.draft_tokens,
            draft_n_gpu_layers="all",
        )
    with closing(Llama(
        model_path=str(target),
        model_shards=[str(ple)],
        mmproj_path=str(projector),
        chat_handler_kwargs={
            "extra_template_arguments": {"enable_thinking": False},
            "image_max_tokens": 384,
            "verbose": False,
        },
        speculative=speculative,
        n_gpu_layers="all",
        n_cpu_moe=args.n_cpu_moe,
        n_ctx=1024,
        n_batch=256,
        n_ubatch=128,
        n_threads=8,
        n_threads_batch=8,
        verbose=False,
    )) as model:
        start = perf_counter()
        result = model.create_chat_completion(
            messages=[{"role": "user", "content": content}],
            max_tokens=args.max_tokens, temperature=0.0, seed=42,
        )
        elapsed = perf_counter() - start
        print(result["choices"][0]["message"]["content"])
        usage = result["usage"]
        print(f"Prompt tokens: {usage['prompt_tokens']}, output tokens: {usage['completion_tokens']}")
        print(f"Image request: {elapsed:.3f} s ({usage['completion_tokens'] / elapsed:.2f} output tokens/s)")
        if speculative:
            stats = model.last_speculative_stats
            print(f"MTP: {stats['accepted']} accepted / {stats['verified']} verified")
            if stats["sustained_tokens"] > 0:
                print(f"Sustained MTP decode: {stats['sustained_tokens_per_second']:.2f} tokens/s")


if __name__ == "__main__":
    main()
