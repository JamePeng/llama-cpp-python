"""Generate a local GitHub Wiki Home page from docs/wiki/index.md.

    python scripts/generate_wiki_index.py
    python scripts/generate_wiki_index.py -o /path/to/Home.md

Uses only the standard library. Links target the main branch, so publish the
linked files there before copying the generated Markdown to the Wiki.
"""

import argparse
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "docs/wiki/index.md"
REPOSITORY = "https://github.com/JamePeng/llama-cpp-python"
LOGO = (
    '<img width="800" height="400" alt="logo" '
    'src="https://github.com/user-attachments/assets/8a6822b4-a2ab-433a-842d-1d67bd7b99a8" />'
)

# Match code first so examples stay literal, including links inside inline code.
# Match only the destination so labels such as [`Llama`](core/Llama.md) survive.
MARKDOWN = re.compile(
    r"^ {0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}(?P=fence)[`~]*[ \t]*$|\Z)"
    r"|(?P<ticks>`+)[^\n]*?(?P=ticks)"
    r"|(?P<prefix>\]\([ \t]*|^ {0,3}\[[^\]\n]+\]:[ \t]*)"
    r"(?P<target><[^>\n]+>|(?:[^()\s<>]|\([^()\n]*\))+)",
    re.MULTILINE | re.DOTALL,
)


@lru_cache(maxsize=None)
def heading_ids(path: Path) -> set:
    """Collect GitHub-style anchors for the Wiki's Markdown headings."""
    anchors = set()
    text = path.read_text(encoding="utf-8")
    text = MARKDOWN.sub(lambda m: "" if m["fence"] else m[0], text)
    for title in re.findall(r"^#{1,6}[ \t]+(.+)$", text, re.MULTILINE):
        title = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", title)
        base = re.sub(r"[^\w -]", "", title.strip().lower()).replace(" ", "-")
        slug = base
        suffix = 0
        while slug in anchors:
            suffix += 1
            slug = f"{base}-{suffix}"
        anchors.add(slug)
    return anchors


def wiki_url(target: str) -> str:
    """Resolve a link from the source index and retain its query and fragment."""
    url = urlsplit(target)
    if url.scheme or url.netloc:
        return target

    path = (INDEX.parent / unquote(url.path)).resolve() if url.path else INDEX
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Link outside the repository: {target}")
    if not path.exists() or (path.is_file() and not path.stat().st_size):
        raise ValueError(f"Missing or empty link target: {target}")
    if url.fragment and path.suffix == ".md" and unquote(url.fragment) not in heading_ids(path):
        raise ValueError(f"Unknown heading: {target}")
    if not url.path:
        return target

    kind = "tree" if path.is_dir() else "blob"
    relative = quote(path.relative_to(ROOT).as_posix())
    return f"{REPOSITORY}/{kind}/main/{relative}" + target[len(url.path):]


def render_index() -> str:
    """Add the Wiki logo below the title and expand relative Markdown links."""
    source = INDEX.read_text(encoding="utf-8")
    if LOGO not in source:
        source = re.sub(
            r"^# .+$", lambda m: m[0] + "\n\n" + LOGO, source, count=1, flags=re.MULTILINE
        )

    def replace(match):
        """Keep code, optional titles and angle brackets intact."""
        target = match["target"]
        if not target:
            return match[0]
        if target.startswith("<"):
            return match["prefix"] + "<" + wiki_url(target[1:-1]) + ">"
        return match["prefix"] + wiki_url(target)

    return MARKDOWN.sub(replace, source)


def main() -> None:
    """Validate the page before writing a UTF-8 preview outside the source index."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-o", "--output", type=Path,
        help="Output file (default: index.md in a new temporary directory)",
    )
    args = parser.parse_args()
    try:
        page = render_index()
        output = args.output or Path(tempfile.mkdtemp(prefix="llama-wiki-")) / "index.md"
        output = output.expanduser().resolve()
        if output == INDEX or (output.exists() and output.samefile(INDEX)):
            parser.error("Choose an output file other than docs/wiki/index.md")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(page.encode("utf-8"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Generated {output}")


if __name__ == "__main__":
    main()
