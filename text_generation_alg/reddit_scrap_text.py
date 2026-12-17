# ***************************************************************************
# reddit_scrap_text.py
# ---------------------
#
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# The program reads locally stored Reddit HTML files from `raw_data`, 
# extracts the post and the comments contained within 
# the HTML, and writes the content as text files to `data/Human`.
# It does not access Reddit to perform this task.
#  
# ***************************************************************************

import re
import sys
from datetime import datetime
from pathlib import Path
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "raw_data"
OUTPUT_DIR = BASE_DIR / "data" / "Human"
TAG = "Reddit"


def text_from_element(element):
    text = element.get_text(" ", strip=True)
    return re.sub(r"\s+([,.;:!?])", r"\1", text)


def process_file(input_file, output_file):
    processed_at = datetime.now().astimezone().isoformat(timespec="seconds")
    html_content = input_file.read_text(encoding="utf-8")
    soup = BeautifulSoup(html_content, "html.parser")
    post = soup.select_one("shreddit-post")
    if post is None:
        raise ValueError(f"No Reddit post found in {input_file}")

    title = post.get("post-title", "").strip()
    author = post.get("author", "").strip()
    body = post.select_one('[slot="text-body"]')
    post_text = text_from_element(body) if body else ""
    if not title:
        raise ValueError(f"Could not extract the Reddit post title from {input_file}")
    if not post_text:
        post_text = "(no text, image or link post)"

    # content-href zeigt bei Bild-/Link-Posts auf das Medium, nicht auf den Thread
    post_url = post.get("permalink") or post.get("content-href")
    if not post_url:
        raise ValueError(f"No permalink found for the Reddit post in {input_file}")
    if post_url.startswith("/"):
        post_url = f"https://www.reddit.com{post_url}"

    comment_texts = []
    for comment_body in soup.select('shreddit-comment [slot="comment"]'):
        comment_text = text_from_element(comment_body)
        if comment_text:
            comment_texts.append(comment_text)

    lines = [
        f"Title: {title}",
        f"Author: {author}",
        f"Source: {post_url}",
        f"Date: {post.get('created-timestamp', '')}",
        f"Processing date: {processed_at}",
        f"TAG: {TAG}",
        "",
        "Post:",
        post_text,
        "",
        "Comments:",
        "",
        "\n\n".join(comment_texts),
    ]

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved post and {len(comment_texts)} saved comments to {output_file}")


def main():
    sys.stdout.reconfigure(errors="replace")
    input_files = (
        [Path(sys.argv[1])]
        if len(sys.argv) > 1
        else sorted(
            path
            for path in INPUT_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in {".htm", ".html"}
        )
    )
    if not input_files:
        raise FileNotFoundError(f"No HTML files found in {INPUT_DIR}")

    stem_counts = {}
    for input_file in input_files:
        stem_counts[input_file.stem] = stem_counts.get(input_file.stem, 0) + 1

    failures = []
    for input_file in input_files:
        name = input_file.stem
        if stem_counts[input_file.stem] > 1:
            name = f"{name}_{input_file.suffix.lstrip('.')}"
        output_file = OUTPUT_DIR / f"{name}_parsed.txt"
        try:
            process_file(input_file, output_file)
        except Exception as error:
            failures.append((input_file, error))
            print(f"Failed to process {input_file}: {error}", file=sys.stderr)

    if failures:
        raise RuntimeError(f"Failed to process {len(failures)} of {len(input_files)} HTML files")


if __name__ == "__main__":
    main()
