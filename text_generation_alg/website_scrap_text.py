# ***************************************************************************
# website_scrap_text.py
# ---------------------
#
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# The program reads a list of website URLs from a text file, 
# retrieves each unique webpage, and extracts its main text. 
# 
# For each URL, it saves a separate TXT file—containing the 
# URL, date, category, and content—in the `data/Human` folder.
# 
# ***************************************************************************




import datetime as dt
import re
from pathlib import Path
from urllib.parse import urlsplit

from curl_cffi import requests
import trafilatura

BASE_DIR = Path(__file__).resolve().parent
LINK_FILE = BASE_DIR / "human_text_link" / "link_webscrapping.txt"
OUTPUT_DIR = BASE_DIR / "data" / "Human"
DATE = dt.datetime.now().strftime("%Y-%m-%d")
TAG = "Blog Post"


def get_text(url):
    response = requests.get(url, impersonate="firefox", timeout=30)
    response.raise_for_status()

    text = trafilatura.extract(
        response.text,
        include_links=False,
        include_images=False,
        include_tables=False,
        include_comments=False,
        favor_recall=True,
    )
    if text is None:
        raise ValueError(f"Failed to extract text from {url}")
    return text


def output_filename(url):
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError(f"Invalid URL: {url}")

    name = f"{parts.netloc}_{parts.path.strip('/')}"
    if parts.query:
        name = f"{name}_{parts.query}"
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" ._")
    return f"{name}.txt"


def process_url(url):
    text = get_text(url)
    output_file = OUTPUT_DIR / output_filename(url)
    with output_file.open("w", encoding="utf-8") as output:
        output.write(f"URL: {url}\n\n")
        output.write(f"Date: {DATE}\n\n")
        output.write(f"Tag: {TAG}\n\n")
        output.write(text)

    print(f"Saved to: {output_file}")
    print(f"Characters: {len(text):,}")


def main():
    urls = [
        line.strip()
        for line in LINK_FILE.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not urls:
        raise ValueError(f"No URLs found in {LINK_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = []
    processed_urls = set()

    for url in urls:
        if url in processed_urls:
            print(f"Skipping duplicate URL: {url}")
            continue
        processed_urls.add(url)

        try:
            process_url(url)
        except Exception as error:
            failures.append((url, error))
            print(f"Failed to process {url}: {error}")

    if failures:
        raise RuntimeError(
            f"Failed to process {len(failures)} of {len(processed_urls)} URLs"
        )


if __name__ == "__main__":
    main()
