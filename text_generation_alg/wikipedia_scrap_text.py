# ***************************************************************************
# wikipedia_scrap_text.py
# ---------------------
#
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# Download a Wikipedia article for Addis Ababa
# 
# ***


import requests
import re
import datetime as dt
from pathlib import Path


TAG = "Wikipedia"
DATE = dt.datetime.now().strftime("%Y-%m-%d")
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "Human"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ARTICLE_URL = "https://en.wikipedia.org/wiki/Addis_Ababa"


def get_wikipedia_plain_text(page_title):
    """
    Download the plain-text content of a Wikipedia article.
    """

    api_url = "https://en.wikipedia.org/w/api.php"

    params = {
        "action": "query",
        "prop": "extracts",
        "titles": page_title,
        "explaintext": 1,
        "exsectionformat": "plain",
        "format": "json",
        "formatversion": 2,
    }

    headers = {
        "User-Agent": "MyWikipediaDownloader/1.0 (your-email@example.com)"
    }

    response = requests.get(
        api_url,
        params=params,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    pages = data["query"]["pages"]

    if not pages:
        raise RuntimeError(f"Page not found: {page_title}")

    page = pages[0]

    if "missing" in page:
        raise RuntimeError(f"Wikipedia page does not exist: {page_title}")

    text = page.get("extract", "")

    # Clean excessive whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# --------------------------------------------------
# Download a Wikipedia article for Addis Ababa
# --------------------------------------------------

page = "Addis Ababa"

text = get_wikipedia_plain_text(page)

# Save as UTF-8 text
output_file = OUTPUT_DIR / "addis_ababa_wikipedia.txt"

with output_file.open("w", encoding="utf-8") as f:
    f.write(f"Tag: {TAG}\n\n")
    f.write(f"Date: {DATE}\n\n")
    f.write(f"Link: {ARTICLE_URL}\n\n")
    f.write(text)

print(f"Saved: {output_file}")
print(f"Characters: {len(text):,}")