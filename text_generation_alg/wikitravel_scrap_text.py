# ***************************************************************************
# wikitravel_scrap_text.py
# ---------------------
#
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# The program retrieves the Wikivoyage article about Addis Ababa, 
# extracts and cleans the text, and saves it as a TXT file in data/Human. 
# 
# The file also includes the tag "Wikitravel," the current date,
# and the link to the article. 
# 
# ***************************************************************************


import requests
from bs4 import BeautifulSoup
import re
import time
import datetime as dt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data" / "Human"
ARTICLE_URL = "https://en.wikivoyage.org/wiki/Addis_Ababa"
DATE = dt.datetime.now().strftime("%Y-%m-%d")
TAG = "Wikitravel"


def clean_text(text):
    """Clean excessive whitespace and empty lines."""

    # Replace multiple spaces with one space
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()


def get_wikitravel_article(page_title):
    api_url = "https://en.wikivoyage.org/w/api.php"

    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "format": "json"
    }

    headers = {
         "User-Agent": "CapstoneProject/1.0 (student project; your-email@example.com)"
    }

    for attempt in range(6):
        response = requests.get(
            api_url,
            params=params,
            headers=headers,
            timeout=60
        )
        if response.status_code != 429:
            break
        wait = int(response.headers.get("Retry-After", 10 * (attempt + 1)))
        print(f"429 Too Many Requests, waiting {wait}s...")
        time.sleep(wait)

    response.raise_for_status()

    data = response.json()

    # Get the HTML returned by the API
    html = data["parse"]["text"]["*"]

    # Convert HTML to readable text
    soup = BeautifulSoup(html, "html.parser")

    # Remove unwanted elements
    for tag in soup(["script", "style", "table"]):
        tag.decompose()

    for heading in soup.find_all(["h2", "h3", "h4"]):
        heading.insert_before("\n\n")
        heading.insert_after("\n")

    # Extract text
    text = soup.get_text("\n")

    return clean_text(text)


# Article to download
city = "Addis Ababa"


# Retrieve and clean the article
text = get_wikitravel_article("Addis Ababa")

# Save to a UTF-8 text file
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
filename = OUTPUT_DIR / f"{city.lower()}_wikitravel.txt"
tag = TAG

with filename.open("w", encoding="utf-8") as file:
    file.write(f"tag: {tag}\n")
    file.write(f"Date: {DATE}\n")
    file.write(f"Link: {ARTICLE_URL}\n\n")
    file.write(text)

print(f"Saved cleaned text to: {filename}")