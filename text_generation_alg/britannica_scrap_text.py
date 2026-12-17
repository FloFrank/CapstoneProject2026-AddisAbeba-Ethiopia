
# ***************************************************************************
# britannica_scrap_text.py
# ---------------------
#
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# Download a Britannica article for Addis Ababa
# 
# ***************************************************************************



from curl_cffi import requests
import trafilatura
import pathlib 
import datetime as dt


URL = "https://www.britannica.com/place/Addis-Ababa"
OUTPUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "code" / "human_text"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / (URL.replace("https://", "").replace("/", "_").replace("?", "_").replace("&", "_").replace("=", "_") + ".txt")
DATE = dt.datetime.now().strftime("%Y-%m-%d")
TAG = "Britannica Article"



def get_britannica_text(url):
    # Britannica sits behind Cloudflare, which blocks plain `requests`;
    # curl_cffi mimics a real Chrome TLS fingerprint.
    response = requests.get(
        url,
        impersonate="chrome",
        timeout=30
    )

    response.raise_for_status()

    text = trafilatura.extract(
        response.text,
        include_links=False,
        include_images=False,
        include_tables=False,
        include_comments=False,
        favor_recall=True
    )

    if not text:
        raise RuntimeError(
            "Could not extract article text. "
            "The website may have blocked the request or changed its structure."
        )

    return text


# Download article
text = get_britannica_text(URL)

# Save as UTF-8 plain text
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write(f"URL: {URL}\n\n"),
    f.write(f"Date: {DATE}\n\n"),
    f.write(f"Tag: {TAG}\n\n"),
    f.write(text)

print(f"Saved to: {OUTPUT_FILE}")
print(f"Characters: {len(text):,}")