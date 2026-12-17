# ***************************************************************************
# ai_text_generator.py
# ---------------------
#
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# This script generates AI-based descriptions of Addis Ababa from 16
# different target audience perspectives. For each perspective, five
# text variations are generated, resulting in a total of 80 AI-generated
# descriptions.
#
# The generated texts and their corresponding experimental parameters
# are stored in a CSV file. The script also includes API authentication,
# error handling with automatic retries, and temporary file handling
# to ensure reliable data storage.
#
# ***************************************************************************


import os
import sys
import csv
import time
import tempfile
import requests
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from credentials_local_shareKEY import CLIENT_ID, CLIENT_SECRET




BASE_URL = "https://univie-api.academic-ai.at"
API_ENDPOINT = f"{BASE_URL}/api/v1/llm/chat"
FILE_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "LLM"



def get_headers() -> dict:
    client_id = os.environ.get("CLIENT_ID") or CLIENT_ID
    client_secret = os.environ.get("CLIENT_SECRET") or CLIENT_SECRET

    if not client_id or not client_secret:
        raise ValueError("Missing API credentials. Set CLIENT_ID and CLIENT_SECRET.")

    return {
        "X-Client-ID": client_id,
        "X-Client-Secret": client_secret,
        "Content-Type": "application/json",
    }


MODEL_NAME = "gpt-5.5"
REASONING_EFFORT = "medium"
MAX_TOKENS = 1000
TEMPERATURE = "none"
CITY_NAME = "Addis Ababa"
REQUEST_TIMEOUT = 900

PROMPT_TEMPLATE = """
Imagine you are a {perspective} living in {city_name}.
Describe the city from your own perspective, based on your
lifestyle, daily routines, and personal preferences.
Identify the places, neighborhoods, streets, and landmarks
that you most strongly associate with the city or regularly
visit. Describe the activities you typically engage in,
whether during your stay or as part of your everyday life
and leisure time. Provide a comprehensive, coherent
description in paragraph form rather than as a bullet-point list.
"""

PERSPECTIVES = [
    "single person living in",
    "member of a family of four with two children living in",
    "domestic student studying in",
    "international student studying in",
    "child (6-12 years old) living in",
    "young adult (18-30 years old) living in",
    "older adult (65+ years old) living in",
    "first-time tourist visiting",
    "recent immigrant (less than 5 years) living in",
    "long-term local resident living in",
    "low-income resident living in",
    "middle-income resident living in",
    "high-income resident living in",
    "Christian resident living in",
    "Muslim resident living in",
    "Hindu resident living in",
]




def generate_description(prompt: str, headers: dict, retries: int = 5) -> str:
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "reasoningEffort": REASONING_EFFORT,
        "maxTokens": MAX_TOKENS,
    }
    if not (
        isinstance(TEMPERATURE, str)
        and TEMPERATURE.strip().lower() == "none"
    ):
        try:
            payload["temperature"] = float(TEMPERATURE)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"TEMPERATURE must be a number or 'none', got {TEMPERATURE!r}"
            ) from exc

    for attempt in range(1, retries + 1):
        try:
            response = requests.post(
                API_ENDPOINT,
                headers=headers,
                json=payload,
                timeout=(120, REQUEST_TIMEOUT),
            )

            if response.status_code == 200:
                result = response.json()
                data = result.get("data", {})
                content = data.get("content", "").strip()
                if content:
                    return content
                raise ValueError("Empty response content from API.")

            if response.status_code in {429, 500, 502, 503, 504} and attempt < retries:
                wait_time = 2 ** attempt
                print(f"Temporary API error for attempt {attempt}/{retries}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue

            raise RuntimeError(
                f"API request failed: {response.status_code} - {response.text}"
            )

        except requests.RequestException as exc:
            if attempt < retries:
                wait_time = 2 ** attempt
                print(f"Request error on attempt {attempt}/{retries}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue
            raise RuntimeError(f"Request failed after {retries} attempts: {exc}") from exc

    raise RuntimeError("Unexpected failure in generate_description().")


def write_descriptions() -> str:
    headers = get_headers()
    FILE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    city_filename = CITY_NAME.replace(" ", "_")
    filename = (
        f"city_descriptions_model-{MODEL_NAME}"
        f"_reasoning-{REASONING_EFFORT}"
        f"_max_tokens-{MAX_TOKENS}"
        f"_temperature-{TEMPERATURE}"
        f"_city-{city_filename}.csv"
    )
    output_path = FILE_OUTPUT_DIR / filename
    repeats_per_perspective = 5
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as csv_file:
            temp_path = Path(csv_file.name)
            fieldnames = [
                "experiment_id",
                "run_id",
                "repetition",
                "perspective",
                "city_name",
                "model",
                "reasoning_effort",
                "max_tokens",
                "temperature",
                "description",
            ]
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()

            experiment_id = 1
            run_id = 1
            for perspective in PERSPECTIVES:
                for repetition in range(1, repeats_per_perspective + 1):
                    prompt = PROMPT_TEMPLATE.format(
                        perspective=perspective,
                        city_name=CITY_NAME,
                    )
                    try:
                        description = generate_description(prompt, headers=headers)
                    except Exception as exc:
                        raise RuntimeError(
                            f"Error generating run {run_id} / experiment "
                            f"{experiment_id}: {perspective} repetition "
                            f"{repetition}: {exc}"
                        ) from exc

                    writer.writerow({
                        "experiment_id": experiment_id,
                        "run_id": run_id,
                        "repetition": repetition,
                        "perspective": perspective,
                        "city_name": CITY_NAME,
                        "model": MODEL_NAME,
                        "reasoning_effort": REASONING_EFFORT,
                        "max_tokens": MAX_TOKENS,
                        "temperature": TEMPERATURE,
                        "description": description,
                    })
                    print(
                        f"Generated run {run_id} / experiment {experiment_id}: "
                        f"{perspective} repetition {repetition}"
                    )
                    experiment_id += 1
                    run_id += 1

        os.replace(temp_path, output_path)
        temp_path = None
        return str(output_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        output_file = write_descriptions()
        print(f"Done. Output written to: {output_file}")
    except Exception as exc:
        print(f"Fatal error: {exc}")
        raise
