# Addis Ababa: Human and AI City Perspectives

This repository contains the code, source material, generated descriptions, and analysis results for the 2026 capstone project at the Master programm spatial data sience and geo communication course about how Addis Ababa is represented in human-written and AI-generated texts.

[![Python](https://img.shields.io/badge/Language-Python-3776AB?logo=python&logoColor=white)](#getting-started)
[![NLP](https://img.shields.io/badge/Analysis-NLP-6A5ACD)](#what-the-project-does)
[![Spatial analysis](https://img.shields.io/badge/Analysis-Spatial-2E8B57)](#what-the-project-does)
[![LLM analysis](https://img.shields.io/badge/AI-LLM%20analysis-8A2BE2)](#what-the-project-does)

The project compares descriptions written by people with descriptions generated from different resident and visitor perspectives. It studies both **semantic signatures** (which themes, places, and named entities recur) and **spatial signatures** (where named places are located and how they are distributed across the city).

## What the project does

- Collects and parses human-written material from web pages and Reddit.
- Generates AI descriptions for 16 perspectives, with five repetitions per perspective in the generation script.
- Measures text similarity with sentence embeddings and cosine similarity.
- Extracts named entities with spaCy and compares them using Jaccard similarity.
- Geocodes place-related entities around Addis Ababa and creates spatial density heatmaps.

## Repository structure

| Path | Contents |
| --- | --- |
| `text_generation_alg/` | Web and Reddit text collection, parsing, and AI text generation scripts |
| `data/Human/` | Parsed human-written descriptions used by the analyses |
| `data/LLM/` | AI-generated descriptions and their experiment metadata |
| `semantic_signature_alg/` | Cosine similarity and named-entity/Jaccard analyses |
| `spatial_signature_alg/` | Place extraction, geocoding, and spatial analysis for human and AI texts |
| `mapping_alg/` | Kernel-density heatmap generation |
| `spatial_data/bounding_box/` | Shapefile defining the study area |
| `raw_data/` | Locally collected source pages and related downloaded files |
| `scratch_space/` | Intermediate entity, geospatial, and analysis files |
| `results/` | Generated plots, tables, and heatmaps |

## Getting started

The repository does not currently include a dependency lockfile or `requirements.txt`. Create a virtual environment and install the libraries used by the scripts:

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

```bash
python -m pip install pandas numpy matplotlib seaborn sentence-transformers spacy geopandas geopy contextily scikit-learn pyproj requests beautifulsoup4 trafilatura curl_cffi
python -m spacy download en_core_web_lg
```

Some geospatial packages may require platform-specific system libraries. The sentence-transformer model is downloaded when it is first used.

## Running analyses

Run commands from the repository root. For example:

```bash
python semantic_signature_alg/cross_perspective_cosine_similarity_llm.py
python semantic_signature_alg/cross_perspective_jaccard_index_llm.py
python semantic_signature_alg/ai-human_cosine_similarity_whole_description.py
python semantic_signature_alg/ai-human_jaccard_places_named_entities.py
python semantic_signature_alg/human-human_cosine_similarity_whole_description.py
python semantic_signature_alg/cross_perspective_jaccard_index_human.py
```

Spatial analysis scripts:

```bash
python spatial_signature_alg/spatial_signature_llm.py
python spatial_signature_alg/spatial_signature_human.py
```

The scripts read input files from `data/` and write visualizations and other outputs under `results/` and `scratch_space/`. Some scripts process every matching CSV in their input directory. Review their input and output paths before running them on new or large datasets.

## Generating AI descriptions

`text_generation_alg/ai_text_generator.py` sends requests to the University of Vienna Academic AI API and writes its output to `data/LLM/`. It requires `CLIENT_ID` and `CLIENT_SECRET`. Set them as environment variables and never commit credentials:

```bash
# Windows PowerShell
$env:CLIENT_ID = "your-client-id"
$env:CLIENT_SECRET = "your-client-secret"

# macOS / Linux
export CLIENT_ID="your-client-id"
export CLIENT_SECRET="your-client-secret"
```

The current script also imports `credentials_local_shareKEY.py` when it starts. A fresh clone must therefore have that local module available, or the import should be adapted to use environment variables alone. Do not add real credentials to the repository.

## Geocoding and external services

Spatial analyses use the Nominatim geocoder and basemap tiles, so they require an internet connection. Geocoding is rate-limited in the scripts; preserve the service's usage policy when processing additional data.

## Data and interpretation

The repository includes collected source material and generated descriptions. Respect the original websites' terms and the rights of authors when reusing or redistributing those materials. AI-generated descriptions are model outputs, not evidence of actual residents' experiences. Similarity scores and heatmaps reflect the project's selected data, entity extraction, geocoding, and analysis methods; they should not be interpreted as a complete or unbiased representation of the city.

No project license is currently specified. Add a license before reusing or redistributing the project code.
