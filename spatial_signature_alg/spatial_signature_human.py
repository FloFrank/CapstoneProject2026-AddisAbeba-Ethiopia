# ***************************************************************************
# spatial_signature_human.py
# ---------------------
#
# Author               : Florian Frank
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# The Python script reads text files and uses spaCy to identify geographic 
# locations and organizations. It geocodes the identified entities with 
# Nominatim and saves them as GeoJSON. 
# 
# The points are then clipped to a predefined area and visualized as a heatmap. 
# Source and tag information from each text are retained as metadata.
# 
# ***************************************************************************



import os
os.environ.pop("PROJ_LIB", None)
import json
import re
import sys
from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import geopandas as gpd
import pandas as pd
import spacy
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim
from mapping_alg.heatmap_spatial_signature import create_heatmap


INPUT_DIR = PROJECT_DIR / "data" / "Human"
DATA_DIR = PROJECT_DIR / "spatial_data" / "human_data"
OUTPUT_DIR = PROJECT_DIR / "results" / "spatial_signature" / "human"
SCRATCH_DIR = PROJECT_DIR / "scratch_space"
SHAPEFILE = PROJECT_DIR / "spatial_data" / "bounding_box" / "bounding_box.shp"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)


def extract_source(text):
    match = re.search(
        r"(?im)^[ \t]*Source[ \t]*:[ \t]*(.+?)[ \t]*$|https?://[^\s<>\"']+",
        text,
    )
    if match is None:
        return None
    return (match.group(1) or match.group(0)).strip()

def extract_tag(text):
    match = re.search(r"(?im)^[ \t]*Tag[ \t]*:[ \t]*(.+?)[ \t]*$", text)
    return match.group(1).strip() if match else None


### alle Human txt Dateien von imout Verzeichnis einlesen und in einer txt Datei zusammenfassen
all_texts = []
texts_with_metadata = []
for txt_file in INPUT_DIR.glob("*.txt"):
    with open(txt_file, "r", encoding="utf-8") as f:
        text = f.read()
    all_texts.append(text)
    texts_with_metadata.append((text, extract_source(text), extract_tag(text)))

combined_text_file = SCRATCH_DIR / "combined_human_texts.txt"
with open(combined_text_file, "w", encoding="utf-8") as f:
    f.write("\n".join(all_texts))


### SpaCy NLP-Modell laden
nlp = spacy.load("en_core_web_lg")

### combined_human_texts.txt mit SpaCy verarbeiten
with open(combined_text_file, "r", encoding="utf-8") as f:
    combined_text = f.read()

labels = ["GPE", "LOC", "FAC", "ORG"]
city_names = {"addis ababa", "addis abeba", "addis", "addisababa", "addis ababa's", "ethiopia", "oromo", "africa", "addis ababas"
              ,"'s","addis-ababa","adis ababa", "addis ababa-"}
entities_with_metadata = []
for text, source, tag in texts_with_metadata:
    doc = nlp(text)
    entities = dict.fromkeys(
        ent.text for ent in doc.ents
        if ent.label_ in labels
        and ent.text.strip().casefold().replace("’", "'") not in city_names
    )
    entities_with_metadata.extend((entity, source, tag) for entity in entities)


### Entitäten geocodieren und als geojson speichern
print("starting geocoding...")

geolocator = Nominatim(user_agent="human_geo", timeout=10)
geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1)


locations = []
for entity, source, tag in entities_with_metadata:
    location = geocode(entity)
    if location:
        locations.append({
            "name": entity,
            "latitude": location.latitude,
            "longitude": location.longitude,
            "source": source,
            "tag": tag,
        })

gdf = gpd.GeoDataFrame(
    locations,
    geometry=gpd.points_from_xy([loc["longitude"] for loc in locations], [loc["latitude"] for loc in locations]),
    crs="EPSG:4326"
)

geojson_file = DATA_DIR / "human_locations.geojson"
gdf.to_file(geojson_file, driver="GeoJSON")


### geocodierete Enitäten mit bounding box clipping dass alle entitäten innerhalb der Bounding Box liegen
bounding_box = gpd.read_file(SHAPEFILE)
gdf_clipped = gpd.clip(gdf, bounding_box)

geojson_clipped_file = DATA_DIR / "human_locations_clipped.geojson"
gdf_clipped.to_file(geojson_clipped_file, driver="GeoJSON")
print("clipped geojson saved to", geojson_clipped_file)


### Heatmap der geocodierten und beschnittenen Entitäten erstellen
heatmap_file = OUTPUT_DIR / "human_locations_heatmap.png"
heatmap_features = [
    {"geometry": feature["geometry"]}
    for feature in gdf_clipped.iterfeatures()
]
create_heatmap(heatmap_features, ["Human locations"], heatmap_file)
print("heatmap saved to", heatmap_file)
