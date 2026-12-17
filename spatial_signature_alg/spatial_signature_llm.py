# ***************************************************************************
# spatial_signature_llm.py
# ---------------------
#
# Author               : Florian Frank
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# The Python script analyzes LLM-generated city descriptions in CSV files. 
# It uses spaCy to identify locations and organizations, then geocodes them 
# with Nominatim, using Addis Ababa as geographical context.

# The results are saved as GeoJSON, clipped to a predefined bounding box, 
# and grouped by model and perspective. Finally, a separate heatmap is 
# created for each group to visualize its spatial signature.
# 
# ***************************************************************************

import os

os.environ.pop("PROJ_LIB", None)

import json
import re
import sys
from pathlib import Path
import numpy as np

import geopandas as gpd
import pandas as pd
import spacy
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from mapping_alg.heatmap_spatial_signature import create_heatmap


FINISH_DIR = PROJECT_DIR / "results" / "spatial_signature" / "llm"
INPUT_DIR = PROJECT_DIR / "data" / "LLM"
GEOJSON_DIR = PROJECT_DIR / "scratch_space"
SHAPEFILE = PROJECT_DIR / "spatial_data" / "bounding_box" / "bounding_box.shp"


def process_csv(input_file, nlp, geocode, cache, bounding_box):
    print(f"Verarbeite: {input_file.name}")
    df = pd.read_csv(input_file)
    if df.empty:
        raise ValueError(f"{input_file.name}: The input CSV has no rows for the map header.")

    required_columns = ["model", "max_tokens", "temperature", "description", "perspective"]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{input_file.name}: Missing columns: {', '.join(missing_columns)}")
    city_column = next(
        (column for column in ("city", "city_name") if column in df.columns),
        None,
    )
    if city_column is None:
        raise ValueError(f"{input_file.name}: Missing city column (expected 'city' or 'city_name').")
    if df["perspective"].isna().any():
        raise ValueError(f"{input_file.name}: Missing perspective value.")
    if df["perspective"].map(lambda value: not str(value).strip()).any():
        raise ValueError(f"{input_file.name}: Empty perspective value.")
    if df["model"].isna().any():
        raise ValueError(f"{input_file.name}: Missing model value.")
    if df["model"].map(lambda value: not str(value).strip()).any():
        raise ValueError(f"{input_file.name}: Empty model value.")

    labels = ["GPE", "LOC", "FAC", "ORG"]
    results = {label: [] for label in labels}
    city_names = {"addis ababa", "addis abeba", "addis", "addisababa", "addis ababa's", "ethiopia", "oromo", "africa", "addis ababas"
                  ,"'s"}
    for text in df["description"]:
        doc = nlp(text)
        for label in labels:
            ents = list(dict.fromkeys(
                ent.text for ent in doc.ents
                if ent.label_ == label
                and ent.text.strip().casefold().replace("’", "'") not in city_names
            ))
            results[label].append(", ".join(ents))

    print("Finished extracting entities.")
    for label in labels:
        df[label] = results[label]

    def get_coords(name):
        if name not in cache:
            geo = geocode(f"{name},Addis Ababa")
            cache[name] = (geo.latitude, geo.longitude) if geo else None
        return cache[name]

    geojson_features = []
    print("Starting to process locations...")
    for label in labels:
        for row_number, locations in enumerate(df[label], start=1):
            if isinstance(locations, str) and locations:
                for name in locations.split(", "):
                    coords = get_coords(name)
                    if coords is not None:
                        geojson_features.append({
                            "type": "Feature",
                            "geometry": {
                                "type": "Point",
                                "coordinates": [coords[1], coords[0]],
                            },
                            "properties": {
                                "source_row": row_number,
                                "entity_type": label,
                                "place_name": name,
                                "perspective": df.loc[row_number - 1, "perspective"],
                                "model": df.loc[row_number - 1, "model"],
                                "reasoning_effort": (df.loc[row_number - 1, "reasoning_effort"]
                                    if "reasoning_effort" in df.columns else None
                                ),
                                "temperature": (
                                                df.loc[row_number - 1, "temperature"].item()
                                                if isinstance(df.loc[row_number - 1, "temperature"], np.generic)
                                                else df.loc[row_number - 1, "temperature"]
                                ),
                                "repetition": int(df.loc[row_number - 1, "repetition"]),
                                "experiment_id": int(df.loc[row_number - 1, "experiment_id"])
                            },
                        })

    print("Finished processing locations.")
    geojson_output_file = GEOJSON_DIR / f"{input_file.stem}.geojson"
    with geojson_output_file.open("w", encoding="utf-8") as geojson_file:
        json.dump(
            {"type": "FeatureCollection", "features": geojson_features},
            geojson_file,
            ensure_ascii=False,
            indent=2,
        )
    print(f"GeoJSON saved: {geojson_output_file}")

    if geojson_features:
        gdf = gpd.GeoDataFrame.from_features(
            geojson_features,
            crs="EPSG:4326",
        )
        gdf_clipped = gpd.clip(gdf, bounding_box)
        clipped_features = list(gdf_clipped.iterfeatures())
    else:
        clipped_features = []

    clipped_geojson_file = GEOJSON_DIR / f"{input_file.stem}_clipped.geojson"
    with clipped_geojson_file.open("w", encoding="utf-8") as geojson_file:
        json.dump(
            {"type": "FeatureCollection", "features": clipped_features},
            geojson_file,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Clipped GeoJSON saved: {clipped_geojson_file}")

    groups = df.groupby(["perspective", "model"], sort=False)
    for (perspective, model), group in groups:
        perspective_label = str(perspective).strip()
        model_label = str(model).strip()
        perspective_features = [
            feature for feature in clipped_features
            if feature["properties"]["perspective"] == perspective
            and feature["properties"]["model"] == model
        ]
        if not perspective_features:
            print(
                f"Warning: {input_file.name}: No heatmap data available for model "
                f"'{model_label}' and perspective '{perspective_label}'.continue."
            )
            continue

        input_name = input_file.stem
        if input_name.startswith("city_descriptions_"):
            input_name = input_name[len("city_descriptions_"):]
        if input_name.startswith("model-"):
            input_name = input_name[len("model-"):]
        input_name = re.sub(r"_city-.*$", "_city", input_name)
        filename_perspective = re.sub(
            r'[<>:"/\\|?*\x00-\x1f]', "_", perspective_label
        ).strip(" .")[:60].rstrip(" .")
        filename_perspective = re.sub(r"\s+", "", filename_perspective)
        output_file = FINISH_DIR / f"{input_name}_{filename_perspective}.png"
        header_row = group.iloc[0]
        header_columns = ["reasoning_effort", "max_tokens", "temperature"]
        map_header = []
        if "reasoning_effort" not in df.columns:
            map_header.append("reasoning_effort not provided")
        else:
            if pd.isna(header_row["reasoning_effort"]):
                raise ValueError(
                    f"{input_file.name}: Missing header value: reasoning_effort"
                )
            map_header.append(str(header_row["reasoning_effort"]))
        for column in header_columns[1:]:
            if pd.isna(header_row[column]):
                raise ValueError(f"{input_file.name}: Missing header value: {column}")
            map_header.append(str(header_row[column]))

        map_header.extend([
            f"Model: {model_label}",
            f"Perspective: {perspective_label}",
        ])
        city_value = header_row["city_name"]
        if pd.isna(city_value) or not str(city_value).strip():
            raise ValueError(f"{input_file.name}: Missing header value: city_name")
        map_header.append(str(city_value).strip())

        create_heatmap(perspective_features, map_header, output_file)
    print(f"Finished processing: {input_file.name}")


def main():
    csv_files = sorted(INPUT_DIR.glob("*.csv"))
    if not csv_files:
        raise ValueError(f"Keine CSV-Dateien gefunden in: {INPUT_DIR}")

    box = gpd.read_file(SHAPEFILE)
    if box.empty or box.geometry.is_empty.all():
        raise ValueError("no bounding box found.")
    if box.crs is None:
        raise ValueError("no CRS found for the bounding box.")
    bounding_box = box.to_crs("EPSG:4326")

    nlp = spacy.load("en_core_web_lg")
    geolocator = Nominatim(user_agent="geocader_1", timeout=10)
    geocode = RateLimiter(
        geolocator.geocode,
        min_delay_seconds=1.1,
        swallow_exceptions=False,
    )
    cache = {}

    for input_file in csv_files:
        process_csv(input_file, nlp, geocode, cache, bounding_box)


if __name__ == "__main__":
    main()
