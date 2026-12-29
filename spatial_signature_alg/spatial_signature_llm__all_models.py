import os

os.environ.pop("PROJ_LIB", None)

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import spacy
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from mapping_alg.heatmap_spatial_signature import create_heatmap


INPUT_DIR = PROJECT_DIR / "data" / "LLM"
SCRATCH_DIR = PROJECT_DIR / "scratch_space"
GEOJSON_DIR = PROJECT_DIR / "spatial_data" / "llm_data"
OUTPUT_DIR = PROJECT_DIR / "results" / "spatial_signature" / "LLM"
SHAPEFILE = PROJECT_DIR / "spatial_data" / "bounding_box" / "bounding_box.shp"
MERGED_CSV = SCRATCH_DIR / "llm_descriptions_all_models.csv"
HEATMAP_FILE = OUTPUT_DIR / "all_models_all_perspectives.png"
REQUIRED_COLUMNS = {"model", "perspective", "description"}
ENTITY_LABELS = {"GPE", "LOC", "FAC", "ORG"}
CITY_NAMES = {
    "addis ababa",
    "addis ababa's",
    "addis ababas",
    "addis-ababa",
    "addis ababa-",
    "addis abeba",
    "adis ababa",
    "addis",
    "addisababa",
    "ethiopia",
    "oromo",
    "africa",
    "'s",
}


def merge_csv_files(input_dir: Path, output_file: Path) -> tuple[pd.DataFrame, list[Path]]:
    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    frames = []
    for csv_file in csv_files:
        frame = pd.read_csv(csv_file)
        missing_columns = REQUIRED_COLUMNS - set(frame.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{csv_file.name}: Missing required columns: {missing}")

        for column in ("model", "perspective"):
            values = frame[column]
            if values.isna().any() or values.astype("string").str.strip().eq("").any():
                raise ValueError(f"{csv_file.name}: Missing {column} value in one or more rows.")

        frame["source_file"] = csv_file.name
        frames.append(frame)

    merged = pd.concat(frames, ignore_index=True, sort=False)
    if merged.empty:
        raise ValueError(f"No description rows found in CSV files under {input_dir}")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_file, index=False)
    return merged, csv_files


def extract_locations(
    descriptions: pd.DataFrame,
    nlp,
    geocode,
) -> list[dict]:
    geocode_cache = {}
    locations = []
    texts = descriptions["description"].fillna("").astype(str)

    for source_row, (doc, (_, row)) in enumerate(
        zip(nlp.pipe(texts, batch_size=32), descriptions.iterrows()),
        start=1,
    ):
        entities = dict.fromkeys(
            entity.text.strip()
            for entity in doc.ents
            if entity.label_ in ENTITY_LABELS
            and entity.text.strip().casefold().replace("’", "'") not in CITY_NAMES
        )
        for entity in entities:
            if entity not in geocode_cache:
                result = geocode(f"{entity}, Addis Ababa, Ethiopia")
                geocode_cache[entity] = (
                    (result.latitude, result.longitude) if result else None
                )

            coordinates = geocode_cache[entity]
            if coordinates is None:
                continue

            locations.append(
                {
                    "place_name": entity,
                    "entity_type": next(
                        item.label_
                        for item in doc.ents
                        if item.text.strip() == entity and item.label_ in ENTITY_LABELS
                    ),
                    "latitude": coordinates[0],
                    "longitude": coordinates[1],
                    "source_file": row["source_file"],
                    "source_row": source_row,
                    "model": row["model"],
                    "perspective": row["perspective"],
                }
            )

    return locations


def main() -> None:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    GEOJSON_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    descriptions, csv_files = merge_csv_files(INPUT_DIR, MERGED_CSV)
    print(f"Merged {len(csv_files)} CSV files ({len(descriptions)} descriptions): {MERGED_CSV}")

    box = gpd.read_file(SHAPEFILE)
    if box.empty or box.geometry.is_empty.all():
        raise ValueError("No bounding box found.")
    if box.crs is None:
        raise ValueError("No CRS found for the bounding box.")
    bounding_box = box.to_crs("EPSG:4326")

    nlp = spacy.load("en_core_web_lg")
    geolocator = Nominatim(user_agent="spatial_signature_llm_all_models", timeout=10)
    geocode = RateLimiter(
        geolocator.geocode,
        min_delay_seconds=1.1,
        swallow_exceptions=False,
    )
    locations = extract_locations(descriptions, nlp, geocode)
    if not locations:
        raise ValueError("No locations could be extracted and geocoded from the CSV files.")

    gdf = gpd.GeoDataFrame(
        locations,
        geometry=gpd.points_from_xy(
            [location["longitude"] for location in locations],
            [location["latitude"] for location in locations],
        ),
        crs="EPSG:4326",
    )
    gdf.to_file(GEOJSON_DIR / "all_models_all_perspectives.geojson", driver="GeoJSON")

    clipped = gpd.clip(gdf, bounding_box)
    clipped_file = GEOJSON_DIR / "all_models_all_perspectives_clipped.geojson"
    clipped.to_file(clipped_file, driver="GeoJSON")
    if clipped.empty:
        raise ValueError("No geocoded locations fall inside the bounding box.")

    header = [
        "All LLM models and perspectives",
        f"Models: all {descriptions['model'].nunique()}",
        f"Perspectives: all {descriptions['perspective'].nunique()}",
        f"CSV files: {len(csv_files)} | Descriptions: {len(descriptions)}",
        "Addis Ababa",
    ]
    heatmap_features = [
        {"geometry": feature["geometry"]}
        for feature in clipped.iterfeatures()
    ]
    create_heatmap(heatmap_features, header, HEATMAP_FILE)


if __name__ == "__main__":
    main()
