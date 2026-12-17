# ***************************************************************************
# heatmap_spatial_signature.py
# ---------------------
#
# Author               : Florian Frank
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# The Python script creates a heatmap from geocoded locations 
# stored in a GeoJSON file. It uses Gaussian kernel density estimation
# to show where locations are concentrated within the bounding box of 
# Addis Ababa. The heatmap and location points are displayed on a basemap 
# and saved as a PNG file. Model settings from a CSV file are included in 
# the map title and filename.
# 
#
# ***************************************************************************





import os


os.environ.pop("PROJ_LIB", None)

from pathlib import Path
import json
import re

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import contextily as ctx
from pyproj import Transformer
from sklearn.neighbors import KernelDensity
import geopandas as gpd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
FINISH_DIR = PROJECT_DIR / "results" / "spatial_signature" / "human"
INPUT_FILE = PROJECT_DIR / "data" / "Human" / "city_descriptions_model-gpt-5.5_reasoning-none_max_tokens-500_temperature-1.5_city-Addis_Ababa.csv"
GEOJSON_OUTPUT_FILE = PROJECT_DIR / "spatial_data" / "human_data" / "human_locations_clipped.geojson"


def create_heatmap(geojson_features, header, output_file):
    heatmap_data = [
        feature["geometry"]["coordinates"]
        for feature in geojson_features
    ]
    if not heatmap_data:
        raise ValueError("no heatmap data available.")

    # GeoJSON: Längengrad, Breitengrad
    coordinates = np.asarray(heatmap_data)
    longitude = coordinates[:, 0]
    latitude = coordinates[:, 1]

    # Projektion nach UTM-Zone 37N, passend für Addis Abeba
    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:32637",
        always_xy=True,
    )
    x, y = transformer.transform(longitude, latitude)
    points = np.column_stack((x, y))

    bandwidth = 500  # Meter
    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth)
    kde.fit(points)

    shp_file = BASE_DIR.parent / "spatial_data" / "bounding_box" / "bounding_box.shp"
    box = gpd.read_file(shp_file)

    if box.empty or box.geometry.is_empty.all():
        raise ValueError("No bounding box found.")

    if box.crs is None:
        raise ValueError("Boundingbox does not have a coordinate system.")

    # Die Heatmap verwendet UTM 37N.
    box = box.to_crs("EPSG:32637")
    min_x, min_y, max_x, max_y = box.total_bounds

    x_grid = np.linspace(min_x, max_x, 1000)
    y_grid = np.linspace(min_y, max_y, 1000)
    xx, yy = np.meshgrid(x_grid, y_grid)

    grid_points = np.column_stack((xx.ravel(), yy.ravel()))
    density = np.exp(kde.score_samples(grid_points)).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(10, 8))
    try:
        visible_density = np.ma.masked_less(density, density.max() * 0.02)
        heatmap = ax.pcolormesh(
            xx, yy, visible_density, shading="auto", cmap="hot", alpha=0.5, zorder=2
        )
        ax.scatter(x, y, s=5, c="darkblue", alpha=0.5, label="Places", zorder=3)
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_y, max_y)
        ctx.add_basemap(
            ax,
            crs="EPSG:32637",
            source=ctx.providers.Esri.WorldGrayCanvas,
            zorder=0,
        )

        colorbar = fig.colorbar(heatmap, ax=ax, label="density")
        colorbar.ax.set_xlabel(f"n: {len(geojson_features)}", labelpad=8)
        ax.set_title("Kernel Density Estimation\n" + " | ".join(header))
        ax.set_xlabel("east UTM (Meter)")
        ax.set_ylabel("north UTM (Meter)")
        ax.set_aspect("equal")
        ax.legend(loc="upper right")

        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    print(f"heatmap saved: {output_file}")


if __name__ == "__main__":
    df = pd.read_csv(INPUT_FILE)
    header_columns = ["model", "reasoning_effort", "max_tokens", "temperature", "city_name"]
    if df.empty:
        raise ValueError("The input CSV has no rows for the map header.")
    header_row = df.iloc[0][header_columns]
    if header_row.isna().any():
        raise ValueError("The first row contains missing values for the map header.")
    header = [str(value) for value in header_row]
    filename_parts = [re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .") for value in header]
    if any(not part for part in filename_parts):
        raise ValueError("A map header value cannot be used in the output filename.")
    output_name = "heatmap_" + "_".join(filename_parts) + ".png"
    if len(output_name) > 200:
        raise ValueError("The map output filename is too long.")

    with GEOJSON_OUTPUT_FILE.open("r", encoding="utf-8") as geojson_file:
        geojson_features = json.load(geojson_file)["features"]

    create_heatmap(geojson_features, header, FINISH_DIR / output_name)
