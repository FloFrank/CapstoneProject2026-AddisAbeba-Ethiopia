# ***************************************************************************
# cross_perspective_jaccard_index_llm.py
# ---------------------
#
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# The Python script analyzes how consistently LLM-generated descriptions mention 
# the same named entities across repeated runs. It uses spaCy to extract 
# entities and compares their sets pairwise using **Jaccard similarity**.
# 
# For each perspective, it calculates separate average scores for place-related
# entities and for all named entities. The results are saved as CSV files and 
# visualized in bar charts for each model configuration.
# ***************************************************************************



import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import spacy

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
INPUT_DIR = PROJECT_DIR / "data" / "LLM"
ENTITY_JSON_DIR = PROJECT_DIR / "scratch_space"
SOURCE_METADATA_JSON = ENTITY_JSON_DIR / "source_csv_metadata.json"
PLOT_DIR = PROJECT_DIR / "results" / "semantic_signature" / "llm"
CSV_DIR = PLOT_DIR / "csv"
PLACE_TYPES = {"GPE", "LOC", "FAC", "ORG"}
EXPECTED_PERSPECTIVES = 16
EXPECTED_REPETITIONS = 5
SOURCE_REQUIRED_COLUMNS = {
    "experiment_id",
    "run_id",
    "repetition",
    "perspective",
    "city_name",
    "model",
    "max_tokens",
    "temperature",
    "description",
}
REQUIRED_COLUMNS = {
    "experiment_id",
    "run_id",
    "repetition",
    "perspective",
    "city_name",
    "model",
    "reasoning_effort",
    "max_tokens",
    "temperature",
    "entity_type",
    "entity",
}


def extract_entities(source_csv, nlp):
    source_data = pd.read_csv(source_csv)
    if source_data.empty:
        raise ValueError(f"{source_csv.name}: The input CSV has no rows.")

    missing_columns = SOURCE_REQUIRED_COLUMNS - set(source_data.columns)
    if missing_columns:
        raise ValueError(
            f"{source_csv.name}: Missing columns: {', '.join(sorted(missing_columns))}"
        )
    if "reasoning_effort" not in source_data.columns:
        source_data["reasoning_effort"] = "not provided"

    descriptions = source_data["description"].fillna("").astype(str).tolist()
    records = []
    for row_index, doc in enumerate(nlp.pipe(descriptions)):
        source_row = source_data.iloc[row_index].to_dict()
        entities = [
            ent for ent in doc.ents
            if ent.text.strip()
        ]
        if not entities:
            records.append({
                **source_row,
                "entity_type": None,
                "entity": None,
            })
            continue

        for ent in entities:
            records.append({
                **source_row,
                "entity_type": ent.label_,
                "entity": ent.text.strip(),
            })

    output_file = ENTITY_JSON_DIR / f"{source_csv.stem}_entities.json"
    pd.DataFrame(records).to_json(
        output_file,
        orient="records",
        force_ascii=False,
        indent=2,
    )
    print(f"Entity JSON saved to: {output_file}")
    return output_file


def get_config_value(data, input_file, column):
    values = data[column].dropna().unique()
    if len(values) > 1:
        raise ValueError(f"{input_file.name}: Expected one {column} value, found {len(values)}.")
    if not len(values) or not str(values[0]).strip():
        return "not provided"
    return str(values[0]).strip()


def generate_source_metadata(source_csv_dir):
    source_csvs = sorted(source_csv_dir.glob("*.csv"))
    if not source_csvs:
        raise FileNotFoundError(f"No source CSV files found in: {source_csv_dir}")

    source_metadata = {}
    for source_csv in source_csvs:
        columns = set(pd.read_csv(source_csv, nrows=0).columns)
        missing_columns = {"perspective", "repetition"} - columns
        if missing_columns:
            raise ValueError(
                f"{source_csv.name}: Missing columns: {', '.join(sorted(missing_columns))}"
            )

        source_data = pd.read_csv(source_csv, usecols=["perspective", "repetition"])
        source_data["perspective"] = source_data["perspective"].astype("string").str.strip()
        source_data = source_data[
            source_data["perspective"].notna() & source_data["perspective"].ne("")
        ]
        source_metadata[source_csv.stem] = {
            "perspectives": (
                source_data["perspective"].dropna().drop_duplicates().tolist()
            ),
            "repetitions": sorted(
                pd.to_numeric(source_data["repetition"], errors="raise")
                .dropna()
                .unique()
                .tolist()
            ),
        }

    SOURCE_METADATA_JSON.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_METADATA_JSON.write_text(
        json.dumps(source_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return json.loads(SOURCE_METADATA_JSON.read_text(encoding="utf-8"))


def calculate_results(input_file, source_metadata, source_csv_dir=INPUT_DIR):
    df = pd.read_json(input_file)
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"{input_file.name}: Missing columns: {', '.join(sorted(missing_columns))}")

    config = {
        column: get_config_value(df, input_file, column)
        for column in ("model", "reasoning_effort", "temperature", "city_name", "max_tokens")
    }
    data = df.dropna(
        subset=["perspective", "repetition", "entity_type", "entity", "model"]
    ).copy()
    data["perspective"] = data["perspective"].astype("string").str.strip()
    data["entity"] = data["entity"].astype("string").str.strip().str.casefold()
    data["entity_type"] = data["entity_type"].astype("string").str.strip().str.upper()
    data["model"] = data["model"].astype("string").str.strip()
    data = data[
        (data["perspective"] != "")
        & (data["entity"] != "")
        & (data["entity_type"] != "")
        & (data["model"] != "")
    ]
    data["repetition"] = pd.to_numeric(data["repetition"], errors="raise")

    configuration_name = input_file.stem.removesuffix("_entities")
    source_csv = source_csv_dir / f"{configuration_name}.csv"
    config_metadata = source_metadata.get(configuration_name)
    if config_metadata is None:
        raise FileNotFoundError(f"Matching source CSV not found: {source_csv}")
    perspectives = config_metadata["perspectives"]
    repetitions = config_metadata["repetitions"]
    if not perspectives:
        raise ValueError(f"{input_file.name}: No non-empty perspectives found in {source_csv.name}.")
    if len(perspectives) != EXPECTED_PERSPECTIVES:
        print(
            f"Warning: {input_file.name}: Expected {EXPECTED_PERSPECTIVES} perspectives, "
            f"found {len(perspectives)} in {source_csv.name}; calculating available perspectives."
        )
    if len(repetitions) != EXPECTED_REPETITIONS:
        raise ValueError(
            f"{input_file.name}: Expected {EXPECTED_REPETITIONS} repetitions, "
            f"found {len(repetitions)} in {source_csv.name}."
        )
    unexpected_perspectives = set(data["perspective"].unique()) - set(perspectives)
    if unexpected_perspectives:
        raise ValueError(
            f"{input_file.name}: Entities found for unknown perspectives: "
            f"{', '.join(sorted(unexpected_perspectives))}."
        )

    entity_types = set(data["entity_type"].unique())
    categories = {
        "place names (GPE/LOC/FAC/ORG)": PLACE_TYPES,
        "named entities (all types)": entity_types,
    }
    iteration_pairs = list(combinations(repetitions, 2))
    summary_rows = []
    pair_rows = []

    for perspective in perspectives:
        perspective_data = data[data["perspective"] == perspective]
        for category, included_types in categories.items():
            names_by_repetition = {
                repetition: set(
                    rows.loc[rows["entity_type"].isin(included_types), "entity"]
                )
                for repetition, rows in perspective_data.groupby("repetition")
            }
            scores = []

            for repetition_1, repetition_2 in iteration_pairs:
                set_1 = names_by_repetition.get(repetition_1, set())
                set_2 = names_by_repetition.get(repetition_2, set())
                intersection = set_1 & set_2
                union = set_1 | set_2
                score = len(intersection) / len(union) if union else None
                if score is not None:
                    scores.append(score)

                pair_rows.append({
                    "model_configuration": configuration_name,
                    **config,
                    "perspective": perspective,
                    "category": category,
                    "repetition_1": repetition_1,
                    "repetition_2": repetition_2,
                    "intersection_count": len(intersection),
                    "union_count": len(union),
                    "jaccard": score,
                })

            summary_rows.append({
                "model_configuration": configuration_name,
                **config,
                "perspective": perspective,
                "category": category,
                "mean_jaccard": sum(scores) / len(scores) if scores else float("nan"),
                "valid_pairs": len(scores),
                "total_pairs": len(iteration_pairs),
            })

    return pd.DataFrame(summary_rows), pd.DataFrame(pair_rows), perspectives, config


def save_chart(input_file, summary, perspectives, config):
    sns.set(style="whitegrid")
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.barplot(
        x="mean_jaccard",
        y="perspective",
        hue="category",
        data=summary,
        order=perspectives,
        ax=ax,
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("mean Jaccard pairwise score")
    ax.set_ylabel("Perspective")
    ax.set_title(
        f"Jaccard similarity per perspective — {config['model']}\n"
        f"reasoning_effort={config['reasoning_effort']} | "
        f"temperature={config['temperature']} | city_name={config['city_name']}"
    )
    ax.legend(title="Category")
    sns.despine()
    fig.tight_layout()
    plot_path = PLOT_DIR / f"jaccard_{input_file.stem.removesuffix('_entities')}.png"
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved to: {plot_path}")


def main(input_dir=INPUT_DIR):
    source_csvs = sorted(input_dir.glob("*.csv"))
    if not source_csvs:
        raise FileNotFoundError(f"No source CSV files found in: {input_dir}")

    ENTITY_JSON_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    source_metadata = generate_source_metadata(input_dir)
    nlp = spacy.load("en_core_web_lg")
    input_files = [
        extract_entities(source_csv, nlp)
        for source_csv in source_csvs
    ]
    all_summaries = []
    all_pairs = []

    for input_file in input_files:
        summary, pairs, perspectives, config = calculate_results(
            input_file, source_metadata, input_dir
        )
        save_chart(input_file, summary, perspectives, config)
        all_summaries.append(summary)
        all_pairs.append(pairs)

    pd.concat(all_summaries, ignore_index=True).to_csv(
        CSV_DIR / "jaccard_results.csv", index=False, sep=";"
    )
    pd.concat(all_pairs, ignore_index=True).to_csv(
        CSV_DIR / "jaccard_pairs.csv", index=False, sep=";"
    )
    print(f"Processed {len(input_files)} configurations.")
    print(f"Summary and pair results saved to: {CSV_DIR}")


if __name__ == "__main__":
    main()
