# ***************************************************************************
# cross_perspective_cosine_similarity_llm.py
# ---------------------
#
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# The Python script analyzes the semantic similarity of LLM-generated
# city descriptions. It uses a Sentence Transformer to convert each description
# into a vector representation, splitting longer texts into overlapping chunks.
#
# The script calculates average cosine similarities within and between 
# perspectives and visualizes them as heatmaps. It also compares model 
# configurations for each perspective, creating additional heatmaps that 
# show how similar their generated descriptions are.
#
# ***************************************************************************





from itertools import combinations, product
from pathlib import Path
import re
import numpy as np
from sentence_transformers import SentenceTransformer


import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
INPUT_DIR = PROJECT_DIR / "data" / "LLM"
PLOT_DIR = PROJECT_DIR / "results" / "semantic_signature" / "llm"
EXPECTED_PERSPECTIVES = 16
EXPECTED_REPETITIONS = 5




def analyze_csv(input_file, model): ### hier wird die funktion implementiert, die eine CSV-Datei analysiert
    df = pd.read_csv(input_file)

    CHUNK_TOKENS = 300
    OVERLAP_TOKENS = 50
    tokenizer = model.tokenizer

    def encode_description(description):
        token_ids = tokenizer.encode(description, add_special_tokens=False)
        if not token_ids:
            return np.zeros(model.get_sentence_embedding_dimension())

        step_size = CHUNK_TOKENS - OVERLAP_TOKENS
        chunks = [
            tokenizer.decode(
                token_ids[start:start + CHUNK_TOKENS],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            for start in range(0, len(token_ids), step_size)
        ]

        chunk_vectors = model.encode(chunks, normalize_embeddings=True)
        text_vector = np.mean(chunk_vectors, axis=0)
        norm = np.linalg.norm(text_vector)
        if norm == 0:
            return text_vector
        return text_vector / norm


    config_columns = ("city_name", "model", "reasoning_effort", "max_tokens", "temperature")
    config = {}
    for column in config_columns:
        if column not in df.columns:
            if column == "reasoning_effort":
                config[column] = "not provided"
                continue
            raise ValueError(f"{input_file.name}: Missing column: {column}")

        values = df[column].astype("string").str.strip()
        missing = values.isna() | values.eq("")
        if missing.all() and column == "reasoning_effort":
            config[column] = "not provided"
        elif missing.any():
            raise ValueError(f"{input_file.name}: Missing value in {column}")
        elif values.nunique() != 1:
            raise ValueError(f"{input_file.name}: Expected one value for {column}")
        else:
            config[column] = values.iloc[0]


    ### group descriptions by perspective
    grouped_df = (
        df.groupby("perspective")["description"]
        .agg(list)
        .reset_index()
    )

    ### develope for each description per perspective a vector representation

    #model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

    grouped_df["vectors"] = grouped_df["description"].apply(
        lambda descriptions: np.array([
            encode_description(description)
            for description in descriptions
        ])
    )

    ### mittelwert aus 25 einzelne cosine-werten 
    def cosine_similarity(vec1, vec2):
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

    mean_values = []

    for row in grouped_df.itertuples():
        if len(row.vectors) < 2:
            print(
                f"Warnung: {input_file.name}: '{row.perspective}' "
                "hat weniger als zwei Beschreibungen."
            )
            mean_values.append(np.nan)
            continue

        scores = [
            cosine_similarity(v1, v2)
            for v1, v2 in combinations(row.vectors, 2)
        ]
        mean_values.append(np.mean(scores))

    grouped_df["mean_cosine"] = mean_values


    results = []

    for row1, row2 in combinations(grouped_df.itertuples(), 2):
        scores = [
            cosine_similarity(v1, v2)
            for v1, v2 in product(row1.vectors, row2.vectors)
        ]

        results.append({
            "perspective_1": row1.perspective,
            "perspective_2": row2.perspective,
            "mean_cosine": np.mean(scores),
        })

    similarity_df = pd.DataFrame(results)

    ### headmap 16x16 for cross-perspective mean cosine similarities
    perspectives = grouped_df["perspective"].tolist()
    heatmap_df = pd.DataFrame(
        np.nan, index=perspectives, columns=perspectives
    )

    # Werte zwischen Perspektiven spiegeln
    for row in similarity_df.itertuples():
        heatmap_df.loc[row.perspective_1, row.perspective_2] = row.mean_cosine
        heatmap_df.loc[row.perspective_2, row.perspective_1] = row.mean_cosine

    # Mittelwerte innerhalb der Perspektiven auf die Diagonale
    for row in grouped_df.itertuples():
        heatmap_df.loc[row.perspective, row.perspective] = row.mean_cosine

    plt.figure(figsize=(12, 10))
    sns.heatmap(heatmap_df, annot=True, fmt=".2f", cmap="viridis")
    plt.title(
        "Cross-Perspective Mean Cosine Similarities\n"
        f"city_name: {config['city_name']} | model: {config['model']}\n"
        f"reasoning_effort: {config['reasoning_effort']} | "
        f"max_tokens: {config['max_tokens']} | temperature: {config['temperature']}"
    )
    plt.tight_layout()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        PLOT_DIR / f"{input_file.stem}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    return config, {
        row.perspective: row.vectors
        for row in grouped_df.itertuples()
    }


def create_configuration_heatmaps(configurations):
    perspectives = list(configurations[0]["vectors"])
    configuration_labels = [
        "\n".join(
            (
                f"model={item['config']['model']}",
                f"reasoning={item['config']['reasoning_effort']}",
                f"tokens={item['config']['max_tokens']}",
                f"temp={item['config']['temperature']}",
            )
        )
        for item in configurations
    ]

    for item in configurations[1:]:
        if set(item["vectors"]) != set(perspectives):
            raise ValueError(
                f"{item['input_file'].name}: Perspective set differs from "
                "the other CSV files."
            )

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for perspective in perspectives:
        heatmap_df = pd.DataFrame(
            np.nan,
            index=configuration_labels,
            columns=configuration_labels,
        )

        for i, configuration_1 in enumerate(configurations):
            vectors_1 = configuration_1["vectors"][perspective]
            if len(vectors_1) >= 2:
                within_scores = [
                    np.dot(vec1, vec2)
                    / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
                    for vec1, vec2 in combinations(vectors_1, 2)
                ]
                heatmap_df.iat[i, i] = np.mean(within_scores)
            else:
                print(
                    f"Warnung: {configuration_1['input_file'].name}: "
                    f"'{perspective}' hat weniger als zwei Beschreibungen."
                )

            for j in range(i + 1, len(configurations)):
                vectors_2 = configurations[j]["vectors"][perspective]
                scores = [
                    np.dot(vec1, vec2)
                    / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
                    for vec1, vec2 in product(vectors_1, vectors_2)
                ]
                similarity = np.mean(scores)
                heatmap_df.iat[i, j] = similarity
                heatmap_df.iat[j, i] = similarity

        plt.figure(figsize=(20, 16))
        sns.heatmap(
            heatmap_df,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            annot_kws={"size": 7},
        )
        plt.title(
            "Model-Configuration Mean Cosine Similarities\n"
            f"Perspective: {perspective}"
        )
        plt.xticks(rotation=90, fontsize=7)
        plt.yticks(fontsize=7)
        plt.tight_layout()

        safe_perspective = re.sub(
            r'[<>:"/\\|?*\x00-\x1f]', "_", perspective
        ).strip(" .")
        plt.savefig(
            PLOT_DIR / f"configuration_comparison_{safe_perspective}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()


def main():
    csv_files = sorted(INPUT_DIR.glob("*.csv"))
    if not csv_files:
        raise ValueError(f"Keine CSV-Dateien gefunden in: {INPUT_DIR}")

    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    configurations = []
    for input_file in csv_files:
        print(f"Verarbeite: {input_file.name}", flush=True)
        config, vectors = analyze_csv(input_file, model)
        configurations.append(
            {
                "input_file": input_file,
                "config": config,
                "vectors": vectors,
            }
        )

    create_configuration_heatmaps(configurations)


if __name__ == "__main__":
    main()

