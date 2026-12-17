# ***************************************************************************
# ai-human_cosine_similarity_whole_description.py
# ---------------------
#
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# The Python script compares the semantic similarity of LLM-generated 
# descriptions and human-authored texts. Human sources are grouped 
# by tag, and a Sentence Transformer converts each text into a vector. 
# Longer texts are split into overlapping chunks, whose vectors are 
# combined into a single representation. The script calculates 
# cosine similarity between each AI description and each human-source group.
#
# It averages the scores across five AI repetitions and creates a heatmap 
# for each perspective. Combinations with fewer than five available repetitions
# are left blank. Detailed scores and summaries are saved as CSV files.
# 
# ***


import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
INPUT_DIR_HUMAN = PROJECT_DIR / "data" / "Human"
INPUT_DIR_AI = PROJECT_DIR / "data" / "LLM"
SCRATCH_DIR = PROJECT_DIR / "scratch_space"
HEATMAP_DIR = PROJECT_DIR / "results" / "semantic_signature" / "llm_human"

EXPECTED_AI_SOURCES = 18
EXPECTED_PERSPECTIVES = 16
EXPECTED_ITERATIONS = 5
TEXT_BATCH_SIZE = 16
CHUNK_OVERLAP_TOKENS = 50
REQUIRED_AI_COLUMNS = {"model", "repetition", "perspective", "description"}
CONFIGURATION_COLUMNS = ("model", "reasoning_effort", "max_tokens", "temperature")
INVALID_FILENAME_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
TAG_PATTERN = re.compile(r"(?im)^[ \t]*tag\b[ \t]*:?[ \t]*(.*?)[ \t]*$")
METADATA_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:tag|source|date|link|url)\b[ \t]*:?.*(?:\r?\n|$)"
)
MODEL_LABELS = {
    "claude-opus-4-8": "Claude Opus 4.8",
    "gemini-3.5-flash": "Gemini 3.5 Flash",
    "gpt-5.5": "GPT-5.5",
    "mistral-large-3": "Mistral Large 3",
    "sonar-reasoning-pro": "Sonar Reasoning Pro",
}


def load_human_sources(input_dir):
    text_files = sorted(Path(input_dir).rglob("*.txt"))
    if not text_files:
        raise FileNotFoundError(f"No human text files found in: {input_dir}")

    sources_by_tag = {}
    for path in text_files:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"{path.name}: The text file is empty.")
        tag_match = TAG_PATTERN.search(text)
        if tag_match is None or not tag_match.group(1).strip():
            raise ValueError(f"{path.name}: Missing or empty Tag.")

        tag = tag_match.group(1).strip()
        cleaned_text = METADATA_PATTERN.sub("", text).strip()
        if not cleaned_text:
            raise ValueError(f"{path.name}: No text content remains after metadata removal.")
        tag_key = tag.casefold()
        group = sources_by_tag.setdefault(tag_key, {"tag": tag, "sources": []})
        group["sources"].append({
            "human_source_file": path.relative_to(input_dir).as_posix(),
            "text": cleaned_text,
        })

    human_sources = []
    for group in sorted(
        sources_by_tag.values(),
        key=lambda item: item["tag"].casefold(),
    ):
        sources = sorted(
            group["sources"],
            key=lambda item: item["human_source_file"].casefold(),
        )
        human_sources.append({
            "human_source_id": f"human_{len(human_sources) + 1:02d}",
            "human_source_label": group["tag"],
            "human_source_file": " | ".join(
                source["human_source_file"] for source in sources
            ),
            "human_source_count": len(sources),
            "human_tag": group["tag"],
            "text": "\n\n".join(source["text"] for source in sources),
        })

    return human_sources


def single_configuration_value(frame, path, column, required=False):
    if column not in frame.columns:
        if required:
            raise ValueError(f"{path.name}: Missing configuration column {column}.")
        return None

    values = frame[column].dropna().astype(str).str.strip()
    values = values[values.ne("")].drop_duplicates()
    if len(values) > 1:
        raise ValueError(
            f"{path.name}: Expected one {column} value, found {len(values)}."
        )
    if values.empty:
        if required:
            raise ValueError(f"{path.name}: Missing configuration value for {column}.")
        return None
    return values.iloc[0]


def configuration_label(configuration):
    model = configuration["model"]
    label_parts = [MODEL_LABELS.get(model.casefold(), model)]

    reasoning = configuration.get("reasoning_effort")
    if reasoning:
        if reasoning.casefold() == "none":
            label_parts.append("no reasoning")
        else:
            label_parts.append(reasoning.title())

    max_tokens = configuration.get("max_tokens")
    if max_tokens:
        label_parts.append(f"{max_tokens} tokens")

    temperature = configuration.get("temperature")
    if temperature and temperature.casefold() != "default":
        label_parts.append(f"T={temperature}")

    return " · ".join(label_parts)


def load_ai_texts(input_dir):
    csv_files = sorted(Path(input_dir).glob("*.csv"))
    if len(csv_files) != EXPECTED_AI_SOURCES:
        raise ValueError(
            f"Expected {EXPECTED_AI_SOURCES} AI CSV sources in {input_dir}, "
            f"found {len(csv_files)}."
        )

    records = []
    configurations = []
    expected_perspectives = None
    for path in csv_files:
        frame = pd.read_csv(path)
        missing_columns = REQUIRED_AI_COLUMNS - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{path.name}: Missing columns: {', '.join(sorted(missing_columns))}"
            )
        if frame.empty:
            raise ValueError(f"{path.name}: The input CSV has no rows.")

        frame["perspective"] = frame["perspective"].astype("string").str.strip()
        if frame["perspective"].isna().any() or frame["perspective"].eq("").any():
            raise ValueError(f"{path.name}: Missing values in perspective.")

        perspectives = set(frame["perspective"].tolist())
        if expected_perspectives is None:
            expected_perspectives = perspectives
        elif perspectives != expected_perspectives:
            raise ValueError(
                f"{path.name}: Perspective set differs from the other AI sources."
            )

        configuration = {
            column: single_configuration_value(
                frame,
                path,
                column,
                required=column == "model",
            )
            for column in CONFIGURATION_COLUMNS
        }
        configuration["configuration_id"] = path.stem
        configuration["configuration_label"] = configuration_label(configuration)
        configurations.append(configuration)

        frame["repetition"] = pd.to_numeric(frame["repetition"], errors="raise")
        if frame["repetition"].isna().any():
            raise ValueError(f"{path.name}: Missing values in repetition.")

        seen_iterations = {}
        for row_number, row in frame.iterrows():
            iteration_value = float(row["repetition"])
            if not iteration_value.is_integer():
                raise ValueError(
                    f"{path.name}: Repetition must be an integer, "
                    f"found {row['repetition']!r}."
                )
            iteration = int(iteration_value)
            if not 1 <= iteration <= EXPECTED_ITERATIONS:
                raise ValueError(
                    f"{path.name}: Repetition must be between 1 and "
                    f"{EXPECTED_ITERATIONS}, found {iteration}."
                )

            perspective = row["perspective"]
            iterations = seen_iterations.setdefault(perspective, set())
            if iteration in iterations:
                raise ValueError(
                    f"{path.name}: Duplicate repetition {iteration} for "
                    f"perspective {perspective!r}."
                )
            iterations.add(iteration)

            description = row["description"]
            if pd.isna(description) or not str(description).strip():
                continue
            records.append({
                **configuration,
                "perspective": perspective,
                "ai_iteration": iteration,
                "description": str(description),
                "source_row": int(row_number) + 1,
            })

    if expected_perspectives is None or len(expected_perspectives) != EXPECTED_PERSPECTIVES:
        actual = len(expected_perspectives or ())
        raise ValueError(
            f"Expected {EXPECTED_PERSPECTIVES} AI perspectives, found {actual}."
        )

    labels = [config["configuration_label"].casefold() for config in configurations]
    if len(labels) != len(set(labels)):
        raise ValueError("AI source files produce duplicate model-configuration labels.")

    available_pairs = {
        (record["configuration_id"], record["perspective"]) for record in records
    }
    expected_pairs = {
        (config["configuration_id"], perspective)
        for config in configurations
        for perspective in expected_perspectives
    }
    missing_pairs = expected_pairs - available_pairs
    if missing_pairs:
        source, perspective = sorted(missing_pairs)[0]
        raise ValueError(
            f"{source}: No non-empty AI text for perspective {perspective!r}."
        )

    return (
        records,
        sorted(expected_perspectives, key=str.casefold),
        sorted(configurations, key=lambda item: item["configuration_label"].casefold()),
    )


def embed_texts(texts, model):
    tokenizer = model.tokenizer
    chunk_size = model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
    if chunk_size <= CHUNK_OVERLAP_TOKENS:
        raise ValueError(
            "The SentenceTransformer maximum sequence length must be greater "
            f"than the {CHUNK_OVERLAP_TOKENS}-token chunk overlap."
        )
    step_size = chunk_size - CHUNK_OVERLAP_TOKENS
    embeddings = []

    for batch_start in range(0, len(texts), TEXT_BATCH_SIZE):
        batch_texts = texts[batch_start:batch_start + TEXT_BATCH_SIZE]
        batch_chunks = []
        batch_weights_by_text = []
        for text in batch_texts:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            chunks = []
            weights = []
            previous_end = 0
            for start in range(0, len(token_ids), step_size):
                end = min(start + chunk_size, len(token_ids))
                chunks.append(
                    tokenizer.decode(
                        token_ids[start:end],
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=True,
                    )
                )
                weights.append(end - max(start, previous_end))
                previous_end = end
            if not chunks:
                chunks = [text]
                weights = [1]
            batch_chunks.extend(chunks)
            batch_weights_by_text.append(weights)

        chunk_embeddings = model.encode(
            batch_chunks,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        offset = 0
        for weights in batch_weights_by_text:
            chunk_count = len(weights)
            text_embedding = np.average(
                chunk_embeddings[offset:offset + chunk_count],
                axis=0,
                weights=weights,
            )
            norm = np.linalg.norm(text_embedding)
            embeddings.append(text_embedding / norm if norm else text_embedding)
            offset += chunk_count

    return embeddings


def collect_cosine_scores(human_sources, ai_records, model):
    human_embeddings = embed_texts(
        [source["text"] for source in human_sources],
        model,
    )
    ai_embeddings = embed_texts(
        [record["description"] for record in ai_records],
        model,
    )

    score_rows = []
    for record, ai_embedding in zip(ai_records, ai_embeddings, strict=True):
        for source, human_embedding in zip(
            human_sources,
            human_embeddings,
            strict=True,
        ):
            score_rows.append({
                "configuration_id": record["configuration_id"],
                "configuration_label": record["configuration_label"],
                "perspective": record["perspective"],
                "ai_iteration": record["ai_iteration"],
                "human_source_id": source["human_source_id"],
                "human_source_label": source["human_source_label"],
                "human_source_file": source["human_source_file"],
                "human_source_count": source["human_source_count"],
                "human_tag": source["human_tag"],
                "cosine_similarity": float(np.dot(ai_embedding, human_embedding)),
            })

    return pd.DataFrame(score_rows)


def create_heatmap(matrix, perspective, output_path):
    figure_width = max(15, len(matrix.columns) * 0.45)
    figure_height = max(9, len(matrix.index) * 0.5)
    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    color_map = sns.color_palette("viridis", as_cmap=True)
    color_map.set_bad("#d3d3d3")
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap=color_map,
        vmin=-1,
        vmax=1,
        mask=matrix.isna(),
        ax=ax,
        annot_kws={"fontsize": 7},
        cbar_kws={"label": "Cosine similarity"},
    )
    title = f"AI-Human Cosine similarity whole description: {perspective}"
    if matrix.isna().any().any():
        title += "\nGray cells: fewer than five AI iterations"
    ax.set_title(title)
    ax.set_xlabel("Human source (grouped by Tag)")
    ax.set_ylabel("LLM model configuration")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha="center", fontsize=7)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_results(score_rows, perspectives, configurations, human_sources):
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

    ai_configuration_ids = [item["configuration_id"] for item in configurations]
    human_source_ids = [item["human_source_id"] for item in human_sources]
    summary_keys = [
        "perspective",
        "configuration_id",
        "human_source_id",
    ]
    measured_summary = (
        score_rows.groupby(summary_keys, as_index=False, sort=True)
        .agg(
            mean_cosine_similarity=("cosine_similarity", "mean"),
            ai_iteration_count=("ai_iteration", "nunique"),
        )
    )
    expected_summary = pd.MultiIndex.from_product(
        [perspectives, ai_configuration_ids, human_source_ids],
        names=summary_keys,
    ).to_frame(index=False)
    summary = expected_summary.merge(measured_summary, on=summary_keys, how="left")
    summary["ai_iteration_count"] = (
        summary["ai_iteration_count"].fillna(0).astype(int)
    )
    summary.loc[
        summary["ai_iteration_count"] != EXPECTED_ITERATIONS,
        "mean_cosine_similarity",
    ] = float("nan")

    configuration_metadata = pd.DataFrame(configurations)[
        ["configuration_id", "configuration_label"]
    ]
    human_metadata = pd.DataFrame(human_sources)[
        [
            "human_source_id",
            "human_source_label",
            "human_source_file",
            "human_source_count",
            "human_tag",
        ]
    ]
    summary = (
        summary.merge(configuration_metadata, on="configuration_id", how="left")
        .merge(human_metadata, on="human_source_id", how="left")
    )
    summary = summary[
        [
            "perspective",
            "configuration_id",
            "configuration_label",
            "human_source_id",
            "human_source_label",
            "human_source_file",
            "human_source_count",
            "human_tag",
            "ai_iteration_count",
            "mean_cosine_similarity",
        ]
    ]

    score_rows.to_csv(
        SCRATCH_DIR / "llm_human_cosine_scores.csv",
        index=False,
        sep=";",
    )
    summary.to_csv(
        SCRATCH_DIR / "llm_human_cosine_summary.csv",
        index=False,
        sep=";",
    )
    human_metadata.to_csv(
        SCRATCH_DIR / "llm_human_sources.csv",
        index=False,
        sep=";",
    )

    incomplete = (
        summary.loc[
            summary["ai_iteration_count"] != EXPECTED_ITERATIONS,
            [
                "configuration_id",
                "configuration_label",
                "perspective",
                "ai_iteration_count",
            ],
        ]
        .drop_duplicates()
        .sort_values(["configuration_label", "perspective"])
    )
    incomplete["expected_ai_iterations"] = EXPECTED_ITERATIONS
    incomplete.to_csv(
        SCRATCH_DIR / "llm_human_incomplete_iterations.csv",
        index=False,
        sep=";",
    )
    if not incomplete.empty:
        print(
            f"Warning: {len(incomplete)} model-configuration/perspective "
            "combinations do not have five non-empty AI iterations. "
            f"Their cells are blank; see "
            f"{SCRATCH_DIR / 'llm_human_incomplete_iterations.csv'}."
        )

    configuration_labels = [
        item["configuration_label"] for item in configurations
    ]
    human_source_labels = [
        item["human_source_label"] for item in human_sources
    ]
    if len(configuration_labels) != EXPECTED_AI_SOURCES:
        raise ValueError(
            f"Expected {EXPECTED_AI_SOURCES} model configurations, "
            f"found {len(configuration_labels)}."
        )
    if len(human_source_labels) != len(set(human_source_labels)):
        raise ValueError("Human sources produce duplicate heatmap labels.")

    used_filenames = {}
    heatmap_count = 0
    for perspective in perspectives:
        filename = INVALID_FILENAME_CHARACTERS.sub("_", perspective).strip(" .")
        if not filename:
            raise ValueError(f"Invalid perspective name: {perspective!r}")
        filename_key = filename.casefold()
        if filename_key in used_filenames:
            raise ValueError(
                "Perspectives produce the same filename: "
                f"{used_filenames[filename_key]!r} and {perspective!r}"
            )
        used_filenames[filename_key] = perspective

        perspective_summary = summary[
            summary["perspective"] == perspective
        ]
        matrix = perspective_summary.pivot(
            index="configuration_label",
            columns="human_source_label",
            values="mean_cosine_similarity",
        ).reindex(
            index=configuration_labels,
            columns=human_source_labels,
        )
        expected_shape = (EXPECTED_AI_SOURCES, len(human_sources))
        if matrix.shape != expected_shape:
            raise ValueError(
                f"Incomplete whole-text results for perspective "
                f"{perspective!r}; expected a "
                f"{expected_shape[0]}x{expected_shape[1]} matrix."
            )

        create_heatmap(
            matrix,
            perspective,
            HEATMAP_DIR / f"full_text_cosine_{filename}.png",
        )
        heatmap_count += 1

    expected_heatmaps = EXPECTED_PERSPECTIVES
    if heatmap_count != expected_heatmaps:
        raise ValueError(
            f"Expected {expected_heatmaps} heatmaps, generated {heatmap_count}."
        )
    return heatmap_count


def main():
    human_sources = load_human_sources(INPUT_DIR_HUMAN)
    ai_records, perspectives, configurations = load_ai_texts(INPUT_DIR_AI)
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

    score_rows = collect_cosine_scores(human_sources, ai_records, model)
    heatmap_count = save_results(
        score_rows,
        perspectives,
        configurations,
        human_sources,
    )

    print(
        f"Compared {len(ai_records)} AI descriptions across "
        f"{len(perspectives)} perspectives and {len(human_sources)} "
        "Human source tags."
    )
    print(f"Saved {heatmap_count} heatmaps to: {HEATMAP_DIR}")
    print(f"Cosine similarity tables saved to: {SCRATCH_DIR}")


if __name__ == "__main__":
    main()
