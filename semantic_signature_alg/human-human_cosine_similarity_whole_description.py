# ***************************************************************************
# human-human_cosine_similarity_whole_description.py
# ---------------------
#
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# The Python script compares the **semantic similarity of 
# human-authored texts**. It groups texts by tag and uses 
# a Sentence Transformer to create a vector for each group. 
# 
# Longer texts are split into overlapping chunks, whose vectors
# are combined.The script calculates cosine similarity between each
# pair of groups and displays the results in a heatmap. The similarity
# scores, matrix, and source metadata are also saved as CSV files.
#
# ***************************************************************************




import re
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
INPUT_DIR_HUMAN = PROJECT_DIR / "data" / "Human"
SCRATCH_DIR = PROJECT_DIR / "scratch_space"
HEATMAP_DIR = PROJECT_DIR / "results" / "semantic_signature" / "human-human"

TEXT_BATCH_SIZE = 16
CHUNK_OVERLAP_TOKENS = 50
TAG_PATTERN = re.compile(r"(?im)^[ \t]*tag\b[ \t]*:?[ \t]*(.*?)[ \t]*$")
METADATA_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:tag|source|date|link|url)\b[ \t]*:?.*(?:\r?\n|$)"
)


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
        group = sources_by_tag.setdefault(
            tag_key,
            {
                "human_source_id": f"human_{len(sources_by_tag) + 1:02d}",
                "human_source_label": tag,
                "sources": [],
            },
        )
        group["sources"].append({
            "human_source_file": path.relative_to(input_dir).as_posix(),
            "text": cleaned_text,
        })

    human_sources = []
    for group in sorted(
        sources_by_tag.values(),
        key=lambda item: item["human_source_label"].casefold(),
    ):
        sources = sorted(
            group["sources"],
            key=lambda item: item["human_source_file"].casefold(),
        )
        human_sources.append({
            "human_source_id": group["human_source_id"],
            "human_source_label": group["human_source_label"],
            "human_source_file": " | ".join(
                source["human_source_file"] for source in sources
            ),
            "human_source_count": len(sources),
            "text": "\n\n".join(source["text"] for source in sources),
        })

    if len(human_sources) < 2:
        raise ValueError("At least two human-source tags are required for pairwise comparison.")

    labels = [source["human_source_label"].casefold() for source in human_sources]
    if len(labels) != len(set(labels)):
        raise ValueError("Human sources produce duplicate labels.")

    return human_sources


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


def collect_cosine_scores(human_sources, model):
    embeddings = embed_texts(
        [source["text"] for source in human_sources],
        model,
    )

    labels = [source["human_source_label"] for source in human_sources]
    matrix = pd.DataFrame(
        1.0,
        index=labels,
        columns=labels,
    )
    pair_rows = []

    for index_1, index_2 in combinations(range(len(human_sources)), 2):
        source_1 = human_sources[index_1]
        source_2 = human_sources[index_2]
        score = float(np.dot(embeddings[index_1], embeddings[index_2]))
        matrix.iat[index_1, index_2] = score
        matrix.iat[index_2, index_1] = score
        pair_rows.append({
            "human_source_id_1": source_1["human_source_id"],
            "human_source_label_1": source_1["human_source_label"],
            "human_source_count_1": source_1["human_source_count"],
            "human_source_id_2": source_2["human_source_id"],
            "human_source_label_2": source_2["human_source_label"],
            "human_source_count_2": source_2["human_source_count"],
            "cosine_similarity": score,
        })

    return pd.DataFrame(pair_rows), matrix


def create_heatmap(matrix, output_path):
    size = max(10, len(matrix) * 0.65)
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=ax,
    )
    ax.set_title("Human-Human cosine similarity: whole description")
    ax.set_xlabel("Human-source tag")
    ax.set_ylabel("Human-source tag")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_results(human_sources, pair_rows, matrix):
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

    source_metadata = pd.DataFrame([
        {
            "human_source_id": source["human_source_id"],
            "human_source_label": source["human_source_label"],
            "human_source_file": source["human_source_file"],
            "human_source_count": source["human_source_count"],
        }
        for source in human_sources
    ])

    source_metadata.to_csv(
        SCRATCH_DIR / "human_sources.csv",
        index=False,
        sep=";",
    )
    pair_rows.to_csv(
        SCRATCH_DIR / "human_human_cosine_scores.csv",
        index=False,
        sep=";",
    )
    matrix.to_csv(
        SCRATCH_DIR / "human_human_cosine_matrix.csv",
        sep=";",
    )

    create_heatmap(
        matrix,
        HEATMAP_DIR / "human_human_full_text_cosine_heatmap.png",
    )


def main():
    human_sources = load_human_sources(INPUT_DIR_HUMAN)
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    pair_rows, matrix = collect_cosine_scores(human_sources, model)
    save_results(human_sources, pair_rows, matrix)

    print(
        f"Compared {len(human_sources)} human-source tags "
        f"in {len(pair_rows)} pairwise comparisons."
    )
    print(f"Saved the heatmap to: {HEATMAP_DIR}")
    print(f"Cosine similarity tables saved to: {SCRATCH_DIR}")


if __name__ == "__main__":
    main()
