# ***************************************************************************
# cross_perspective_jaccard_index_human.py
# ---------------------
#
# Date                 : December 2026
# Copyright            : (C) 2026 Florian Frank
# Email                : florian.frank@gmx.at
#
# Description:
# The Python script analyzes named entities in human-authored text sources. 
# It uses spaCy to extract entities, normalizes their names, and groups them 
# by source tag.
# 
# It then calculates Jaccard similarity between each pair of tags, 
# separately for place-related entities and all named entities. 
# The resulting similarity matrices are visualized as heatmaps, 
# while entity lists and comparison scores are saved as CSV files.
# 
# ***


import re
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import spacy


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
INPUT_DIR = PROJECT_DIR / "data" / "Human"
SCRATCH_DIR = PROJECT_DIR / "scratch_space"
HEATMAP_DIR = PROJECT_DIR / "results" / "semantic_signature" / "human"

PLACE_LABELS = {"GPE", "LOC", "FAC", "ORG"}
TAG_PATTERN = re.compile(r"(?im)^[ \t]*tag\b[ \t]*:?[ \t]*(.*?)[ \t]*$")
METADATA_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:tag|source|date|link|url)\b[ \t]*:?.*(?:\r?\n|$)"
)
NAME_MAPPING = {
    "bole airport": "international airport",
    "addis ababa bole international airport": "international airport",
    "addis ababa bole intl airport": "international airport",
    "bole international airport": "international airport",
    "djibouti st": "djibouti street",
}


def extract_tag(text, file_path):
    match = TAG_PATTERN.search(text)
    if match is None or not match.group(1).strip():
        raise ValueError(f"{file_path.name}: Missing or empty tag.")
    return match.group(1).strip()


def normalize_entity(entity):
    normalized = entity.casefold().replace("’", "'")
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = " ".join(normalized.split())
    return NAME_MAPPING.get(normalized, normalized)


def jaccard_index(set1, set2):
    union = set1 | set2
    return len(set1 & set2) / len(union) if union else 0.0


def create_heatmap(matrix, title, output_path):
    size = max(10, len(matrix) * 0.65)
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=0, vmax=1, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Human-source tag")
    ax.set_ylabel("Human-source tag")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def collect_entities(input_dir, nlp):
    input_files = sorted(input_dir.rglob("*.txt"))
    if not input_files:
        raise FileNotFoundError(f"No text files found in: {input_dir}")

    documents = []
    for file_path in input_files:
        text = file_path.read_text(encoding="utf-8")
        tag = extract_tag(text, file_path)
        documents.append((file_path, tag, METADATA_PATTERN.sub("", text)))

    groups = {}
    source_rows = []
    for (file_path, tag, text), doc in zip(
        documents, nlp.pipe(document[2] for document in documents)
    ):
        tag_key = tag.casefold()
        group = groups.setdefault(
            tag_key,
            {
                "tag": tag,
                "sources": set(),
                "place_names": set(),
                "named_entities": set(),
            },
        )
        source_file = file_path.relative_to(input_dir).as_posix()
        group["sources"].add(source_file)
        source_places = set()
        source_entities = set()

        for entity in doc.ents:
            normalized = normalize_entity(entity.text)
            if not normalized:
                continue
            source_entities.add(normalized)
            if entity.label_ in PLACE_LABELS:
                source_places.add(normalized)

        group["place_names"].update(source_places)
        group["named_entities"].update(source_entities)
        source_rows.append(
            {
                "tag": group["tag"],
                "source_file": source_file,
                "unique_place_names": len(source_places),
                "unique_named_entities": len(source_entities),
            }
        )

    return groups, source_rows


def calculate_matrices(groups):
    tag_keys = sorted(groups)
    tags = [groups[tag_key]["tag"] for tag_key in tag_keys]
    categories = {
        "place_names": "place_names",
        "named_entities": "named_entities",
    }
    matrices = {}
    pair_rows = []

    for category, group_key in categories.items():
        matrix = pd.DataFrame(1.0, index=tags, columns=tags)
        for index_1, index_2 in combinations(range(len(tag_keys)), 2):
            tag_key_1 = tag_keys[index_1]
            tag_key_2 = tag_keys[index_2]
            values_1 = groups[tag_key_1][group_key]
            values_2 = groups[tag_key_2][group_key]
            score = jaccard_index(values_1, values_2)
            matrix.iat[index_1, index_2] = score
            matrix.iat[index_2, index_1] = score
            pair_rows.append(
                {
                    "category": category,
                    "tag_1": tags[index_1],
                    "tag_2": tags[index_2],
                    "source_count_1": len(groups[tag_key_1]["sources"]),
                    "source_count_2": len(groups[tag_key_2]["sources"]),
                    "entity_count_1": len(values_1),
                    "entity_count_2": len(values_2),
                    "intersection_count": len(values_1 & values_2),
                    "union_count": len(values_1 | values_2),
                    "jaccard": score,
                }
            )
        matrices[category] = matrix

    return matrices, pair_rows


def save_results(groups, source_rows, matrices, pair_rows):
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(source_rows).to_csv(
        SCRATCH_DIR / "human_sources_by_tag.csv",
        index=False,
        sep=";",
    )
    pd.DataFrame(pair_rows).to_csv(
        SCRATCH_DIR / "human_pairwise_jaccard_scores.csv",
        index=False,
        sep=";",
    )

    entity_rows = []
    for group in groups.values():
        for category in ("place_names", "named_entities"):
            entity_rows.extend(
                {
                    "tag": group["tag"],
                    "category": category,
                    "entity": entity,
                }
                for entity in sorted(group[category])
            )
    pd.DataFrame(entity_rows).to_csv(
        SCRATCH_DIR / "human_entities_by_tag.csv",
        index=False,
        sep=";",
    )

    heatmap_info = {
        "place_names": (
            "Place-name Jaccard similarity by human-source tag",
            "human_place_names_jaccard_heatmap.png",
        ),
        "named_entities": (
            "Named-entity Jaccard similarity by human-source",
            "human_named_entities_jaccard_heatmap.png",
        ),
    }
    for category, matrix in matrices.items():
        matrix.to_csv(
            SCRATCH_DIR / f"human_{category}_jaccard_matrix.csv",
            sep=";",
        )
        title, filename = heatmap_info[category]
        create_heatmap(matrix, title, HEATMAP_DIR / filename)


def main():
    nlp = spacy.load(
        "en_core_web_lg",
        disable=["parser", "tagger", "lemmatizer"],
    )
    groups, source_rows = collect_entities(INPUT_DIR, nlp)
    matrices, pair_rows = calculate_matrices(groups)
    save_results(groups, source_rows, matrices, pair_rows)
    print(f"Processed {len(source_rows)} human sources across {len(groups)} tags.")
    print(f"CSV results saved to: {SCRATCH_DIR}")
    print(f"Heatmaps saved to: {HEATMAP_DIR}")


if __name__ == "__main__":
    main()
