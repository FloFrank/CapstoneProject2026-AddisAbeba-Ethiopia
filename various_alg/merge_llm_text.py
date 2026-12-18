"""Merge the LLM description CSV files into one Excel workbook."""

import re
from pathlib import Path

import pandas as pd


INPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "LLM"
OUTPUT_FILE = (
    Path(__file__).resolve().parent.parent
    / "scratch_space"
    / "LLM_descriptions.xlsx"
)
OUTPUT_COLUMNS = [
    "perspective",
    "temperature",
    "reasoning_effort",
    "repetition",
    "description",
]
REQUIRED_COLUMNS = {"model", "perspective", "repetition", "description"}
MISSING_PARAMETER = "not provided"


def _sheet_name(model: str, used_names: set[str]) -> str:
    name = re.sub(r"[\[\]:*?/\\]", "_", model).strip("'") or "model"
    name = name[:31]
    candidate = name
    suffix = 2

    while candidate.casefold() in used_names:
        suffix_text = f"_{suffix}"
        candidate = f"{name[:31 - len(suffix_text)]}{suffix_text}"
        suffix += 1

    used_names.add(candidate.casefold())
    return candidate


def merge_csv_files(
    input_dir: Path = INPUT_DIR,
    output_file: Path = OUTPUT_FILE,
) -> Path:
    """Write all CSV descriptions in input_dir to model-specific Excel sheets."""
    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    model_frames: dict[str, list[pd.DataFrame]] = {}
    for csv_file in csv_files:
        frame = pd.read_csv(csv_file)
        missing_columns = REQUIRED_COLUMNS - set(frame.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{csv_file.name}: Missing required columns: {missing}")

        for column in ("temperature", "reasoning_effort"):
            if column not in frame.columns:
                frame[column] = MISSING_PARAMETER
            else:
                frame[column] = frame[column].fillna(MISSING_PARAMETER)

        frame["model"] = frame["model"].astype("string").str.strip()
        if frame["model"].isna().any() or frame["model"].eq("").any():
            raise ValueError(f"{csv_file.name}: Missing model name in one or more rows.")

        for model, model_frame in frame.groupby("model", sort=False):
            model_frames.setdefault(str(model), []).append(
                model_frame.loc[:, OUTPUT_COLUMNS]
            )

    if not model_frames:
        raise ValueError(f"No description rows found in CSV files under {input_dir}")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    used_sheet_names: set[str] = set()
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        for model, frames in model_frames.items():
            data = pd.concat(frames, ignore_index=True)
            data.to_excel(
                writer,
                sheet_name=_sheet_name(model, used_sheet_names),
                index=False,
            )

    return output_file


if __name__ == "__main__":
    print(f"Excel-Datei gespeichert: {merge_csv_files()}")