"""Load Memotion-style data and prepare reproducible splits."""

import argparse
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from config import PROCESSED_DATA_DIR, SEED, SPLIT_RATIOS


LABEL_MAP = {
    "positive": "Positive",
    "neutral": "Neutral",
    "negative": "Negative",
    "0": "Positive",
    "1": "Neutral",
    "2": "Negative",
    "very_positive": "Positive",
    "very_negative": "Negative",
}
HINDI_WORDS = {
    "hai", "hain", "nahi", "nhi", "mera", "meri", "mera", "tum", "aap",
    "kya", "kyu", "kyun", "kaise", "bahut", "bohot", "acha", "accha",
    "bhai", "yaar", "aur", "se", "ko", "mein", "main", "hum", "sab",
}


def clean_text(text):
    """Remove URLs but keep punctuation and emoji because they can carry sentiment."""
    text = "" if pd.isna(text) else str(text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def detect_script(text):
    """Return a simple script label, not a full language identifier."""
    if re.search(r"[\u0900-\u097F]", text):
        return "Devanagari"
    if re.search(r"[A-Za-z]", text):
        return "Roman"
    return "Other"


def likely_hinglish(text):
    """Flag Roman captions containing common Hindi words."""
    if detect_script(text) != "Roman":
        return False
    words = set(re.findall(r"[a-z]+", text.lower()))
    return bool(words & HINDI_WORDS)


def _pick_column(columns, options):
    lower = {column.lower(): column for column in columns}
    for option in options:
        if option in lower:
            return lower[option]
    return None


def load_csv(csv_path, image_root=None):
    """Read a supplied CSV and normalize it to id, image_path, text, label."""
    frame = pd.read_csv(csv_path)
    image_col = _pick_column(frame.columns, ["image_path", "image", "image_name", "filename", "file", "image_url"])
    text_col = _pick_column(frame.columns, ["text", "text_corrected", "text_ocr", "ocr", "caption", "ocr_text", "title"])
    label_col = _pick_column(frame.columns, ["label", "overall_sentiment", "overall", "sentiment", "sentiment_label", "task_a"])
    id_col = _pick_column(frame.columns, ["id", "image_id", "index"])
    missing = [name for name, value in [("image", image_col), ("text", text_col), ("label", label_col)] if not value]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}. Found: {list(frame.columns)}")

    data = pd.DataFrame()
    data["id"] = frame[id_col].astype(str) if id_col else frame.index.astype(str)
    paths = frame[image_col].astype(str)
    if image_root:
        root = Path(image_root)
        if image_col.lower() == "image_url":
            paths = data["id"].map(lambda value: str(root / f"{value}.jpg"))
        else:
            paths = paths.map(lambda value: str(root / value) if not Path(value).is_absolute() else value)
    data["image_path"] = paths
    data["text"] = frame[text_col].map(clean_text)
    labels = frame[label_col].astype(str).str.strip().str.lower()
    data["label"] = labels.map(LABEL_MAP).fillna(frame[label_col].astype(str).str.strip())
    data["script"] = data["text"].map(detect_script)
    data["likely_hinglish"] = data["text"].map(likely_hinglish)
    return data


def valid_rows(data):
    """Drop rows without a known sentiment label or a readable image and report why."""
    allowed = {"Positive", "Neutral", "Negative"}
    reasons = {"unknown_label": 0, "missing_image": 0, "unreadable_image": 0}
    keep = []
    for row in data.itertuples(index=False):
        if row.label not in allowed:
            reasons["unknown_label"] += 1
            keep.append(False)
            continue
        path = Path(row.image_path)
        if not path.exists():
            reasons["missing_image"] += 1
            keep.append(False)
            continue
        try:
            with Image.open(path) as image:
                image.verify()
            keep.append(True)
        except (OSError, ValueError):
            reasons["unreadable_image"] += 1
            keep.append(False)
    return data.loc[keep].reset_index(drop=True), reasons


def make_splits(data, seed=SEED):
    """Make the requested 70/15/15 stratified split."""
    train_size, val_size, test_size = SPLIT_RATIOS
    train, rest = train_test_split(data, train_size=train_size, random_state=seed, stratify=data["label"])
    val_fraction = val_size / (val_size + test_size)
    val, test = train_test_split(rest, train_size=val_fraction, random_state=seed, stratify=rest["label"])
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def process_official_splits(train_csv, val_csv, test_csv, image_roots):
    """Normalize organiser-provided Memotion train, validation, and test splits."""
    inputs = {"train": train_csv, "val": val_csv, "test": test_csv}
    clean_splits = {}
    all_reasons = {"unknown_label": 0, "missing_image": 0, "unreadable_image": 0}
    for name, csv_path in inputs.items():
        data = load_csv(csv_path, image_roots[name])
        clean, reasons = valid_rows(data)
        clean_splits[name] = clean
        for reason, count in reasons.items():
            all_reasons[reason] += count
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in clean_splits.items():
        split.to_csv(PROCESSED_DATA_DIR / f"{name}.csv", index=False)
    combined = pd.concat(clean_splits.values(), ignore_index=True)
    write_summary(combined, clean_splits, all_reasons)
    save_data_figures(combined)
    print("Using organiser-provided train, validation, and test splits.")
    for name, split in clean_splits.items():
        print(f"{name}: {len(split)} rows")
    return clean_splits


def write_summary(data, splits, reasons):
    """Save factual data statistics for the report."""
    lines = ["# Data summary", "", "## Class counts", "", "| Label | Count |", "| --- | ---: |"]
    for label, count in data["label"].value_counts().sort_index().items():
        lines.append(f"| {label} | {count} |")
    lines += ["", "## Splits", "", "| Split | Rows |", "| --- | ---: |"]
    for name, split in splits.items():
        lines.append(f"| {name} | {len(split)} |")
    lines += ["", "## Language heuristic", "", "| Field | Count |", "| --- | ---: |"]
    for name, count in data["script"].value_counts().items():
        lines.append(f"| {name} script | {count} |")
    lines.append(f"| Likely Hinglish in Roman script | {int(data['likely_hinglish'].sum())} |")
    lines += ["", "## Dropped rows", ""]
    for reason, count in reasons.items():
        lines.append(f"- {reason}: {count}")
    lines += ["", "This script check is a heuristic, not a language-identification model."]
    (Path("results") / "data_summary.md").write_text("\n".join(lines) + "\n")


def save_data_figures(data):
    """Save dark and light class and caption-length charts."""
    import matplotlib.pyplot as plt
    from config import FIGURES_DIR
    from src.theme import ACCENT, BACKGROUND, PANEL, TEXT, apply_dark_style

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    counts = data["label"].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)
    lengths = data["text"].str.split().str.len()
    for light in [False, True]:
        if not light: apply_dark_style()
        else: plt.rcdefaults()
        for name, values, kind in [("class_distribution", counts, "bar"), ("text_length", lengths, "hist")]:
            figure, axis = plt.subplots(figsize=(6, 4))
            if kind == "bar": axis.bar(values.index, values.values, color=ACCENT)
            else: axis.hist(values, bins=30, color=ACCENT)
            axis.set_title(name.replace("_", " ")); axis.set_ylabel("Count")
            if kind == "hist": axis.set_xlabel("Caption words")
            suffix = "light" if light else "dark"
            figure.tight_layout(); figure.savefig(FIGURES_DIR / f"{name}_{suffix}.png", dpi=180, facecolor=figure.get_facecolor()); plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Labelled CSV with image_path, text, label columns")
    parser.add_argument("--image_root", help="Optional directory joined to relative image paths")
    parser.add_argument("--limit", type=int, help="Use a fixed random subset for a smoke run")
    parser.add_argument("--official_train", help="Organiser training CSV")
    parser.add_argument("--official_val", help="Organiser validation CSV")
    parser.add_argument("--official_test", help="Organiser test CSV")
    parser.add_argument("--official_image_root", help="Folder containing trainImages, valImages, and testImages")
    args = parser.parse_args()
    if any([args.official_train, args.official_val, args.official_test, args.official_image_root]):
        if not all([args.official_train, args.official_val, args.official_test, args.official_image_root]):
            raise ValueError("All four --official_* arguments are required together.")
        root = Path(args.official_image_root)
        process_official_splits(
            args.official_train, args.official_val, args.official_test,
            {"train": root / "trainImages", "val": root / "valImages", "test": root / "testImages"},
        )
        return
    if not args.csv:
        parser.error("--csv is required unless the four --official_* arguments are supplied.")
    data = load_csv(args.csv, args.image_root)
    if args.limit:
        if args.limit < 30 or args.limit > len(data):
            raise ValueError("--limit must be at least 30 and no larger than the input rows.")
        data = data.groupby("label", group_keys=False).apply(
            lambda group: group.sample(max(1, round(args.limit * len(group) / len(data))), random_state=SEED)
        ).head(args.limit).reset_index(drop=True)
    print("Columns normalized to:", list(data.columns))
    print("Label values:", sorted(data["label"].unique()))
    clean, reasons = valid_rows(data)
    train, val, test = make_splits(clean)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, split in {"train": train, "val": val, "test": test}.items():
        split.to_csv(PROCESSED_DATA_DIR / f"{name}.csv", index=False)
    write_summary(clean, {"train": train, "val": val, "test": test}, reasons)
    save_data_figures(clean)
    print(clean["label"].value_counts())
    print("Text lengths:", clean["text"].str.split().str.len().describe().to_dict())
    print("Empty text rows:", int((clean["text"] == "").sum()))
    print("Dropped rows:", reasons)
    print(f"Saved {len(train)}, {len(val)}, {len(test)} rows to {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    main()
