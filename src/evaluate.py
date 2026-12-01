"""Create reproducible result tables, confusion matrices, and error examples."""

import argparse
import re
from pathlib import Path

import matplotlib

# Force a non-interactive backend so report generation works from Terminal,
# CI, and macOS environments without a GUI/font-cache configuration.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from config import CLASS_NAMES, FIGURES_DIR, RESULTS_DIR, TABLES_DIR
from src.theme import apply_dark_style


def markdown_table(frame):
    """Render a compact Markdown table without the optional tabulate package."""
    columns = list(frame.columns)
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for value in row:
            cells.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider, *rows])


def run_name(path):
    return path.stem.replace("predictions_", "")


def model_name(name):
    return re.sub(r"_seed\d+$", "", name)


def metrics(frame):
    return {
        "accuracy": accuracy_score(frame.true_label, frame.predicted_label),
        "macro_precision": precision_score(frame.true_label, frame.predicted_label, average="macro", zero_division=0),
        "macro_recall": recall_score(frame.true_label, frame.predicted_label, average="macro", zero_division=0),
        "macro_f1": f1_score(frame.true_label, frame.predicted_label, average="macro", zero_division=0),
    }


def save_confusion(frame, name, light=False):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if not light:
        apply_dark_style()
    else:
        plt.rcdefaults()
    figure, axis = plt.subplots(figsize=(5, 4))
    matrix = confusion_matrix(frame.true_label, frame.predicted_label, labels=CLASS_NAMES)
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(3), yticks=range(3), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
             xlabel="Predicted", ylabel="True", title=name.replace("_", " "))
    for row in range(3):
        for col in range(3):
            colour = "white" if matrix[row, col] > matrix.max() / 2 else "black"
            axis.text(col, row, matrix[row, col], ha="center", va="center", color=colour)
    figure.colorbar(image)
    figure.tight_layout()
    suffix = "light" if light else "dark"
    figure.savefig(FIGURES_DIR / f"confusion_{name}_{suffix}.png", dpi=180, facecolor=figure.get_facecolor())
    plt.close(figure)


def per_class_table(frame, name):
    scores = f1_score(frame.true_label, frame.predicted_label, labels=CLASS_NAMES, average=None, zero_division=0)
    return pd.DataFrame({"run": name, "label": CLASS_NAMES, "f1": scores})


def disagreement_table(runs):
    """Score each saved model where matching text and image runs disagree."""
    tables = []
    text_runs = {key: value for key, value in runs.items() if key.startswith("text_")}
    image_runs = {key: value for key, value in runs.items() if key.startswith("image_")}
    for text_key, text_frame in text_runs.items():
        seed = text_key.rsplit("_seed", 1)[-1]
        image_key = next((key for key in image_runs if key.endswith(f"_seed{seed}")), None)
        if not image_key:
            continue
        image_frame = runs[image_key].set_index("id")
        paired = text_frame.set_index("id").join(image_frame[["predicted_label"]], rsuffix="_image")
        ids = set(paired.index[paired.predicted_label != paired.predicted_label_image])
        for key, frame in runs.items():
            subset = frame[frame.id.isin(ids)]
            if len(subset):
                row = metrics(subset)
                row.update({"source_text_run": text_key, "run": key, "rows": len(subset)})
                tables.append(row)
    return pd.DataFrame(tables)


def save_error_examples(runs, limit=15):
    """Save mistakes with the original caption and image when available."""
    candidates = []
    for name, frame in runs.items():
        if {"image_path", "text"}.issubset(frame.columns):
            candidates.append(frame[frame.true_label != frame.predicted_label].assign(run=name))
    if not candidates:
        return 0
    errors = pd.concat(candidates, ignore_index=True).head(limit)
    count = 0
    for _, row in errors.iterrows():
        path = Path(row.image_path)
        if not path.exists():
            continue
        try:
            with Image.open(path) as image:
                figure, axis = plt.subplots(figsize=(6, 6))
                axis.imshow(image.convert("RGB")); axis.axis("off")
                axis.set_title(f"{row.run}\nTrue: {row.true_label} | Predicted: {row.predicted_label}\n{str(row.text)[:180]}", fontsize=9)
                figure.tight_layout()
                figure.savefig(FIGURES_DIR / f"error_{count + 1:02d}_light.png", dpi=180)
                plt.close(figure); count += 1
        except OSError:
            continue
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", default="results/predictions_*.csv")
    args = parser.parse_args()
    files = sorted(Path().glob(args.pattern))
    if not files:
        raise FileNotFoundError("No prediction CSVs found. Train models before evaluating.")
    runs = {run_name(file): pd.read_csv(file) for file in files}
    rows = []
    per_class = []
    for name, frame in runs.items():
        row = metrics(frame); row.update({"run": name, "model": model_name(name)})
        rows.append(row); per_class.append(per_class_table(frame, name))
        save_confusion(frame, name); save_confusion(frame, name, light=True)
    all_runs = pd.DataFrame(rows)
    summary = all_runs.groupby("model")[["accuracy", "macro_precision", "macro_recall", "macro_f1"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    disagreement = disagreement_table(runs)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    all_runs.to_csv(TABLES_DIR / "all_runs.csv", index=False)
    summary.to_csv(TABLES_DIR / "summary.csv", index=False)
    pd.concat(per_class, ignore_index=True).to_csv(TABLES_DIR / "per_class_f1.csv", index=False)
    disagreement.to_csv(TABLES_DIR / "disagreement_subset.csv", index=False)
    saved_errors = save_error_examples(runs)
    lines = ["# Results summary", "", "This summary is generated from saved prediction files.", "", markdown_table(summary),
             "", f"Saved error-example figures: {saved_errors}"]
    if not disagreement.empty:
        lines += ["", "## Disagreement subset", "", markdown_table(disagreement)]
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
