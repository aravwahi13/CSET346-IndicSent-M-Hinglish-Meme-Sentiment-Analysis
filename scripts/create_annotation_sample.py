"""Create a blind random sample for team annotation."""

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SEED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_csv", default="data/processed/test.csv")
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--output", default="annotation/sample.csv")
    args = parser.parse_args()
    data = pd.read_csv(args.test_csv)
    if len(data) < args.size:
        raise ValueError(f"Requested {args.size} samples but only {len(data)} test rows exist.")
    sample = data.sample(args.size, random_state=SEED)[["image_path", "text"]].copy()
    sample["label_A"] = ""
    sample["label_B"] = ""
    sample["final_label"] = ""
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output, index=False)
    print(f"Saved {len(sample)} blind annotation rows to {output}")


if __name__ == "__main__":
    main()
