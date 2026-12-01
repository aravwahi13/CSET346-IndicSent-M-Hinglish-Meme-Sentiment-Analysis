"""Measure agreement after two people label annotation/sample.csv."""

import argparse
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--csv", default="annotation/sample.csv")
    args = parser.parse_args(); frame = pd.read_csv(args.csv)
    usable = frame.dropna(subset=["label_A", "label_B"])
    if usable.empty: raise ValueError("No paired labels yet. Two team members must label the memes first.")
    print(f"Cohen's kappa: {cohen_kappa_score(usable.label_A, usable.label_B):.4f}")
    print("Agreement by class:")
    print(usable.assign(agree=usable.label_A == usable.label_B).groupby("label_A").agree.agg(["count", "mean"]))
    print("Disagreements:")
    print(usable.loc[usable.label_A != usable.label_B, ["image_path", "text", "label_A", "label_B"]].to_string(index=False))


if __name__ == "__main__": main()
