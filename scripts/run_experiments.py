"""Run the requested frozen-feature experiments with three fixed seeds."""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import INDIC_BERT_MODEL, NUM_SEEDS, XLMR_MODEL


def run(command):
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_cache", action="store_true")
    parser.add_argument("--include_xlmr_fusion", action="store_true")
    parser.add_argument("--text_models", nargs="+", default=[INDIC_BERT_MODEL, XLMR_MODEL],
                        help="One or more Hugging Face model IDs with cached features")
    parser.add_argument("--fusion_text_model", help="Cached model ID used by concat and attention heads")
    args = parser.parse_args()
    models = args.text_models
    fusion_model = args.fusion_text_model or models[0]
    if not args.skip_cache:
        for model in models:
            run([sys.executable, "-m", "src.features", "--text_model", model, "--confirm_size"])
    for model in models:
        for seed in NUM_SEEDS:
            run([sys.executable, "-m", "src.train", "--mode", "text", "--text_model", model, "--seed", str(seed)])
    for seed in NUM_SEEDS:
        run([sys.executable, "-m", "src.train", "--mode", "image", "--text_model", fusion_model, "--seed", str(seed)])
        for mode in ["concat", "attention"]:
            run([sys.executable, "-m", "src.train", "--mode", mode, "--text_model", fusion_model, "--seed", str(seed)])
    if args.include_xlmr_fusion and XLMR_MODEL in models and fusion_model != XLMR_MODEL:
        for seed in NUM_SEEDS:
            for mode in ["concat", "attention"]:
                run([sys.executable, "-m", "src.train", "--mode", mode, "--text_model", XLMR_MODEL, "--seed", str(seed)])
    run([sys.executable, "-m", "src.evaluate"])


if __name__ == "__main__":
    main()
