# IndicSent-M

IndicSent-M compares text-only, image-only, and fused models for sentiment analysis of Hindi-English code-mixed memes.

This university project focuses on Hinglish as a first step toward multilingual meme analysis. A meme image and caption produce one of three labels: Positive, Neutral, or Negative, with word-level and image-level explanations.

## Current evidence

The repository includes the complete pipeline, but it does not include Memotion 3 images or labels. The public repository checked for this project provides project information and an Apache-2.0 license, not the data files required for training. No model score, figure, app screenshot, or paper result has been invented. See [PROJECT_STATUS.md](PROJECT_STATUS.md) before reporting results.

## Method

The first stage keeps encoders frozen and caches float16 features so the project fits an 8 GB Apple Silicon laptop. The experiment matrix compares:

| Input | Model |
| --- | --- |
| Caption | IndicBERT and XLM-R pooled features with a small classifier |
| Meme image | Frozen ResNet-18 features with a small classifier |
| Caption plus image | Concatenated features with an MLP |
| Caption plus image | One cross-attention layer over text tokens and 49 image regions |

Every model uses class-weighted cross-entropy, validation macro-F1 for early stopping, and seeds 0, 1, and 2. Evaluation includes mean and standard deviation, per-class F1, confusion matrices, a text-image disagreement subset, and saved error examples. The attention model also receives a shuffled-image check.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_env.py
```

The checked setup uses PyTorch 2.2.2. The code prefers MPS and falls back to CPU. It uses batch size 8, 64 caption tokens, 224 by 224 images, and zero data-loader workers.

## Run order

1. Download an authorised copy of Memotion 3 as described in [scripts/download_data.md](scripts/download_data.md), then extract its label ZIPs using the password supplied by the organisers.
2. Run the data check with the organiser-provided splits.
3. Review the printed cache estimate, then generate features.
4. Run the three-seed experiment matrix and evaluation.
5. Launch the app after at least one checkpoint exists.

```bash
python scripts/unlock_memotion.py
python -m src.data --official_train data/raw/memotion/labels/memotion3/train.csv --official_val data/raw/memotion/labels/val.csv --official_test data/raw/memotion/labels/test.csv --official_image_root data/raw/memotion/extracted
python -m src.features --text_model ai4bharat/indic-bert
python -m src.features --text_model ai4bharat/indic-bert --confirm_size
python scripts/run_experiments.py --skip_cache
streamlit run app/app.py
```

Run a 200-row smoke test before the full cache. The pipeline never loads the full image set into memory. Add `--include_xlmr_fusion` to compare both text encoders in fusion experiments. If IndicBERT remains gated on Hugging Face, use XLM-R for the complete reproducible run:

```bash
python scripts/run_experiments.py --skip_cache --text_models xlm-roberta-base --fusion_text_model xlm-roberta-base
```

## Annotation

Create a blind 100-meme sample with:

```bash
python scripts/create_annotation_sample.py
python annotation/kappa.py
```

Two team members must independently complete `label_A` and `label_B` before Cohen’s kappa has meaning. Do not show model predictions during labelling.

## Project structure

```text
src/          data, caching, models, training, evaluation, explanations, inference
app/          Streamlit demo
annotation/   blind sample and inter-annotator agreement
paper/        IEEE conference paper source and generated table helper
scripts/      environment, download, annotation, and experiment commands
results/      generated tables, figures, logs, and predictions
```

## Limitations

- Memes often depend on sarcasm, culture, and visual text that a frozen encoder may miss.
- The Devanagari and Roman script check is a simple heuristic, not language identification.
- The project starts with frozen features for memory safety. Fine-tuning remains optional and requires a separate memory check.
- Dataset terms and every cited paper need verification before public release or submission.

## Credits

This project uses the Memotion 3 task as its dataset target. Confirm the dataset terms and cite the verified dataset paper before release. Replace the placeholders in [CONTRIBUTIONS.md](CONTRIBUTIONS.md) with honest team contributions. The code carries an MIT license pending team confirmation.

Suggested repository name: `indicsent-m`.

Suggested topics: `multimodal-learning`, `hinglish`, `sentiment-analysis`, `pytorch`, `streamlit`.
