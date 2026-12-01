# IndicSent M Project Checklist

Use this checklist to track what has been completed and what must still run before final submission. Check items only after verifying the saved output.

## Setup

- [x] Project folder structure created
- [x] Python virtual environment created
- [x] Dependencies installed and pinned
- [x] PyTorch device check run
- [x] CPU fallback verified in this environment
- [x] MPS fallback configured for Apple Silicon
- [x] Dark Streamlit theme and shared chart theme added
- [x] Git ignore rules added for data, features, checkpoints, and local caches

## Dataset

- [x] Official Memotion 3 archive received
- [x] Train, validation, and test image archives extracted
- [x] Training labels unlocked and inspected
- [x] Real source fields supported: `image_url`, `ocr`, and `overall`
- [x] 7,000 labelled training memes processed
- [x] All processed training images verified readable
- [x] Fixed stratified 70/15/15 split created: 4,900 train, 1,050 validation, 1,050 test
- [x] Data summary and dark/light distribution charts generated
- [x] 200-sample smoke data pass completed
- [ ] Validation labels unlocked from the separate password-protected archive

## Models and experiments

- [x] Feature-cache code implemented for text tokens, pooled text features, image features, and 49 image regions
- [x] Text-only, image-only, concat-fusion, and cross-attention model heads implemented
- [x] Class-weighted loss and validation early stopping implemented
- [x] Predictions, checkpoints, and per-run metrics save paths implemented
- [x] 200-sample XLM-R text-only smoke model trained
- [x] Real smoke prediction file saved
- [x] XLM-R and ResNet weights downloaded locally
- [x] Full XLM-R and ResNet feature cache completed for all 7,000 labelled samples
- [x] Text-only, image-only, concat, and attention full XLM-R runs completed for seeds 0, 1, and 2
- [ ] IndicBERT comparison completed after Hugging Face access is approved
- [x] Shuffled-image attention sanity check completed on the full attention runs

## Evaluation and explainability

- [x] Macro-F1, accuracy, precision, recall, per-class F1, and confusion-matrix code implemented
- [x] Disagreement-subset and error-analysis code implemented
- [x] LIME word explanation implemented
- [x] Hand-written Grad-CAM implementation added
- [x] Real LIME explanation shown in the demo
- [x] Final mean and standard-deviation table generated from three full seeds
- [x] Final confusion matrices and error examples generated from full runs
- [ ] Six correct and six wrong explanation examples saved

## Demo and presentation

- [x] Streamlit app created in the requested dark style
- [x] App supports a real held-out test sample or an uploaded image
- [x] App shows prediction probabilities and word importance
- [x] App verified locally at `http://127.0.0.1:8501`
- [x] Presentation outline written
- [x] 90-second demo script written
- [ ] Final app screenshots captured after full model training
- [x] Final 12-slide deck populated with generated results only

## Paper and collaboration

- [x] IEEE conference LaTeX paper scaffold created
- [x] Results-to-LaTeX helper created
- [x] README, contribution template, licence, and public-release checklist created
- [x] Blind annotation sample generator and Cohen's kappa script created
- [ ] Two team members independently complete the annotation sheet
- [x] Final paper tables and figures generated from full results
- [ ] References verified by the team
- [x] Team names and contribution record added
- [ ] Fresh-clone reproducibility run completed

## Today’s presentation status

- [x] You can show the real dataset pipeline and real 200-sample smoke model.
- [x] You can demonstrate a live prediction, probabilities, and LIME explanation.
- [x] Full-dataset, three-seed XLM-R results are now available; smoke metrics remain labelled separately.
