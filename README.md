# IndicSent-M

**Course:** Natural Language Processing, CSET346  
**Submitted to:** Shubham Choudhary

IndicSent-M is a student project for sentiment classification of Hindi-English (Hinglish) memes. The system accepts a meme image and its caption, then predicts one of three classes: Positive, Neutral, or Negative.

## Team Members

| Name | Enrollment Number |
| --- | --- |
| Arav Wahi | S24CSEU1949 |
| Payal Kaushik | S24CSEU1669 |
| Sahil Yadav | S24CSEU1559 |
| Pavani Tyagi | S24CSEU2047 |
| Manya Choudhary | S24CSEU2272 |

## Dataset

The project uses the [Memotion 3.0 Hinglish meme dataset](https://github.com/Shreyashm16/Memotion-3.0). The dataset contains meme images, captions, and sentiment labels.

## Models Used

- XLM-R for caption-based sentiment classification
- ResNet-18 for image-based sentiment classification
- Concatenation fusion for combined text and image features
- Cross-attention fusion for text-image interaction

## Results

The models were evaluated on a held-out test split using accuracy and macro-F1.

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Text XLM-R | 39.78% | 38.47% |
| Concat fusion | 37.84% | 36.13% |
| Image ResNet-18 | 37.75% | 35.85% |
| Attention fusion | 37.14% | 35.68% |

Text XLM-R gave the strongest result in this experiment.

## Run the Project

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

## Project Structure

```text
app/        Streamlit application
src/        data processing, models, training, and evaluation
results/    metrics, predictions, and figures
scripts/    helper scripts
output/     final PPT and report PDF
```

## Submission Files

- `output/svgnlpppt.pptx`
- `output/svgnlpreport.pdf`

## References

1. Mishra et al., *Memotion 3: Dataset on Sentiment and Emotion Analysis of Codemixed Hindi-English Memes*, 2023.
2. Conneau et al., *Unsupervised Cross-lingual Representation Learning at Scale*, ACL 2020.
3. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
