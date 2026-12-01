"""Streamlit interface for trained IndicSent-M checkpoints."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CHECKPOINTS_DIR
from src.inference import Predictor, overlay_heatmap
from src.theme import NEGATIVE, NEUTRAL, POSITIVE


st.set_page_config(page_title="IndicSent-M", page_icon=None, layout="wide")
st.markdown("""
<style>
html, body, [class*="css"] { font-family: -apple-system, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif; }
.result-card { background: #1C1C1E; border: 1px solid #38383A; border-radius: 12px; padding: 18px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_predictor(path):
    return Predictor(path)


def checkpoints():
    return sorted(CHECKPOINTS_DIR.glob("*.pt"))


@st.cache_data
def test_samples():
    path = Path("data/processed/test.csv")
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def bar(label, probability, colour):
    percent = round(float(probability) * 100, 1)
    st.markdown(f"{label} {percent}%", unsafe_allow_html=True)
    st.markdown(f"<div style='height:8px;background:#2C2C2E;border-radius:12px'><div style='width:{percent}%;height:8px;background:{colour};border-radius:12px'></div></div>", unsafe_allow_html=True)


st.title("IndicSent-M")
st.caption("Sentiment analysis of Hindi-English code-mixed memes")
available = checkpoints()
if not available:
    st.info("No trained checkpoints are available yet. Run the data, feature caching, and training steps first.")

left, right = st.columns([1, 1])
with left:
    samples = test_samples()
    options = ["Upload a new meme"]
    if not samples.empty:
        options += [f"Test sample {value}" for value in samples["id"].head(100)]
    source = st.selectbox("Input source", options)
    uploaded = st.file_uploader("Meme image", type=["jpg", "jpeg", "png"])
    sample_row = None
    if source != "Upload a new meme":
        sample_id = source.removeprefix("Test sample ")
        sample_row = samples.loc[samples["id"].astype(str) == sample_id].iloc[0]
    default_caption = "" if sample_row is None else str(sample_row.text)
    caption = st.text_area("Caption", value=default_caption, placeholder="Type or paste the meme caption")
    choice = st.selectbox("Trained checkpoint", available, format_func=lambda path: path.stem, disabled=not available)

with right:
    st.subheader("Prediction")
    if (uploaded or sample_row is not None) and available:
        image = Image.open(uploaded).convert("RGB") if uploaded else Image.open(sample_row.image_path).convert("RGB")
        predictor = load_predictor(str(choice))
        probabilities = predictor.predict(image, caption)
        labels = predictor.class_names
        winner = labels[int(probabilities.argmax())]
        st.markdown(f"<div class='result-card'><h2>{winner}</h2><p>Model: {choice.stem}</p></div>", unsafe_allow_html=True)
        colours = [POSITIVE, NEUTRAL, NEGATIVE]
        for label, probability, colour in zip(labels, probabilities, colours):
            bar(label, probability, colour)
        original, overlay = st.columns(2)
        with original:
            st.image(image, caption="Original", use_column_width=True)
        with overlay:
            heatmap = predictor.heatmap(image, caption)
            if heatmap is None:
                st.caption("Text-only models do not produce an image heatmap.")
            else:
                st.image(overlay_heatmap(image, heatmap), caption="Grad-CAM", use_column_width=True)
        if predictor.mode != "image" and caption.strip():
            weights, seconds = predictor.word_weights(image, caption)
            st.write("Important words")
            st.write(", ".join(f"{word} ({weight:.2f})" for word, weight in weights) or "No word weights returned")
            st.caption(f"LIME explanation time: {seconds:.1f} seconds")
    elif uploaded:
        st.image(Image.open(uploaded), caption="Input meme", use_column_width=True)
    elif sample_row is not None:
        st.image(Image.open(sample_row.image_path), caption="Test sample", use_column_width=True)

st.caption("Trained on Memotion 3. Scores are modest, sarcasm is difficult, and the script label is a heuristic.")
