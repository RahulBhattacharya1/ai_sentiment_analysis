import joblib
from pathlib import Path
import re
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "imdb_tfidf_logreg.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def normalize(text: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"[^A-Za-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

st.set_page_config(page_title="IMDb Sentiment Classifier", page_icon=None)
st.title("IMDb Sentiment Classifier (Lightweight)")
st.write("Enter a movie review and get a Positive/Negative prediction.")

model = load_model()

text = st.text_area("Review text", height=200, placeholder="Type or paste a movie review here...")
if st.button("Analyze") and text.strip():
    x = normalize(text)
    pred = model.predict([x])[0]
    proba = model.predict_proba([x])[0][1] if hasattr(model, "predict_proba") else None

    label = "Positive" if pred == 1 else "Negative"
    st.subheader(f"Prediction: {label}")
    if proba is not None:
        st.write(f"Positive probability: {proba:.2%}")
