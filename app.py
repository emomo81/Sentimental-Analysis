import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(page_title="Sentiment Analysis", page_icon="💬", layout="centered")


@st.cache_data
def load_data() -> pd.DataFrame:
    rows = []
    for name in ("positive_data.json", "negative_data.json"):
        with open(DATA_DIR / name, "r", encoding="utf-8") as f:
            rows += json.load(f)
    return pd.DataFrame(rows)


@st.cache_resource
def train_nb(df: pd.DataFrame):
    # Keeps negations ("not", "no"): stopwords are not removed.
    pipe = make_pipeline(CountVectorizer(lowercase=True), MultinomialNB())
    y = (df["label"] == "positive").astype(int)
    pipe.fit(df["sentence"], y)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, df["sentence"], y, cv=cv)
    return pipe, scores.mean(), scores.std()


@st.cache_resource
def get_vader():
    return SentimentIntensityAnalyzer()


def vader_predict(text: str):
    compound = get_vader().polarity_scores(text)["compound"]
    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"
    return label, compound


def nb_predict(pipe, text: str):
    proba = pipe.predict_proba([text])[0]
    return ("positive" if proba[1] >= 0.5 else "negative"), float(proba[1])


EMOJI = {"positive": "😊", "negative": "😞", "neutral": "😐"}

df = load_data()
nb_model, nb_acc, nb_std = train_nb(df)

st.title("💬 Sentiment Analysis")
st.caption("Compare a Naive Bayes model trained on your data with the VADER lexicon.")

with st.sidebar:
    st.header("Settings")
    engine = st.radio("Model", ["VADER (recommended)", "Naive Bayes", "Compare both"])
    st.divider()
    st.metric("Training samples", len(df))
    st.metric("Naive Bayes CV accuracy", f"{nb_acc:.1%}", help=f"5-fold, std {nb_std:.1%}")
    st.caption(
        "The training set has near-duplicate sentences with opposite labels, "
        "so Naive Bayes performs near chance. VADER does not depend on it."
    )

tab_single, tab_batch = st.tabs(["Single text", "Batch (CSV)"])

with tab_single:
    examples = {
        "(write your own)": "",
        "Positive": "This is an amazing product with great quality.",
        "Negative": "I did not like the service at all, very poor.",
        "Negation": "The staff showed no interest in helping me.",
    }
    choice = st.selectbox("Try an example", list(examples))
    text = st.text_area("Text to analyze", value=examples[choice], height=120)

    if st.button("Analyze", type="primary", disabled=not text.strip()):
        if engine in ("VADER (recommended)", "Compare both"):
            label, comp = vader_predict(text)
            st.subheader(f"VADER: {EMOJI[label]} {label.title()}")
            st.progress((comp + 1) / 2, text=f"Compound score {comp:+.2f}")
        if engine in ("Naive Bayes", "Compare both"):
            label, p_pos = nb_predict(nb_model, text)
            st.subheader(f"Naive Bayes: {EMOJI[label]} {label.title()}")
            st.progress(p_pos, text=f"P(positive) = {p_pos:.2f}")

with tab_batch:
    st.write("Upload a CSV with a column named `text`.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        try:
            data = pd.read_csv(up)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            data = None
        if data is not None:
            if "text" not in data.columns:
                st.error("No `text` column found.")
            else:
                data["text"] = data["text"].fillna("").astype(str)
                vs = data["text"].apply(vader_predict)
                data["vader_label"] = [v[0] for v in vs]
                data["vader_score"] = [round(v[1], 3) for v in vs]
                data["nb_label"] = [nb_predict(nb_model, t)[0] for t in data["text"]]
                st.dataframe(data, use_container_width=True)
                st.bar_chart(data["vader_label"].value_counts())
                st.download_button(
                    "Download results",
                    data.to_csv(index=False).encode("utf-8"),
                    "sentiment_results.csv",
                    "text/csv",
                )
