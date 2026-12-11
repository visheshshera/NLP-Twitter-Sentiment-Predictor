import streamlit as st
import joblib
import json
import re

from nltk.stem import PorterStemmer


@st.cache_resource
def load_model():
    return joblib.load("sentiment_pipeline.pkl")


@st.cache_data
def load_stopwords():
    with open("stopwords.json", "r") as file:
        return set(json.load(file))


best_model = load_model()
stop_words = load_stopwords()
stemmer = PorterStemmer()


def cleaning(text):

    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"&\w+;", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"[^a-z'\s]", " ", text)

    tokens = text.split()
    tokens = [t.replace("'", "") for t in tokens]
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [t for t in tokens if len(t) > 2 or t in {"no"}]

    tokens = [stemmer.stem(t) for t in tokens]

    return " ".join(tokens)


def predict_sentiment(text):

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if not text.strip():
        raise ValueError("Please enter a tweet.")

    clean_text = cleaning(text)

    if not clean_text.strip():
        raise ValueError("No meaningful text remaining after cleaning.")

    prediction = best_model.predict([clean_text])[0]

    return {0: "Negative", 1: "Neutral", 2: "Positive"}[prediction]


st.set_page_config(
    page_title="Twitter Sentiment Analysis", page_icon="💬", layout="centered"
)

st.title("💬 Twitter Sentiment Analysis")

st.write(
    "Enter a tweet below to predict its sentiment " "using a machine learning model."
)

tweet = st.text_area(
    "Enter your tweet:",
    placeholder="Example: I absolutely love this product!",
    height=120,
)

if st.button("Predict Sentiment", type="primary"):

    try:
        result = predict_sentiment(tweet)

        if result == "Positive":
            st.success(f"😊 Sentiment: {result}")

        elif result == "Negative":
            st.error(f"😞 Sentiment: {result}")

        else:
            st.info(f"😐 Sentiment: {result}")

    except (ValueError, TypeError) as e:
        st.warning(str(e))
