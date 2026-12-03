import os
import re
import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st

import nltk
import emoji
import contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ---------------------------------------------------------------- setup
SAVE_DIR = "saved_models"
BERT_DIR = os.path.join(SAVE_DIR, "bert_sentiment_model")

st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon=None, layout="centered")

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

lemmatizer = WordNetLemmatizer()
keep_words = {"not", "no", "nor", "never"}
stop_words = set(stopwords.words("english")) - keep_words


# same preprocessing function as in the notebook (only used for RNN / LSTM)
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = contractions.fix(text)
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


# ---------------------------------------------------------------- loading (cached so it only happens once)
@st.cache_resource
def load_label_encoder():
    with open(os.path.join(SAVE_DIR, "label_encoder.pkl"), "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_keras_assets(model_file):
    # tensorflow is imported here so the app still works for BERT if only that model is available
    import tensorflow as tf  # noqa: F401
    from tensorflow.keras.models import load_model

    model = load_model(os.path.join(SAVE_DIR, model_file))
    with open(os.path.join(SAVE_DIR, "keras_tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
    with open(os.path.join(SAVE_DIR, "sequence_config.json")) as f:
        config = json.load(f)
    return model, tokenizer, config


@st.cache_resource
def load_bert_assets():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------- prediction functions
def predict_keras(text, model_file):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    model, tokenizer, config = load_keras_assets(model_file)
    clean = preprocess_text(text)
    if len(clean) == 0:
        return None, clean
    seq = tokenizer.texts_to_sequences([clean])
    padded = pad_sequences(seq, maxlen=config["max_len"],
                           padding=config.get("padding", "post"),
                           truncating=config.get("truncating", "post"))
    probs = model.predict(padded, verbose=0)[0]
    return probs, clean


def predict_bert(text):
    import torch

    model, tokenizer = load_bert_assets()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1)[0].numpy()
    return probs


# ---------------------------------------------------------------- which models are available?
available_models = {}
if os.path.exists(os.path.join(SAVE_DIR, "lstm_model.keras")):
    available_models["LSTM (BiLSTM)"] = "lstm_model.keras"
if os.path.exists(os.path.join(SAVE_DIR, "rnn_model.keras")):
    available_models["Simple RNN"] = "rnn_model.keras"
if os.path.exists(os.path.join(BERT_DIR, "config.json")):
    available_models["DistilBERT"] = "bert"

# ---------------------------------------------------------------- interface
st.title("COVID-19 Tweet Sentiment Analysis")
st.write("Type a tweet (or any text), choose a model and click **Predict** to see if it is "
         "Negative, Neutral or Positive.")

if not available_models or not os.path.exists(os.path.join(SAVE_DIR, "label_encoder.pkl")):
    st.error("I can't find the saved models. Run the notebook first so the `saved_models/` folder "
             "is created next to `app.py`.")
    st.stop()

user_text = st.text_area("Enter a tweet:", height=150,
                         placeholder="e.g. The grocery stores are so empty, I'm really worried about my family")
model_choice = st.selectbox("Choose a model:", list(available_models.keys()))
predict_clicked = st.button("Predict", type="primary")

if predict_clicked:
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        le = load_label_encoder()
        class_names = list(le.classes_)
        probs, clean_text = None, None

        with st.spinner("Predicting..."):
            if model_choice == "DistilBERT":
                probs = predict_bert(user_text)
            else:
                probs, clean_text = predict_keras(user_text, available_models[model_choice])

        if probs is None:
            st.warning("After cleaning there was nothing left in the text (maybe only links or mentions). "
                       "Try writing a real sentence.")
        else:
            pred_idx = int(np.argmax(probs))
            pred_label = class_names[pred_idx]
            confidence = float(probs[pred_idx])

            st.subheader("Result")
            if pred_label == "Positive":
                st.success(f"Predicted sentiment: {pred_label}")
            elif pred_label == "Negative":
                st.error(f"Predicted sentiment: {pred_label}")
            else:
                st.info(f"Predicted sentiment: {pred_label}")

            st.metric("Confidence", f"{confidence * 100:.2f}%")

            st.write("**Class probabilities**")
            prob_df = pd.DataFrame({"Class": class_names, "Probability": probs.astype(float)})
            st.bar_chart(prob_df.set_index("Class"))
            prob_df["Probability"] = (prob_df["Probability"] * 100).round(2).astype(str) + " %"
            st.table(prob_df)

            if clean_text is not None:
                with st.expander("Text after preprocessing (what the model actually sees)"):
                    st.write(clean_text)

st.caption(f"Model used for the dropdown: {', '.join(available_models.keys())}")
