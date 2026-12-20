from pathlib import Path
import re

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Sentiment Analysis", page_icon="💬", layout="wide")
DATA_PATH = Path(__file__).with_name("sentimentdataset.csv")


def clean_text(text):
    """Normalize text for the classifier."""
    return re.sub(r"[^a-z\s]", " ", str(text).lower()).strip()


# Convert fine-grained dataset emotions into a usable three-class task.
POSITIVE_LABELS = set("""positive joy happy happiness excited excitement contentment gratitude hopeful hope optimism inspired inspiration enthusiasm pride proud elation euphoria playful empowerment grateful compassionate compassion admiration tender affection love fulfillment satisfaction calm serenity harmony acceptance awe wonder amusement enjoyment confidence confident resilience success triumph""".split())
NEGATIVE_LABELS = set("""negative sad sadness despair lonely loneliness grief embarrassed confusion melancholy frustration frustrated regret betrayal bitterness hate disgust boredom overwhelmed resentment bitter envious envy jealous jealousy fearful fear desolation anger helplessness anxiety heartbreak devastated shame disappointed disappointment suffering sorrow sorrowful depression""".split())
NEUTRAL_LABELS = set("""neutral curiosity surprise reflection ambivalence anticipation indifferent indifference numbness""".split())
POLARITY_BY_LABEL = ({label: "Positive" for label in POSITIVE_LABELS}
                     | {label: "Negative" for label in NEGATIVE_LABELS}
                     | {label: "Neutral" for label in NEUTRAL_LABELS})

# Clear sentiment words help with short inputs that are too sparse for a
# dataset-trained model to interpret reliably (for example, "I am sad").
POSITIVE_WORDS = set("""good great excellent amazing wonderful happy happiness joy joyful love loved like enjoy enjoyed positive best beautiful fantastic awesome excited exciting delightful proud grateful hopeful calm peaceful fun win successful tasty nice better""".split())
NEGATIVE_WORDS = set("""bad terrible awful horrible sad sadness unhappy miserable depressed angry mad hate hated dislike worst annoying annoying frustrated frustrating boring bored lonely upset disappointed disappointing painful sick fail failed poor negative ugly fear scared anxious stress stressed exhausting tired worthless regret""".split())
NEUTRAL_WORDS = set("""neutral okay ordinary average fine normal usual typical indifferent unsure maybe""".split())
NEGATION_WORDS = {"not", "no", "never", "isnt", "wasnt", "dont", "doesnt", "didnt", "cant", "couldnt", "wont"}


def predict_sentiment(text, model):
    """Use clear word cues first, then the trained three-class model."""
    words = clean_text(text).split()
    scores = {"Positive": 0, "Negative": 0, "Neutral": 0}
    for index, word in enumerate(words):
        if word in NEUTRAL_WORDS:
            scores["Neutral"] += 1
            continue
        if word not in POSITIVE_WORDS and word not in NEGATIVE_WORDS:
            continue
        polarity = "Positive" if word in POSITIVE_WORDS else "Negative"
        if any(previous in NEGATION_WORDS for previous in words[max(0, index - 3):index]):
            polarity = "Negative" if polarity == "Positive" else "Positive"
        scores[polarity] += 1
    if max(scores.values()) > 0 and list(scores.values()).count(max(scores.values())) == 1:
        return max(scores, key=scores.get), "clear word cue"
    return model.predict([clean_text(text)])[0], "trained model"


@st.cache_data
def load_data(path, modified_time):
    data = pd.read_csv(path)
    required = {"Text", "Sentiment"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}")
    data = data.dropna(subset=["Text", "Sentiment"]).copy()
    data["Text"] = data["Text"].astype(str).str.strip()
    data["Sentiment"] = data["Sentiment"].astype(str).str.strip()
    data = data[(data["Text"] != "") & (data["Sentiment"] != "")]
    return data.drop_duplicates(subset=["Text", "Sentiment"]).reset_index(drop=True)


@st.cache_resource
def train_model(texts, labels):
    X = pd.Series(texts).map(clean_text)
    original_labels = pd.Series(labels).astype(str).str.strip().str.lower()
    y = original_labels.map(POLARITY_BY_LABEL)
    keep = y.notna()
    X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20_000)),
        ("classifier", MultinomialNB()),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return model, y_test, predictions, len(X_train), len(X_test), stratify is not None


st.title("💬 Social Media Sentiment Analysis")
st.write("Explore the dataset and predict its original sentiment labels from text.")

if not DATA_PATH.exists():
    st.error("Dataset not found. Put `sentimentdataset.csv` in the same folder as `app.py`.")
    st.stop()

try:
    df = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

model, y_test, y_pred, train_size, test_size, stratified = train_model(
    tuple(df["Text"]), tuple(df["Sentiment"])
)

row1, row2, row3, row4 = st.columns(4)
row1.metric("Posts", f"{len(df):,}")
row2.metric("Sentiment labels", f"{df['Sentiment'].nunique():,}")
row3.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.1%}")
row4.metric("Balanced accuracy", f"{balanced_accuracy_score(y_test, y_pred):.1%}")

st.info(
    f"Model trained on {train_size} mapped posts and evaluated on {test_size}. "
    f"{len(df) - train_size - test_size} posts with labels outside the polarity mapping were left out. "
    "Positive, Negative, and Neutral labels are used for training and prediction. Unmapped labels are excluded."
)

left, right = st.columns([1, 1])
with left:
    st.subheader("Most common dataset labels")
    counts = df["Sentiment"].value_counts().head(15).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    counts.plot(kind="barh", ax=ax, color="#377eb8")
    ax.set_xlabel("Number of posts")
    ax.set_ylabel("")
    ax.set_title("Top 15 sentiment labels")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Try a prediction")
    user_text = st.text_area("Enter a sentence", placeholder="I am having a wonderful day!", height=130)
    if st.button("Predict sentiment", type="primary"):
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            prediction, method = predict_sentiment(user_text, model)
            st.success(f"Predicted sentiment: **{prediction}**")
            st.caption(f"Prediction method: {method}")

with st.expander("View dataset"):
    st.dataframe(df, use_container_width=True, hide_index=True)

with st.expander("Model evaluation details"):
    st.caption(f"Stratified split used: {'Yes' if stratified else 'No (a mapped class has too few examples)'}")
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose().round(3)
    st.dataframe(report_df, use_container_width=True)
