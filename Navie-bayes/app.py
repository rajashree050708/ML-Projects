
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

st.set_page_config(
    page_title="Product Review Sentiment Analysis",
    page_icon="💬",
    layout="wide"
)

st.title("💬 Product Review Sentiment Classification")
st.subheader("Machine Learning Application using Naive Bayes")
st.write("Predict whether a product review is Positive or Negative.")

# Load Dataset
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "product_reviews_dataset.csv")

st.success("Dataset Loaded Successfully!")

# Data Cleaning
df = df.dropna(subset=["review", "sentiment"]).copy()

df["review"] = df["review"].astype(str).str.strip()
df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()

df = df[df["review"] != ""]
df = df.drop_duplicates()

# Remove conflicting labels
conflicts = df.groupby("review")["sentiment"].nunique()
conflicting_reviews = conflicts[conflicts > 1].index
df = df[~df["review"].isin(conflicting_reviews)].copy()
df = df.reset_index(drop=True)

# Validate Dataset
if not set(df["sentiment"].unique()).issubset({"positive", "negative"}):
    st.error("Only positive and negative sentiment labels are allowed.")
    st.stop()

if df["sentiment"].nunique() != 2:
    st.error("Both positive and negative reviews are required.")
    st.stop()

if df["sentiment"].value_counts().min() < 2:
    st.error("Not enough records in each sentiment class.")
    st.stop()

df["sentiment_num"] = df["sentiment"].map({
    "negative": 0,
    "positive": 1
})

# Dataset Overview
st.divider()
st.header("📊 Dataset Overview")

positive_reviews = int((df["sentiment"] == "positive").sum())
negative_reviews = int((df["sentiment"] == "negative").sum())

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Reviews", len(df))

with col2:
    st.metric("Positive Reviews", positive_reviews)

with col3:
    st.metric("Negative Reviews", negative_reviews)

st.subheader("Dataset Preview")
st.dataframe(df[["review", "sentiment"]].head(10), use_container_width=True)

# Sentiment Distribution
st.divider()
st.header("📈 Sentiment Distribution")

fig, ax = plt.subplots()
ax.pie(
    [positive_reviews, negative_reviews],
    labels=["Positive", "Negative"],
    autopct="%1.1f%%"
)
ax.set_title("Positive vs Negative Reviews")
st.pyplot(fig)
plt.close(fig)

# Separate Features and Target
X = df["review"]
y = df["sentiment_num"]

# Train Test Split
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# TF-IDF Feature Extraction
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english"
)

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# Train Naive Bayes Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Model Prediction
y_pred = model.predict(X_test)

# Model Evaluation
st.divider()
st.header("🤖 Model Evaluation")

accuracy = accuracy_score(y_test, y_pred)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

with col2:
    st.metric("Training Reviews", len(X_train_text))

with col3:
    st.metric("Testing Reviews", len(X_test_text))

st.write("**TF-IDF Vocabulary Size:**", len(vectorizer.vocabulary_))

# Classification Report
st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Negative", "Positive"],
    output_dict=True,
    zero_division=0
)

st.dataframe(
    pd.DataFrame(report).transpose(),
    use_container_width=True
)

# Confusion Matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

fig, ax = plt.subplots()
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Positive"]
)
disp.plot(cmap="Blues", ax=ax)
ax.set_title("Naive Bayes - Confusion Matrix")
st.pyplot(fig)
plt.close(fig)

# Actual vs Predicted Results
st.subheader("Actual vs Predicted Results")

results = pd.DataFrame({
    "Actual Sentiment": y_test.map({
        0: "Negative",
        1: "Positive"
    }).to_numpy(),
    "Predicted Sentiment": pd.Series(y_pred).map({
        0: "Negative",
        1: "Positive"
    }).to_numpy()
})

st.dataframe(results.head(10), use_container_width=True)

# New Review Prediction
st.divider()
st.header("🔮 Predict a New Product Review")

my_review = st.text_area(
    "Enter your product review:",
    value="The product is easy to use and the quality is excellent"
)

if st.button("Analyze Review"):
    if my_review.strip():
        review_vector = vectorizer.transform([my_review])
        prediction = model.predict(review_vector)[0]
        probabilities = model.predict_proba(review_vector)[0]

        if prediction == 1:
            st.success("😊 Prediction: Positive Review")
        else:
            st.warning("😞 Prediction: Negative Review")

        st.write(
            f"Positive Probability: {probabilities[1] * 100:.2f}%"
        )
        st.write(
            f"Negative Probability: {probabilities[0] * 100:.2f}%"
        )
    else:
        st.error("Please enter a product review.")

# Sample Review Predictions
st.divider()
st.header("📝 Sample Review Predictions")

sample_reviews = [
    "The battery is excellent and the phone works very well",
    "The product is broken and the quality is terrible",
    "Delivery was quick and I am happy with the purchase",
    "Very slow performance and poor design"
]

sample_vectors = vectorizer.transform(sample_reviews)
sample_predictions = model.predict(sample_vectors)

sample_results = pd.DataFrame({
    "Review": sample_reviews,
    "Prediction": [
        "Positive" if pred == 1 else "Negative"
        for pred in sample_predictions
    ]
})

st.dataframe(sample_results, use_container_width=True)

st.divider()
st.caption(
    "Note: Predictions are based on the provided dataset and trained model. "
    "They are not guaranteed to reflect every review accurately."
)
