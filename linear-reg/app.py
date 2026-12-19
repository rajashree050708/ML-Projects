
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Page Configuration
st.set_page_config(
    page_title="Student Pass/Fail Prediction",
    page_icon="🎓",
    layout="wide"
)

# Title
st.title("🎓 Student Pass/Fail Prediction")
st.subheader("Machine Learning Application using Logistic Regression")

st.write(
    "Predict whether a student will Pass or Fail "
    "based on study hours."
)

st.divider()

# 1. Create Dataset (Original Dataset)
data = {
    "Hours": [1, 2, 3, 4, 5],
    "Pass": [0, 0, 0, 1, 1]
}

df = pd.DataFrame(data)

# 2. Separate Features and Target
X = df[["Hours"]]
y = df["Pass"]

# 3. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

# 4. Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# 5. Model Evaluation
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

# Dataset Overview
st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Students", len(df))
col2.metric("Pass Records", int(df["Pass"].sum()))
col3.metric("Fail Records", int((df["Pass"] == 0).sum()))

st.subheader("Dataset Preview")

display_df = df.copy()
display_df["Result"] = display_df["Pass"].map({
    0: "Fail",
    1: "Pass"
})

st.dataframe(display_df, use_container_width=True)

# Model Performance
st.divider()
st.header("📈 Model Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
c2.metric("Precision", f"{precision:.2f}")
c3.metric("Recall", f"{recall:.2f}")
c4.metric("F1 Score", f"{f1:.2f}")

# Confusion Matrix
st.subheader("Confusion Matrix")

fig, ax = plt.subplots()

ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ),
    display_labels=["Fail", "Pass"]
).plot(ax=ax, cmap="Blues", colorbar=False)

st.pyplot(fig)
plt.close(fig)

# Student Prediction
st.divider()
st.header("🔍 Predict Student Result")

st.write("Enter the number of study hours to predict the result.")

hours = st.number_input(
    "Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=4.0,
    step=0.5
)

if st.button("Predict Result", type="primary"):

    student = pd.DataFrame({
        "Hours": [hours]
    })

    prediction = model.predict(student)[0]
    probability = model.predict_proba(student)[0][1]

    if prediction == 1:
        st.success("🎉 Prediction: PASS")
    else:
        st.error("Prediction: FAIL")

    st.metric(
        "Pass Probability",
        f"{probability * 100:.2f}%"
    )

# Sample Predictions
st.divider()
st.header("📋 Sample Student Predictions")

sample_hours = [2, 4, 6, 8, 10]

sample_df = pd.DataFrame({
    "Hours": sample_hours
})

sample_predictions = model.predict(sample_df)
sample_probabilities = model.predict_proba(sample_df)[:, 1]

sample_df["Prediction"] = [
    "Pass" if p == 1 else "Fail"
    for p in sample_predictions
]

sample_df["Pass Probability"] = [
    f"{p * 100:.2f}%"
    for p in sample_probabilities
]

st.dataframe(sample_df, use_container_width=True)

st.caption(
    "Note: This project uses only 5 sample records. "
    "Its accuracy is not a reliable measure of real-world student performance."
)

st.success("Student Pass/Fail Prediction App is Ready!")
