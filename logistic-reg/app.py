
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

st.set_page_config(
    page_title="Salary Increment Prediction",
    page_icon="💼",
    layout="wide"
)

st.title("💼 Salary Increment Prediction")
st.subheader("Machine Learning Application using Logistic Regression")
st.write("Predict whether an employee will receive a salary increment.")

# Load Dataset
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "Salary_Increment_Dataset.csv")

st.success("Salary Dataset Loaded Successfully!")

# Data Cleaning
df = df.copy()

numeric_columns = df.select_dtypes(include=[np.number]).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

df = df.drop_duplicates().reset_index(drop=True)

# Dataset Overview
st.divider()
st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Employees", len(df))

with col2:
    st.metric("Increment Records", int((df["Promoted"] == 1).sum()))

with col3:
    st.metric("No Increment Records", int((df["Promoted"] == 0).sum()))

st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

st.subheader("Dataset Information")
info_col1, info_col2 = st.columns(2)

with info_col1:
    st.write("**Dataset Shape:**", df.shape)

with info_col2:
    st.write("**Missing Values:**", int(df.isnull().sum().sum()))

# Increment Distribution
st.divider()
st.header("📈 Increment Distribution")

distribution = df["Promoted"].value_counts().sort_index()
distribution.index = ["No Increment" if i == 0 else "Increment" for i in distribution.index]

st.bar_chart(distribution)

# Features and Target
X = df[["Experience_Years", "Performance_Score"]]
y = df["Promoted"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Model Evaluation
st.divider()
st.header("🤖 Model Evaluation")

accuracy = accuracy_score(y_test, y_pred)

col1, col2 = st.columns(2)

with col1:
    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

with col2:
    st.metric("Training Records", len(X_train))

st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["No Increment", "Increment"],
    output_dict=True,
    zero_division=0
)

st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

# Confusion Matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

fig, ax = plt.subplots()
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Increment", "Increment"]
)
disp.plot(cmap="Blues", ax=ax)
ax.set_title("Logistic Regression - Confusion Matrix")
st.pyplot(fig)
plt.close(fig)

# New Employee Prediction
st.divider()
st.header("🔮 Predict New Employee")

experience = st.number_input(
    "Experience (Years)",
    min_value=0.0,
    max_value=50.0,
    value=5.0,
    step=1.0
)

performance = st.number_input(
    "Performance Score",
    min_value=0.0,
    max_value=100.0,
    value=70.0,
    step=1.0
)

if st.button("Predict Salary Increment"):
    new_employee = pd.DataFrame({
        "Experience_Years": [experience],
        "Performance_Score": [performance]
    })

    prediction = model.predict(new_employee)[0]
    probability = model.predict_proba(new_employee)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("🎉 Prediction: Increment")
    else:
        st.warning("Prediction: No Increment")

    st.write(f"**Estimated Increment Probability:** {probability * 100:.2f}%")

    st.dataframe(new_employee, use_container_width=True)

st.divider()
st.caption(
    "Note: Predictions depend on the supplied dataset and trained model. "
    "They are not a guarantee of an actual salary decision."
)
