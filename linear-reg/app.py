```python
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Page Configuration
st.set_page_config(
    page_title="Student Marks Prediction",
    page_icon="📈",
    layout="wide"
)

# Title
st.title("📈 Student Marks Prediction")
st.subheader("Machine Learning Application using Linear Regression")

st.write(
    "Predict student marks based on the number of study hours."
)

st.divider()

# 1. Create Dataset
data = {
    "Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Marks": [35, 40, 45, 50, 55, 60, 65, 70, 80, 90]
}

df = pd.DataFrame(data)

# 2. Separate Features and Target
X = df[["Hours"]]
y = df["Marks"]

# 3. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 4. Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Model Evaluation
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Dataset Overview
st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Students", len(df))
col2.metric("Minimum Marks", df["Marks"].min())
col3.metric("Maximum Marks", df["Marks"].max())

st.subheader("Dataset Preview")
st.dataframe(df, use_container_width=True)

# Model Performance
st.divider()
st.header("📈 Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("Mean Squared Error", f"{mse:.2f}")
c2.metric("Mean Absolute Error", f"{mae:.2f}")
c3.metric("R2 Score", f"{r2:.2f}")

# Regression Graph
st.subheader("Linear Regression Graph")

fig, ax = plt.subplots()

ax.scatter(
    df["Hours"],
    df["Marks"],
    color="blue",
    label="Actual Marks"
)

ax.plot(
    df["Hours"],
    model.predict(X),
    color="red",
    label="Regression Line"
)

ax.set_xlabel("Study Hours")
ax.set_ylabel("Student Marks")
ax.set_title("Study Hours vs Student Marks")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# Student Prediction
st.divider()
st.header("🔍 Predict Student Marks")

st.write("Enter the number of study hours to predict marks.")

hours = st.number_input(
    "Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=4.0,
    step=0.5
)

if st.button("Predict Marks", type="primary"):

    student = pd.DataFrame({
        "Hours": [hours]
    })

    prediction = model.predict(student)[0]

    st.success(f"Predicted Student Marks: {prediction:.2f}")

# Sample Predictions
st.divider()
st.header("📋 Sample Student Predictions")

sample_hours = [2, 4, 6, 8, 10]

sample_df = pd.DataFrame({
    "Hours": sample_hours
})

sample_predictions = model.predict(sample_df)

sample_df["Predicted Marks"] = [
    round(p, 2) for p in sample_predictions
]

st.dataframe(sample_df, use_container_width=True)

st.caption(
    "Note: This project uses only 10 sample records. "
    "The predictions are for demonstration purposes."
)

st.success("Student Marks Prediction App is Ready!")
```
