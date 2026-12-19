
import streamlit as st
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# PAGE CONFIGURATION

st.set_page_config(
    page_title="Fruit Classification | KNN",
    page_icon="🍎",
    layout="wide"
)


# CUSTOM TITLE

st.title("🍎 Fruit Classification Using KNN")
st.subheader("Machine Learning Prediction Application")

st.write(
    "Predict whether a fruit is an Apple or Orange "
    "using its weight and size."
)

st.divider()


# LOAD DATASET

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "fruit_classification_100_records (4).csv"

df = pd.read_csv(DATA_PATH)


# DATA CLEANING

df = df.drop_duplicates().reset_index(drop=True)

df["Fruit"] = df["Fruit"].astype(str).str.strip()

for column in ["Weight_g", "Size_cm"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df[column] = df[column].fillna(df[column].median())

df = df.dropna(subset=["Fruit"])


# FEATURES AND TARGET

X = df[["Weight_g", "Size_cm"]]
y = df["Fruit"]


# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# FEATURE SCALING

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# TRAIN KNN MODEL

knn_model = KNeighborsClassifier(n_neighbors=3)

knn_model.fit(X_train_scaled, y_train)


# MODEL EVALUATION

y_pred = knn_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)


# DATASET INFORMATION

st.header("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(df))
col2.metric("Fruit Categories", df["Fruit"].nunique())
col3.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.subheader("Dataset Preview")

st.dataframe(df.head(10), use_container_width=True)

st.subheader("Fruit Distribution")

st.bar_chart(df["Fruit"].value_counts())


# MODEL INFORMATION

st.header("🤖 KNN Model Information")

col1, col2 = st.columns(2)

with col1:
    st.info("Algorithm: K-Nearest Neighbors")

with col2:
    st.info("Number of Neighbors (K): 3")

st.write("Training Records:", len(X_train))
st.write("Testing Records:", len(X_test))


# PREDICTION SECTION

st.divider()

st.header("🔍 Predict Your Fruit")

st.write("Enter the fruit measurements below.")

col1, col2 = st.columns(2)

with col1:
    weight = st.number_input(
        "Fruit Weight (grams)",
        min_value=0.01,
        value=145.0,
        step=1.0
    )

with col2:
    size = st.number_input(
        "Fruit Size (cm)",
        min_value=0.01,
        value=6.7,
        step=0.1
    )


# PREDICTION BUTTON

if st.button("🍎 Predict Fruit", use_container_width=True):

    new_fruit = pd.DataFrame({
        "Weight_g": [weight],
        "Size_cm": [size]
    })

    new_fruit_scaled = scaler.transform(new_fruit)

    prediction = knn_model.predict(new_fruit_scaled)

    st.success(f"Predicted Fruit: {prediction[0]}")

    st.write("### Input Measurements")

    st.dataframe(new_fruit, use_container_width=True)


# MODEL PERFORMANCE

st.divider()

st.header("📈 Model Performance")

st.metric("Accuracy", f"{accuracy * 100:.2f}%")

st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Apple", "Orange"]
)

cm_df = pd.DataFrame(
    cm,
    index=["Actual Apple", "Actual Orange"],
    columns=["Predicted Apple", "Predicted Orange"]
)

st.dataframe(cm_df, use_container_width=True)

st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

st.dataframe(
    pd.DataFrame(report).transpose(),
    use_container_width=True
)


# FOOTER

st.divider()

st.caption("Developed using Python, Pandas, Scikit-learn and Streamlit.")

st.caption("Machine Learning Training Project | KNN Fruit Classification")
