import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from decision_tree import (
    FEATURE_COLUMNS,
    load_dataset,
    train_model,
    save_tree_plot,
)

st.set_page_config(
    page_title="Decision Tree - Diabetes Classification",
    page_icon="🌳",
    layout="wide",
)

st.title("🌳 Decision Tree Classifier")
st.subheader("Diabetes Classification - Machine Learning Project")
st.warning(
    "Educational demonstration only: this dataset contains synthetic classroom "
    "records. Predictions are not medical advice and must not be used for diagnosis."
)

@st.cache_data
def get_data():
    return load_dataset()

@st.cache_resource
def get_trained_model(dataframe):
    return train_model(dataframe)

try:
    df = get_data()
    model, X_train, X_test, y_train, y_test, y_pred, metrics = get_trained_model(df)
except Exception as error:
    st.error(f"Unable to load the dataset or train the model: {error}")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Dataset", "Data Quality", "Model Performance", "Decision Tree", "Prediction Demo"]
)

with tab1:
    st.header("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", len(df))
    col2.metric("Total Features", len(FEATURE_COLUMNS))
    col3.metric("Target Column", "Outcome")
    st.write("The target values are 0 = No Diabetes and 1 = Diabetes.")
    st.dataframe(df.head(10), use_container_width=True)
    st.subheader("Dataset Statistics")
    st.dataframe(df.describe(), use_container_width=True)
    st.subheader("Outcome Distribution")
    counts = df["Outcome"].value_counts().sort_index()
    fig, ax = plt.subplots()
    ax.bar(["No Diabetes (0)", "Diabetes (1)"], [counts.get(0, 0), counts.get(1, 0)])
    ax.set_ylabel("Number of records")
    ax.set_title("Class Distribution")
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    st.header("Data Quality Checks")
    st.metric("Duplicate Records", int(df.duplicated().sum()))
    st.subheader("Missing Values")
    st.dataframe(df.isnull().sum().rename("Missing values"), use_container_width=True)
    zero_columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    st.subheader("Zero Values in Selected Columns")
    st.dataframe((df[zero_columns] == 0).sum().rename("Zero values"), use_container_width=True)
    st.info(
        "The notebook checks duplicates, missing values and zero values. "
        "No automatic cleaning or imputation is applied, so the supplied data "
        "and original classroom workflow are kept unchanged."
    )
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

with tab3:
    st.header("Model Performance")
    st.caption("80% training / 20% testing, stratified split, random_state=42.")
    a, p, r, f = st.columns(4)
    a.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    p.metric("Precision", f"{metrics['precision']:.2%}")
    r.metric("Recall", f"{metrics['recall']:.2%}")
    f.metric("F1-score", f"{metrics['f1_score']:.2%}")

    st.subheader("Actual vs Predicted")
    predictions = pd.DataFrame({"Actual": y_test, "Predicted": y_pred}, index=y_test.index)
    st.dataframe(predictions, use_container_width=True)

    st.subheader("Confusion Matrix")
    fig, ax = plt.subplots()
    sns.heatmap(
        metrics["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Report")
    st.code(metrics["classification_report"])

with tab4:
    st.header("Decision Tree Visualization")
    st.write("Model settings: criterion = gini, max_depth = 4, random_state = 42.")
    fig, ax = plt.subplots(figsize=(22, 12))
    from sklearn.tree import plot_tree
    plot_tree(
        model,
        feature_names=FEATURE_COLUMNS,
        class_names=["No Diabetes", "Diabetes"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Decision Tree Classifier")
    st.pyplot(fig)
    plt.close(fig)

with tab5:
    st.header("Try a Sample Prediction")
    st.caption("Enter sample values to see the model output. This is not a health assessment.")
    with st.form("prediction_form"):
        c1, c2, c3, c4 = st.columns(4)
        pregnancies = c1.number_input("Pregnancies", min_value=0, max_value=20, value=2)
        glucose = c2.number_input("Glucose", min_value=0, max_value=300, value=125)
        blood_pressure = c3.number_input("BloodPressure", min_value=0, max_value=200, value=74)
        skin_thickness = c4.number_input("SkinThickness", min_value=0, max_value=100, value=25)
        c5, c6, c7, c8 = st.columns(4)
        insulin = c5.number_input("Insulin", min_value=0, max_value=1000, value=90)
        bmi = c6.number_input("BMI", min_value=0.0, max_value=100.0, value=28.5, step=0.1)
        dpf = c7.number_input(
            "DiabetesPedigreeFunction",
            min_value=0.0,
            max_value=3.0,
            value=0.35,
            step=0.01,
        )
        age = c8.number_input("Age", min_value=1, max_value=120, value=35)
        submitted = st.form_submit_button("Predict")

    if submitted:
        sample = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age,
        }], columns=FEATURE_COLUMNS)
        prediction = int(model.predict(sample)[0])
        if prediction == 1:
            st.error("Model output: Diabetes (class 1)")
        else:
            st.success("Model output: No Diabetes (class 0)")
        st.write("This output is only a classroom model demonstration, not a medical diagnosis.")

st.divider()
st.caption("Decision Tree ML classroom project | Synthetic educational dataset")
