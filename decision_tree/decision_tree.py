"""
Decision Tree Classifier - Diabetes Classification (Educational Demo)

This script converts the core workflow from decision_tree.ipynb into Python.
Dataset: diabetes_classification_100_records.csv
Target: Outcome (0 = No Diabetes, 1 = Diabetes)

IMPORTANT: The supplied dataset is synthetic classroom practice data only.
This model is not suitable for medical diagnosis or healthcare decisions.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

DATASET_PATH = Path(__file__).resolve().parent / "diabetes_classification_100_records.csv"
FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"


def load_dataset(path=DATASET_PATH):
    """Load the supplied CSV dataset."""
    return pd.read_csv(path)


def train_model(df):
    """Split the data and train the Decision Tree model from the notebook."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["No Diabetes", "Diabetes"],
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }

    return model, X_train, X_test, y_train, y_test, y_pred, metrics


def save_tree_plot(model, feature_names=FEATURE_COLUMNS, output_path="decision_tree_plot.png"):
    """Save a readable visualization of the trained decision tree."""
    plt.figure(figsize=(22, 12))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=["No Diabetes", "Diabetes"],
        filled=True,
        rounded=True,
        fontsize=8,
    )
    plt.title("Decision Tree Classifier - Diabetes Classification")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return output_path


def main():
    df = load_dataset()
    print("Dataset shape:", df.shape)
    print("\nFirst five records:\n", df.head())
    print("\nDataset information:")
    print(df.info())
    print("\nStatistical summary:\n", df.describe())

    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nMissing values:\n", df.isnull().sum())
    zero_check_columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    print("\nZero values in selected columns:\n", (df[zero_check_columns] == 0).sum())

    model, X_train, X_test, y_train, y_test, y_pred, metrics = train_model(df)

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))
    print("\nAccuracy:", metrics["accuracy"])
    print("Precision:", metrics["precision"])
    print("Recall:", metrics["recall"])
    print("F1-score:", metrics["f1_score"])
    print("\nClassification report:\n", metrics["classification_report"])
    print("\nConfusion matrix:\n", metrics["confusion_matrix"])

    predictions = pd.DataFrame(
        {
            "Actual": y_test,
            "Predicted": y_pred,
        },
        index=y_test.index,
    )
    print("\nActual vs Predicted:\n", predictions)

    save_tree_plot(model)
    print("\nDecision tree plot saved as decision_tree_plot.png")

    new_patient = pd.DataFrame(
        {
            "Pregnancies": [2],
            "Glucose": [125],
            "BloodPressure": [74],
            "SkinThickness": [25],
            "Insulin": [90],
            "BMI": [28.5],
            "DiabetesPedigreeFunction": [0.35],
            "Age": [35],
        }
    )
    result = int(model.predict(new_patient)[0])
    print(
        "\nEducational sample prediction:",
        "Diabetes (class 1)" if result == 1 else "No Diabetes (class 0)",
    )


if __name__ == "__main__":
    main()
