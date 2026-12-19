
# Salary Increment Prediction using Logistic Regression

# Task 1 - Import Libraries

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


# Task 2 - Load Dataset

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "Salary_Increment_Dataset.csv")

print("Salary Dataset Loaded Successfully!")


# Task 3 - Display Dataset

print("\nFirst 5 Records:")
print(df.head())

print("\nLast 5 Records:")
print(df.tail())


# Task 4 - Understand Dataset

print("\nDataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()


# Task 5 - Check Missing Values

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

numeric_columns = df.select_dtypes(include=[np.number]).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())


# Task 6 - Check Duplicate Records

print("\nDuplicate Records:", df.duplicated().sum())

df = df.drop_duplicates().reset_index(drop=True)

print("Dataset Shape After Cleaning:", df.shape)


# Task 7 - Explore Target Variable

print("\nIncrement Distribution:")
print(df["Promoted"].value_counts())

print("\n0 = No Increment")
print("1 = Increment")


# Task 8 - Visualize Increment Distribution

df["Promoted"].value_counts().sort_index().plot(
    kind="bar",
    figsize=(6, 4)
)

plt.title("Salary Increment Distribution")
plt.xlabel("Increment Status")
plt.ylabel("Number of Employees")
plt.xticks([0, 1], ["No Increment", "Increment"], rotation=0)
plt.tight_layout()
plt.show()


# Task 9 - Separate Features and Target

X = df[["Experience_Years", "Performance_Score"]]

y = df["Promoted"]

print("\nInput Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())


# Task 10 - Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# Task 11 - Create and Train Logistic Regression Model

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nLogistic Regression Model Trained Successfully!")


# Task 12 - Predict Test Data

y_pred = model.predict(X_test)

results = pd.DataFrame({
    "Actual Increment": y_test.to_numpy(),
    "Predicted Increment": y_pred
})

print("\nActual vs Predicted Results:")
print(results)


# Task 13 - Evaluate Model Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")


# Task 14 - Classification Report

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["No Increment", "Increment"],
    zero_division=0
))


# Task 15 - Confusion Matrix

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Increment", "Increment"]
)

disp.plot(cmap="Blues")

plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()
plt.show()


# Task 16 - Predict a New Employee

new_employee = pd.DataFrame({
    "Experience_Years": [5],
    "Performance_Score": [70]
})

prediction = model.predict(new_employee)

print("\nNew Employee Details:")
print(new_employee)

if prediction[0] == 1:
    print("\nPrediction: Increment")
else:
    print("\nPrediction: No Increment")


# Final Conclusion

print("\nSalary Increment Prediction Project Completed Successfully!")
