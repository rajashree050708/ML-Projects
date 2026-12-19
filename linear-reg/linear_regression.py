
# Student Pass/Fail Prediction using Logistic Regression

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
    classification_report,
    ConfusionMatrixDisplay
)

print("Libraries imported successfully!")

# 1. Create Dataset
data = {
    "Hours": [1, 2, 3, 4, 5],
    "Pass": [0, 0, 0, 1, 1]
}

df = pd.DataFrame(data)

print("\nDataset:")
print(df)

# 2. Separate Features and Target
X = df[["Hours"]]
y = df["Pass"]

# 3. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 4. Train Logistic Regression Model
model = LogisticRegression()
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# 5. Model Prediction
y_pred = model.predict(X_test)

print("\nActual Values:", y_test.values)
print("Predicted Values:", y_pred)

# 6. Model Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1-Score:", f1_score(y_test, y_pred, zero_division=0))

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    labels=[0, 1],
    target_names=["Fail", "Pass"],
    zero_division=0
))

# 7. Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fail", "Pass"]
).plot(cmap="Blues")

plt.title("Student Pass/Fail Confusion Matrix")
plt.show()

# 8. Predict New Students
new_students = pd.DataFrame({
    "Hours": [3, 5, 7, 9]
})

predictions = model.predict(new_students)
probabilities = model.predict_proba(new_students)[:, 1]

new_students["Prediction"] = [
    "Pass" if p == 1 else "Fail"
    for p in predictions
]

new_students["Pass Probability"] = probabilities

print("\nNew Student Predictions:")
print(new_students.round(3))

# 9. Additional Predictions
hours = [2, 4, 6, 8, 10]

activity = pd.DataFrame({"Hours": hours})

predictions = model.predict(activity)
probabilities = model.predict_proba(activity)[:, 1]

activity["Prediction"] = [
    "Pass" if p == 1 else "Fail"
    for p in predictions
]

activity["Pass Probability"] = probabilities

print("\nStudent Activity:")
print(activity.round(3))

print("\nStudent Pass/Fail Project Completed Successfully!")
