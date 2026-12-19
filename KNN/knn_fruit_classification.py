
# Fruit Classification Using KNN
# 100 Records - Apple and Orange

# Task 1 - Import Required Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from IPython.display import display
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# Task 2 - Load Dataset

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "fruit_classification_100_records (4).csv")

print("Dataset loaded successfully!")


# Task 3 - Display Dataset

print("\nFirst 5 Records:")
display(df.head())

print("\nLast 5 Records:")
display(df.tail())

print("\nRandom 5 Records:")
display(df.sample(5, random_state=42))


# Task 4 - Understand Dataset

print("\nDataset Shape:", df.shape)
print("\nColumn Names:", df.columns.tolist())

df.info()


# Task 5 - Statistical Summary

print("\nStatistical Summary:")
print(df.describe())


# Task 6 - Check Missing Values

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:", df.isnull().sum().sum())


# Task 7 - Check and Remove Duplicates

duplicate_count = df.duplicated().sum()

print("\nDuplicate Records Before Cleaning:", duplicate_count)

df = df.drop_duplicates().reset_index(drop=True)

print("Duplicate Records After Cleaning:", df.duplicated().sum())
print("Dataset Shape After Cleaning:", df.shape)


# Task 8 - Handle Missing Values

numeric_columns = df.select_dtypes(include=[np.number]).columns
categorical_columns = df.select_dtypes(include=["object"]).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

for column in categorical_columns:
    if df[column].isnull().any():
        df[column] = df[column].fillna(df[column].mode()[0])

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())


# Task 9 - Check Data Types

print("\nData Types:")
print(df.dtypes)

df["Fruit"] = df["Fruit"].astype(str).str.strip()

print("\nUpdated Data Types:")
print(df.dtypes)


# Task 10 - Explore Fruit Categories

print("\nFruit Categories:")
print(df["Fruit"].unique())

print("\nFruit Counts:")
print(df["Fruit"].value_counts())


# Task 11 - Check Values and Outliers

print("\nMinimum Weight:", df["Weight_g"].min())
print("Maximum Weight:", df["Weight_g"].max())

print("\nMinimum Size:", df["Size_cm"].min())
print("Maximum Size:", df["Size_cm"].max())

print("\nNon-positive Measurements:")
display(df[(df["Weight_g"] <= 0) | (df["Size_cm"] <= 0)])

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
sns.boxplot(y=df["Weight_g"])
plt.title("Weight Outlier Check")

plt.subplot(1, 2, 2)
sns.boxplot(y=df["Size_cm"])
plt.title("Size Outlier Check")

plt.tight_layout()
plt.show()


# Task 12 - Visualize Dataset

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Weight_g",
    y="Size_cm",
    hue="Fruit",
    s=80
)

plt.title("Fruit Weight vs Size")
plt.xlabel("Weight (g)")
plt.ylabel("Size (cm)")
plt.grid(True)
plt.show()


# Task 13 - Separate Features and Target

X = df[["Weight_g", "Size_cm"]]
y = df["Fruit"]

print("\nFeatures:")
display(X.head())

print("\nTarget:")
display(y.head())


# Task 14 - Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# Task 15 - Feature Scaling

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling Completed!")


# Task 16 - Create and Train KNN Model

knn_model = KNeighborsClassifier(n_neighbors=3)

knn_model.fit(X_train_scaled, y_train)

print("\nKNN Model Training Completed!")


# Task 17 - Predict Test Data

y_pred = knn_model.predict(X_test_scaled)

results = pd.DataFrame({
    "Actual Fruit": y_test.to_numpy(),
    "Predicted Fruit": y_pred
})

print("\nPrediction Results:")
display(results.head(10))


# Task 18 - Evaluate Model

accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Task 19 - Confusion Matrix

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Apple", "Orange"]
)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Reds",
    xticklabels=["Apple", "Orange"],
    yticklabels=["Apple", "Orange"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("KNN - Confusion Matrix")
plt.show()


# Task 20 - Predict a New Fruit

new_fruit = pd.DataFrame({
    "Weight_g": [145],
    "Size_cm": [6.7]
})

new_fruit_scaled = scaler.transform(new_fruit)

prediction = knn_model.predict(new_fruit_scaled)

print("\nNew Fruit Details:")
display(new_fruit)

print("Predicted Fruit:", prediction[0])

print("\nKNN Project Completed Successfully!")
