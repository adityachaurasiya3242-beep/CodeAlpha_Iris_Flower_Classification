
# ==========================================
# IRIS FLOWER CLASSIFICATION
# USING LOGISTIC REGRESSION
# ==========================================

# 1. Import Libraries

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 2. Load Dataset
# ==========================================

data = pd.read_csv("Iris.csv")

print("First Five Rows:")
print(data.head())

print("\nDataset Information:")
data.info()

print("\nDataset Shape:")
print(data.shape)

# ==========================================
# 3. Select Input Features
# ==========================================

X = data[
    [
        "SepalLengthCm",
        "SepalWidthCm",
        "PetalLengthCm",
        "PetalWidthCm"
    ]
]

# ==========================================
# 4. Select Target Variable
# ==========================================

y = data["Species"]

# Remove Iris- prefix from species names

y = y.str.replace("Iris-", "", regex=False)

print("\nInput Features:")
print(X.head())

print("\nTarget Species:")
print(y.head())

# ==========================================
# 5. Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data Size:", X_train.shape)
print("Testing Data Size:", X_test.shape)

# ==========================================
# 6. Create Machine Learning Pipeline
# ==========================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# ==========================================
# 7. Train Model
# ==========================================

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# ==========================================
# 8. Save Trained Model
# ==========================================

joblib.dump(model, "model.pkl")

print("\nModel Saved Successfully as model.pkl!")

# ==========================================
# 9. Predict Test Data
# ==========================================

y_pred = model.predict(X_test)

print("\nPredicted Species:")
print(y_pred)

print("\nActual Species:")
print(y_test.values)

# ==========================================
# 10. Calculate Model Accuracy
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# ==========================================
# 11. Classification Report
# ==========================================

print("\nClassification Report:")

print(classification_report(y_test, y_pred))

# ==========================================
# 12. Confusion Matrix
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

print("\nConfusion Matrix:")
print(cm)

# ==========================================
# 13. Visualize Confusion Matrix
# ==========================================

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")

plt.title("Iris Flower Classification - Confusion Matrix")

plt.tight_layout()
plt.show()

# ==========================================
# 14. Project Completed
# ==========================================


import os

if os.path.exists("model.pkl"):
    print("Model file exists!")
    print("File size:", os.path.getsize("model.pkl"), "bytes")
else:
    print("Model file was not created!")
    
print("\nIris Flower Classification Project Completed Successfully!")
