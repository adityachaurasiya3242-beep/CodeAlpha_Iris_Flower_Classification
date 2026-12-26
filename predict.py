
# ==========================================
# IRIS FLOWER SPECIES PREDICTION
# ==========================================

import pandas as pd
import joblib
import os

# Check whether model.pkl exists

if not os.path.exists("model.pkl"):
    print("Error: model.pkl not found!")
    print("Please run train.py first.")
    exit()

# Load Saved Model

model = joblib.load("model.pkl")

print("Model Loaded Successfully!")

# Enter New Flower Measurements

new_flower = pd.DataFrame([{
    "SepalLengthCm": 5.1,
    "SepalWidthCm": 3.5,
    "PetalLengthCm": 1.4,
    "PetalWidthCm": 0.2
}])

# Predict Species

prediction = model.predict(new_flower)

# Display Result

print("\nNew Flower Details:")
print(new_flower)

print("\nPredicted Flower Species:")
print(prediction[0])

print("\nPrediction Completed Successfully!")
