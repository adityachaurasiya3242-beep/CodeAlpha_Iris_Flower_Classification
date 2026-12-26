# Iris Flower Species Classification

## Project Overview

The Iris Flower Classification project is a machine learning project that predicts the species of an Iris flower based on its physical measurements.

The model classifies flowers into three species:

- Setosa
- Versicolor
- Virginica

This project uses Python and Scikit-learn to train a machine learning model and evaluate its performance.

## Objectives

- Use Iris flower measurements as input data.
- Train a machine learning model to classify flower species.
- Use Python libraries such as Pandas and Scikit-learn.
- Evaluate the model's accuracy and performance using test data.
- Understand basic machine learning classification concepts.

## Technologies and Libraries Used

- **Python 3.12** – Programming language
- **Pandas** – Data loading and data manipulation
- **Scikit-learn** – Model training, prediction, and evaluation
- **Matplotlib** – Data visualization (if used)
- **Seaborn** – Confusion matrix visualization (if used)

## Dataset Information

The project uses the Iris dataset, which contains 150 flower records.

The dataset contains the following columns:

| Column | Description |
|---|---|
| Id | Record identifier |
| SepalLengthCm | Sepal length in centimeters |
| SepalWidthCm | Sepal width in centimeters |
| PetalLengthCm | Petal length in centimeters |
| PetalWidthCm | Petal width in centimeters |
| Species | Iris flower species |

The four measurement columns are used as input features. The `Species` column is the target variable.

## Machine Learning Algorithm

This project uses **Logistic Regression**, a supervised machine learning classification algorithm.

A StandardScaler is used to scale the input features before classification. Both steps are combined using a Scikit-learn Pipeline.

## Project Workflow

1. Import the required Python libraries.
2. Load the Iris dataset using Pandas.
3. Explore and inspect the dataset.
4. Separate input features and target labels.
5. Split the dataset into training and testing data.
6. Create a machine learning pipeline using StandardScaler and Logistic Regression.
7. Train the model using training data.
8. Predict flower species using testing data.
9. Evaluate model performance using accuracy, classification report, and confusion matrix.
10. Predict the species of a new flower.

## Dataset Splitting

The dataset is divided into:

- Training data: 80% (120 records)
- Testing data: 20% (30 records)

The model learns from the training data and is evaluated using the testing data.

## Model Performance

The trained Logistic Regression model achieved the following result:

**Model Accuracy: 93.33%**

### Classification Report

| Species | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Setosa | 1.00 | 1.00 | 1.00 |
| Versicolor | 0.90 | 0.90 | 0.90 |
| Virginica | 0.90 | 0.90 | 0.90 |

### Confusion Matrix

```text
[[10  0  0]
 [ 0  9  1]
 [ 0  1  9]]
```

The model correctly classified 28 out of 30 test samples.

## New Flower Prediction

The project also tests the model with new flower measurements.

Example input:

- Sepal Length: 5.1 cm
- Sepal Width: 3.5 cm
- Petal Length: 1.4 cm
- Petal Width: 0.2 cm

**Predicted Species: Setosa**

## Project Structure

```text
Iris_Flower_Classification/
│
├── Iris.csv
├── Iris_Flower_Classification.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Install Python

Install Python 3.12 on your computer.

### 2. Open the project folder

Open the project folder in Visual Studio Code.

### 3. Install required libraries

Open the VS Code terminal and run:

```bash
py -3.12 -m pip install pandas scikit-learn
```

If your code uses Matplotlib and Seaborn, install them too:

```bash
py -3.12 -m pip install matplotlib seaborn
```

### 4. Run the project

Execute the following command in the terminal:

```bash
py -3.12 Iris_Flower_Classification.py
```

The program will load the dataset, train the model, make predictions, and display its evaluation results.

## Conclusion

The Iris Flower Classification project successfully demonstrates how machine learning can be used to classify flower species based on measurements.

Using Logistic Regression and Scikit-learn, the model achieved **93.33% accuracy** on the test dataset.

This project provides practical experience with data preprocessing, supervised learning, model training, prediction, and model evaluation.

---

**Project:** Iris Flower Species Classification  
**Language:** Python  
**Algorithm:** Logistic Regression  
**Model Accuracy:** 93.33%