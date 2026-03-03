![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-MachineLearning-orange)
![Status](https://img.shields.io/badge/Project-Complete-brightgreen)

# Spectral Machine Learning Analysis

## 📌 Project Overview

This project applies machine learning techniques to high-dimensional spectral data (512 numerical features) to:

- Predict viral load (Regression Task)
- Classify virus type (Binary Classification Task)

The objective was to compare linear and non-linear models and evaluate their predictive performance using cross-validation and structured ML pipelines.

---

## 📊 Dataset Description

- **3801 samples**
- **512 spectral features** (I001 – I512)
- Target variables:
  - `Load` → Continuous variable (Regression)
  - `Type` → Binary class (X / Y)

The dataset represents high-dimensional biological spectral measurements used for predictive modelling.

---

## 🛠 Methodology

### 1️⃣ Data Processing
- Train-test split
- Pipeline-based preprocessing
- Standardisation for linear models
- Reproducible workflow using modular structure

### 2️⃣ Models Implemented

#### Regression
- Linear Regression
- Random Forest Regressor

#### Classification
- Logistic Regression
- Random Forest Classifier

### 3️⃣ Evaluation Strategy
- 5-fold Cross-Validation
- Test set evaluation
- R² score (Regression)
- Accuracy, Precision, Recall, F1-score (Classification)

---

## 📈 Results Summary

### 🔵 Regression Results

| Model | Test R² |
|--------|----------|
| Linear Regression | 0.0348 |
| Random Forest | 0.9921 |

**Interpretation:**  
Linear regression fails to capture nonlinear relationships.  
Random Forest successfully models complex feature interactions and achieves near-perfect predictive performance.

---

### 🟢 Classification Results

| Model | Test Accuracy |
|--------|---------------|
| Logistic Regression | 0.6820 |
| Random Forest | 1.0000 |

**Interpretation:**  
Spectral features strongly separate virus types.  
Tree-based ensemble methods provide perfect classification performance.

---

## 📊 Visual Results

### Regression Model Comparison

![Regression Comparison](outputs/plots/regression_comparison.png)

---

### Classification Model Comparison

![Classification Comparison](outputs/plots/classification_comparison.png)

---

### Feature Importance (Regression)

![Regression Feature Importance](outputs/plots/regression_feature_importance.png)

---

### Feature Importance (Classification)

![Classification Feature Importance](outputs/plots/classification_feature_importance.png)

---

### Confusion Matrix

![Confusion Matrix](outputs/plots/confusion_matrix.png)

---

## 🔍 Key Insights

- High-dimensional spectral data exhibits strong nonlinear patterns.
- Tree-based ensemble models outperform linear models significantly.
- Cross-validation confirms strong generalisation performance.
- Feature importance analysis reveals dominant spectral regions contributing to predictions.

---

## ⚠️ Overfitting Consideration

Random Forest models achieved extremely high performance.

- Regression: Train R² = 0.9985, Test R² = 0.9921  
- Classification: 100% accuracy  

Close alignment between training and test performance suggests strong generalisation. However, validation on external datasets is recommended before real-world deployment.

---

## 🧱 Project Structure

spectral-ml-analysis/
│
├── data/
├── outputs/
│   └── plots/
├── src/
│   ├── preprocessing.py
│   ├── regression.py
│   ├── classification.py
│   ├── visualization.py
│
├── main.py
├── requirements.txt
└── README.md

---

## 🚀 Key Skills Demonstrated

- Scikit-learn Pipelines
- Cross-validation
- Model comparison
- Feature importance extraction
- Modular project structuring
- Reproducible ML workflow
- Clean GitHub project presentation

---

## 🔮 Future Improvements

- Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
- SHAP-based model explainability
- External dataset validation
- Model deployment via Flask / FastAPI
- CI/CD integration

---

## 👩‍💻 Author

Developed as part of MSc Machine Learning coursework, demonstrating both academic rigour and industry-standard implementation practices.