# src/classification.py

"""
This file handles the classification task.

Goal:
Predict virus type (Type_Y column).

We compare:
1. Logistic Regression (simple, interpretable)
2. Random Forest (strong non-linear model)

We evaluate using:
- Accuracy
- Cross-validation
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

from src.preprocessing import create_preprocessing_pipeline
from src.config import RANDOM_STATE, N_SPLITS, USE_PCA_FOR_LINEAR_MODELS


# ---------------------------------------------------
# 1 Logistic Regression
# ---------------------------------------------------

def run_logistic_regression(X_train, X_test, y_train, y_test):
    """
    Train Logistic Regression model and evaluate performance.
    """

    # Use PCA optionally for linear model
    preprocessing = create_preprocessing_pipeline(
        X_train,
        use_pca=USE_PCA_FOR_LINEAR_MODELS
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])

    # Cross-validation
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        scoring="accuracy"
    )

    # Train final model
    model.fit(X_train, y_train)

    # Training score (to check overfitting)
    train_score = model.score(X_train, y_train)
    print(f"Training Accuracy: {train_score:.4f}") 

    # Predict
    predictions = model.predict(X_test)

    # Evaluate
    accuracy = accuracy_score(y_test, predictions)

    print("\n----- Logistic Regression Results -----")
    print(f"Average CV Accuracy: {cv_scores.mean():.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    return {
    "model": model,
    "cv_score": cv_scores.mean(),
    "test_accuracy": accuracy
}


# ---------------------------------------------------
# 2 Random Forest Classifier
# ---------------------------------------------------

def run_random_forest_classifier(X_train, X_test, y_train, y_test):
    """
    Train Random Forest Classifier and evaluate performance.
    """

    # Random Forest does not require PCA
    preprocessing = create_preprocessing_pipeline(X_train, use_pca=False)

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    # Cross-validation
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        scoring="accuracy"
    )

    # Train final model
    model.fit(X_train, y_train)

    # Training score (to check overfitting)
    train_score = model.score(X_train, y_train)
    print(f"Training Accuracy: {train_score:.4f}")

    # Predict
    predictions = model.predict(X_test)

    # Evaluate
    accuracy = accuracy_score(y_test, predictions)

    print("\n----- Random Forest Classification Results -----")
    print(f"Average CV Accuracy: {cv_scores.mean():.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    # Get feature names after preprocessing step
    # (This ensures names match transformed data)
    feature_names = model.named_steps["preprocessing"].get_feature_names_out()

    # Get feature importance values from Random Forest
    importances = model.named_steps["classifier"].feature_importances_

    # Sort features from most important to least important
    indices = np.argsort(importances)[::-1]

    print("\nTop 10 Important Features (Classification):")

    # Print top 10 features with their importance score
    for i in indices[:10]:
        print(f"{feature_names[i]}: {importances[i]:.4f}")

    return {
    "model": model,
    "cv_score": cv_scores.mean(),
    "test_accuracy": accuracy
}