
"""
This file handles the regression task.

Goal:
Predict continuous viral load (Load column).

We compare:
1. Linear Regression (simple, interpretable)
2. Random Forest (non-linear, powerful)

We also use cross-validation for reliable results.
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.preprocessing import create_preprocessing_pipeline
from src.config import RANDOM_STATE, N_SPLITS, USE_PCA_FOR_LINEAR_MODELS


# ---------------------------------------------------
# 1 Train and Evaluate Linear Regression
# ---------------------------------------------------

def run_linear_regression(X_train, X_test, y_train, y_test):
    """
    Train Linear Regression model and evaluate performance.
    """

    # Create preprocessing (with optional PCA)
    preprocessing = create_preprocessing_pipeline(
        X_train,
        use_pca=USE_PCA_FOR_LINEAR_MODELS
    )

    # Build full pipeline (preprocessing + model)
    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", LinearRegression())
    ])

    # Cross-validation (on training set)
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=N_SPLITS,
        scoring="r2"
    )

    # Train final model
    model.fit(X_train, y_train)

    # Training score (to check overfitting)
    train_score = model.score(X_train, y_train)
    print(f"Training R2 Score: {train_score:.4f}") 

    # Predict on test set
    predictions = model.predict(X_test)

    # Evaluate
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\n----- Linear Regression Results -----")
    print(f"Average CV R2 Score: {cv_scores.mean():.4f}")
    print(f"Test R2 Score: {r2:.4f}")
    print(f"Test MSE: {mse:.4f}")

    return {
    "model": model,
    "cv_score": cv_scores.mean(),
    "test_r2": r2,
    "mse": mse
}


# ---------------------------------------------------
# 2 Train and Evaluate Random Forest
# ---------------------------------------------------

def run_random_forest(X_train, X_test, y_train, y_test):
    """
    Train Random Forest Regressor and evaluate performance.
    """

    # Random Forest does not require PCA
    preprocessing = create_preprocessing_pipeline(X_train, use_pca=False)

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
            
        ))
    ])

    # Cross-validation
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=N_SPLITS,
        scoring="r2"
    )

    # Train final model
    model.fit(X_train, y_train)

    # Training score (to check overfitting)
    train_score = model.score(X_train, y_train)
    print(f"Training R2 Score: {train_score:.4f}") 

    # Predict
    predictions = model.predict(X_test)

    # Evaluate
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\n----- Random Forest Results -----")
    print(f"Average CV R2 Score: {cv_scores.mean():.4f}")
    print(f"Test R2 Score: {r2:.4f}")
    print(f"Test MSE: {mse:.4f}")

    # Get feature names AFTER preprocessing
    feature_names = model.named_steps["preprocessing"].get_feature_names_out()

    # Get feature importances
    importances = model.named_steps["regressor"].feature_importances_

    # Sort features by importance (highest first)
    indices = np.argsort(importances)[::-1]

    print("\nTop 10 Important Features (Regression):")
    for i in indices[:10]:
        print(f"{feature_names[i]}: {importances[i]:.4f}")

    return {
    "model": model,
    "cv_score": cv_scores.mean(),
    "test_r2": r2,
    "mse": mse
}