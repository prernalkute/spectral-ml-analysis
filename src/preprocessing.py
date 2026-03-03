
"""
This file handles:
1. Loading the dataset
2. Cleaning basic columns
3. Splitting data into train and test
4. Creating preprocessing pipelines

We keep this separate so main.py stays clean.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src.config import (
    DATA_PATH,
    TEST_SIZE,
    RANDOM_STATE,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    USE_PCA_FOR_LINEAR_MODELS,
    PCA_VARIANCE_RATIO
)


# ---------------------------------------------------
# 1 Load Dataset
# ---------------------------------------------------

def load_dataset():
    """
    Load dataset from CSV file.
    """
    df = pd.read_csv(DATA_PATH)
    return df


# ---------------------------------------------------
# 2 Basic Cleaning
# ---------------------------------------------------

def basic_cleaning(df):
    """
    Perform simple cleaning:
    - Remove SID column (not useful for ML)
    """
    if "SID" in df.columns:
        df = df.drop(columns=["SID"])

    return df


# ---------------------------------------------------
# 3 Split Data for Regression
# ---------------------------------------------------

def prepare_regression_data(df):
    """
    Prepare data for regression task.
    Predicting continuous viral load.
    """

    X = df.drop(columns=[REGRESSION_TARGET, CLASSIFICATION_TARGET])
    y = df[REGRESSION_TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------
# 4 Split Data for Classification
# ---------------------------------------------------

def prepare_classification_data(df):
    """
    Prepare data for classification task.
    Predicting virus type.
    """

    X = df.drop(columns=[REGRESSION_TARGET, CLASSIFICATION_TARGET])
    y = df[CLASSIFICATION_TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------
# 5 Create Preprocessing Pipeline
# ---------------------------------------------------

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def create_preprocessing_pipeline(X, use_pca=False):
    """
    Professional preprocessing pipeline:
    - Scale spectral features (I001–I512)
    - One-hot encode Matrix column
    - Optional PCA
    """

    # Spectral features start with "I"
    numerical_features = [col for col in X.columns if col.startswith("I")]

    # Matrix is categorical
    categorical_features = ["Matrix"] if "Matrix" in X.columns else []

    # Numeric pipeline
    numeric_pipeline = Pipeline([
        ("scaler", StandardScaler())
    ])

    # Categorical pipeline
    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine both
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    steps = [("preprocessor", preprocessor)]

    if use_pca:
        steps.append(("pca", PCA(n_components=0.95)))

    full_pipeline = Pipeline(steps)

    return full_pipeline