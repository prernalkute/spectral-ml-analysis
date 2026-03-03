# src/config.py

"""
This file contains all the basic settings for our project.

If we ever want to change:
- test size
- random seed
- target column
- PCA settings

We change it here only.
"""

# -------------------------
# General Settings
# -------------------------

RANDOM_STATE = 42        # Makes results reproducible
TEST_SIZE = 0.2          # 20% of data will be used for testing
N_SPLITS = 5             # Number of folds for cross-validation


# -------------------------
# Dataset Settings
# -------------------------

DATA_PATH = "ML_dataset.csv"   # Location of dataset file

# Target columns
REGRESSION_TARGET = "Load"     # Predict viral load (continuous)
CLASSIFICATION_TARGET = "Type"  # Predict virus type (binary)


# -------------------------
# PCA Settings
# -------------------------

USE_PCA_FOR_LINEAR_MODELS = True   # Use PCA for Logistic/SVM
PCA_VARIANCE_RATIO = 0.95          # Keep 95% of information