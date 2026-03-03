# src/visualization.py

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
import os

# Ensure output directory exists
os.makedirs("outputs/plots", exist_ok=True)

# style settings
plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update({
    "figure.figsize": (8, 5),
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "font.family": "sans-serif"
})

def plot_top_features(model, top_n=10, title="Feature Importance", filename="feature_importance.png"):

    import numpy as np
    import matplotlib.pyplot as plt

    if "regressor" in model.named_steps:
        importances = model.named_steps["regressor"].feature_importances_
    else:
        importances = model.named_steps["classifier"].feature_importances_

    feature_names = model.named_steps["preprocessing"] \
        .named_steps["preprocessor"] \
        .get_feature_names_out()

    indices = np.argsort(importances)[-top_n:]

    plt.figure()
    plt.barh(range(top_n), importances[indices], color="#2E86C1")
    plt.yticks(range(top_n), feature_names[indices])
    plt.xlabel("Importance Score")
    plt.title(title)
    plt.tight_layout()

    plt.savefig(f"outputs/plots/{filename}", dpi=300)
    plt.close()

# Model Comparison Charts
def plot_model_comparison(reg_results, clf_results):

    # Regression
    reg_models = ["Linear Regression", "Random Forest"]
    reg_scores = [
        reg_results["linear"]["test_r2"],
        reg_results["rf"]["test_r2"]
    ]

    plt.figure()
    plt.bar(reg_models, reg_scores, color=["#95A5A6", "#27AE60"])
    plt.title("Regression Model Comparison (Test R2)")
    plt.ylabel("R2 Score")
    plt.tight_layout()
    plt.savefig("outputs/plots/regression_comparison.png", dpi=300)
    plt.close()

    # Classification
    clf_models = ["Logistic Regression", "Random Forest"]
    clf_scores = [
        clf_results["logistic"]["test_accuracy"],
        clf_results["rf"]["test_accuracy"]
    ]

    plt.figure()
    plt.bar(clf_models, clf_scores, color=["#95A5A6", "#27AE60"])
    plt.title("Classification Model Comparison (Test Accuracy)")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig("outputs/plots/classification_comparison.png", dpi=300)
    plt.close()

# Confusion Matrix
def plot_confusion_matrix(model, X_test, y_test):

    disp = ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        cmap="Blues",
        values_format="d"
    )

    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("outputs/plots/confusion_matrix.png", dpi=300)
    plt.close()