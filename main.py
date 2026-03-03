
"""
Main controller file.

This file:
1. Loads the dataset
2. Cleans the data
3. Runs regression models
4. Runs classification models

This is the only file you run.
"""

from src.visualization import (plot_top_features, plot_confusion_matrix, plot_model_comparison)

print("Main file is running...")

from src.preprocessing import (
    load_dataset,
    basic_cleaning,
    prepare_regression_data,
    prepare_classification_data
)

from src.regression import (
    run_linear_regression,
    run_random_forest
)

from src.classification import (
    run_logistic_regression,
    run_random_forest_classifier
)


def main():

    print("\n========== Loading Dataset ==========")
    df = load_dataset()

    print("Dataset loaded successfully.")
    print(f"Shape of dataset: {df.shape}")

    print("\n========== Cleaning Data ==========")
    df = basic_cleaning(df)
    print("Basic cleaning completed.")

    # -------------------------
    # REGRESSION TASK
    # -------------------------
    print("\n========== Regression Task ==========")

    X_train_r, X_test_r, y_train_r, y_test_r = prepare_regression_data(df)

    linear_results = run_linear_regression(X_train_r, X_test_r, y_train_r, y_test_r)
    rf_results = run_random_forest(X_train_r, X_test_r, y_train_r, y_test_r)

    print("\n========== Regression Summary ==========")
    print(f"Linear Regression Test R2: {linear_results['test_r2']:.4f}")
    print(f"Random Forest Test R2: {rf_results['test_r2']:.4f}")

    # Plot feature importance for Random Forest Regression
    plot_top_features(
        rf_results["model"],
        title="Regression Feature Importance"
    )
    # -------------------------
    # CLASSIFICATION TASK
    # -------------------------
    print("\n========== Classification Task ==========")

    X_train_c, X_test_c, y_train_c, y_test_c = prepare_classification_data(df)

    log_results = run_logistic_regression(X_train_c, X_test_c, y_train_c, y_test_c)
    rf_clf_results = run_random_forest_classifier(X_train_c, X_test_c, y_train_c, y_test_c)

    print("\n========== Classification Summary ==========")
    print(f"Logistic Test Accuracy: {log_results['test_accuracy']:.4f}")
    print(f"Random Forest Test Accuracy: {rf_clf_results['test_accuracy']:.4f}")

    # Plot feature importance for Random Forest Classification
    plot_top_features(
        rf_clf_results["model"],
        title="Classification Feature Importance"
    )

    # Plot confusion matrix
    plot_confusion_matrix(
        rf_clf_results["model"],
        X_test_c,
        y_test_c
    )
    # Structured results for comparison
    reg_results = {
        "linear": linear_results,
        "rf": rf_results
    }

    clf_results = {
        "logistic": log_results,
        "rf": rf_clf_results
    }

    # Model comparison visualization
    plot_model_comparison(reg_results, clf_results)

if __name__ == "__main__":
    main()