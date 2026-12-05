
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed_features"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model():

    print("\n========== RanSMAP MODEL EVALUATION ==========\n")

    # Load testing sequences
    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")

    print("Testing data shape:", X_test.shape)
    print("Testing labels shape:", y_test.shape)

    # Load best trained model
    model_path = MODEL_DIR / "best_cnn_lstm.keras"

    model = tf.keras.models.load_model(model_path)

    print("\nBest trained model loaded successfully!")

    # Evaluate model
    test_loss, test_accuracy, test_precision, test_recall = (
        model.evaluate(
            X_test,
            y_test,
            verbose=1
        )
    )

    # Predict ransomware probabilities
    y_probability = model.predict(
        X_test,
        verbose=1
    ).ravel()

    # Convert probabilities into class predictions
    y_pred = (y_probability >= 0.5).astype(int)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    auc = roc_auc_score(
        y_test, y_probability
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    # Display results
    print("\n========== TEST RESULTS ==========")

    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Precision:     {precision:.4f}")
    print(f"Recall:        {recall:.4f}")
    print(f"F1 Score:      {f1:.4f}")
    print(f"ROC-AUC:       {auc:.4f}")

    print("\nCONFUSION MATRIX")
    print(cm)

    print("\nCLASSIFICATION REPORT")

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Benign", "Ransomware"],
        zero_division=0
    )

    print(report)

    # Save confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Benign", "Actual Ransomware"],
        columns=["Predicted Benign", "Predicted Ransomware"]
    )

    cm_df.to_csv(
        RESULTS_DIR / "confusion_matrix.csv"
    )

    # Save classification report
    with open(
        RESULTS_DIR / "classification_report.txt",
        "w"
    ) as file:
        file.write(report)

    # Save numerical metrics
    metrics = pd.DataFrame({
        "Metric": [
            "Test Loss",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        "Value": [
            test_loss,
            accuracy,
            precision,
            recall,
            f1,
            auc
        ]
    })

    metrics.to_csv(
        RESULTS_DIR / "evaluation_metrics.csv",
        index=False
    )

    print("\nEvaluation files saved successfully!")

    print("Results directory:", RESULTS_DIR)


if __name__ == "__main__":

    evaluate_model()
