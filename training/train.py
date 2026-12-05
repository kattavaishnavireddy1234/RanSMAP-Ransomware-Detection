
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight


# ==========================================
# PROJECT PATH CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))


# Import project modules
from cnn_lstm_model import build_cnn_lstm_model

from model_config import (
    DATA_DIR,
    MODEL_DIR,
    RESULTS_DIR,
    BATCH_SIZE,
    EPOCHS
)


# ==========================================
# MODEL TRAINING FUNCTION
# ==========================================

def train_model():

    print("\n========== RanSMAP MODEL TRAINING ==========\n")

    # Load training sequences
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")

    print("Loaded training data:", X_train.shape)
    print("Loaded training labels:", y_train.shape)

    # Load experiment information
    train_data = pd.read_csv(
        DATA_DIR / "train_scaled.csv"
    )

    # Get experiment IDs in the same order as sequences
    experiment_ids = (
        train_data.groupby("experiment_id", sort=False)
        .size()
        .index.to_numpy()
    )

    # Each experiment must have 300 windows
    windows_per_experiment = (
        train_data.groupby("experiment_id", sort=False)
        .size()
        .to_numpy()
    )

    if not np.all(windows_per_experiment == 300):
        raise ValueError(
            "Some experiments do not contain exactly 300 windows."
        )

    # Each experiment contributes 30 sequences
    sequence_groups = np.repeat(experiment_ids, 30)

    if len(sequence_groups) != len(X_train):
        raise ValueError(
            "Experiment IDs and sequence counts do not match."
        )

    # ==========================================
    # TRAINING AND VALIDATION SPLIT
    # ==========================================

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, val_indices = next(
        splitter.split(
            X_train,
            y_train,
            groups=sequence_groups
        )
    )

    X_fit = X_train[train_indices]
    y_fit = y_train[train_indices]

    X_val = X_train[val_indices]
    y_val = y_train[val_indices]

    print("\nTRAINING DATA")
    print("Shape:", X_fit.shape)
    print("Labels:", np.unique(y_fit, return_counts=True))

    print("\nVALIDATION DATA")
    print("Shape:", X_val.shape)
    print("Labels:", np.unique(y_val, return_counts=True))

    # Verify no experiment overlap
    fit_groups = set(sequence_groups[train_indices])
    val_groups = set(sequence_groups[val_indices])

    overlap = fit_groups.intersection(val_groups)

    print("\nTraining-validation experiment overlap:", len(overlap))

    if overlap:
        raise ValueError("Experiment leakage detected!")

    # ==========================================
    # CLASS WEIGHTS
    # ==========================================

    classes = np.unique(y_fit)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_fit
    )

    class_weights = {
        int(label): float(weight)
        for label, weight in zip(classes, weights)
    }

    print("\nClass weights:", class_weights)

    # ==========================================
    # BUILD CNN-LSTM MODEL
    # ==========================================

    model = build_cnn_lstm_model()

    # ==========================================
    # CALLBACKS
    # ==========================================

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )

    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "best_cnn_lstm.keras"),
        monitor="val_loss",
        save_best_only=True
    )

    # ==========================================
    # TRAIN MODEL
    # ==========================================

    print("\n========== STARTING MODEL TRAINING ==========\n")

    history = model.fit(
        X_fit,
        y_fit,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=[
            early_stopping,
            model_checkpoint
        ],
        verbose=1
    )

    # ==========================================
    # SAVE MODEL
    # ==========================================

    model.save(
        MODEL_DIR / "final_cnn_lstm.keras"
    )

    # Save training history
    history_data = pd.DataFrame(history.history)

    history_data.to_csv(
        RESULTS_DIR / "training_history.csv",
        index=False
    )

    # ==========================================
    # TRAINING RESULTS
    # ==========================================

    print("\n========== TRAINING COMPLETED ==========")

    print(
        "Best validation accuracy:",
        round(max(history.history["val_accuracy"]), 4)
    )

    print(
        "Best validation loss:",
        round(min(history.history["val_loss"]), 4)
    )

    print("\nSaved best model:")
    print(MODEL_DIR / "best_cnn_lstm.keras")

    print("\nSaved final model:")
    print(MODEL_DIR / "final_cnn_lstm.keras")

    print("\nTraining history saved:")
    print(RESULTS_DIR / "training_history.csv")


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    train_model()



    