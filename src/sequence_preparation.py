
from pathlib import Path
import numpy as np
import pandas as pd


SEQUENCE_LENGTH = 10
NUMBER_OF_FEATURES = 23


def create_sequences(data):

    X_sequences = []
    y_sequences = []

    # Process each experiment separately
    for experiment_id, experiment_data in data.groupby(
        "experiment_id",
        sort=False
    ):

        # Keep windows in their original order
        experiment_data = experiment_data.reset_index(drop=True)

        # Extract only the 23 numerical features
        X = experiment_data.drop(
            columns=["label", "experiment_id", "category"]
        ).to_numpy(dtype=np.float32)

        y = experiment_data["label"].to_numpy()

        if len(X) % SEQUENCE_LENGTH != 0:
            raise ValueError(
                f"Invalid number of windows in {experiment_id}"
            )

        # Ensure each experiment has only one label
        if len(np.unique(y)) != 1:
            raise ValueError(
                f"Multiple labels found in {experiment_id}"
            )

        # Create non-overlapping sequences
        for start in range(0, len(X), SEQUENCE_LENGTH):

            end = start + SEQUENCE_LENGTH

            sequence = X[start:end]

            if sequence.shape != (
                SEQUENCE_LENGTH,
                NUMBER_OF_FEATURES
            ):
                raise ValueError("Unexpected sequence shape.")

            X_sequences.append(sequence)
            y_sequences.append(y[start])

    return (
        np.array(X_sequences, dtype=np.float32),
        np.array(y_sequences, dtype=np.int32)
    )


def prepare_dataset():

    print("\n========== SEQUENCE PREPARATION ==========\n")

    project_root = Path(__file__).resolve().parents[1]

    data_folder = (
        project_root / "data" / "processed_features"
    )

    # Load scaled datasets
    train_data = pd.read_csv(
        data_folder / "train_scaled.csv"
    )

    test_data = pd.read_csv(
        data_folder / "test_scaled.csv"
    )

    # Create training sequences
    X_train, y_train = create_sequences(train_data)

    # Create testing sequences
    X_test, y_test = create_sequences(test_data)

    # Save sequence arrays
    np.save(data_folder / "X_train.npy", X_train)
    np.save(data_folder / "y_train.npy", y_train)

    np.save(data_folder / "X_test.npy", X_test)
    np.save(data_folder / "y_test.npy", y_test)

    # Display results
    print("TRAINING SEQUENCES")
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)

    print("\nTESTING SEQUENCES")
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)

    print("\nTraining label distribution:")
    print(pd.Series(y_train).value_counts().sort_index())

    print("\nTesting label distribution:")
    print(pd.Series(y_test).value_counts().sort_index())

    print("\nSequence length:", SEQUENCE_LENGTH)
    print("Features per window:", NUMBER_OF_FEATURES)

    print("\nAll sequence files saved successfully!")


if __name__ == "__main__":
    prepare_dataset()
