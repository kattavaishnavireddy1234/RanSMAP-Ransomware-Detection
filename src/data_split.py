
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_dataset():

    # Project paths
    project_root = Path(__file__).resolve().parents[1]

    input_file = (
        project_root
        / "data"
        / "processed_features"
        / "ransmap_features.csv"
    )

    output_folder = (
        project_root
        / "data"
        / "processed_features"
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    # Load processed dataset
    print("\n========== DATASET SPLITTING ==========\n")

    data = pd.read_csv(input_file)

    print("Original dataset shape:", data.shape)

    # Separate features, labels and experiment groups
    X = data.drop(
        columns=["label", "experiment_id", "category"]
    )

    y = data["label"]

    groups = data["experiment_id"]

    # Split by experiment ID
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    # Create training and testing datasets
    train_data = data.iloc[train_indices].copy()
    test_data = data.iloc[test_indices].copy()

    # Save datasets
    train_file = output_folder / "train_data.csv"
    test_file = output_folder / "test_data.csv"

    train_data.to_csv(train_file, index=False)
    test_data.to_csv(test_file, index=False)

    # Display results
    print("\nTRAINING DATA")
    print("Shape:", train_data.shape)
    print("Experiments:", train_data["experiment_id"].nunique())
    print("Label distribution:")
    print(train_data["label"].value_counts())

    print("\nTESTING DATA")
    print("Shape:", test_data.shape)
    print("Experiments:", test_data["experiment_id"].nunique())
    print("Label distribution:")
    print(test_data["label"].value_counts())

    # Verify no experiment overlap
    train_groups = set(train_data["experiment_id"])
    test_groups = set(test_data["experiment_id"])

    overlap = train_groups.intersection(test_groups)

    print("\nEXPERIMENT OVERLAP:", len(overlap))

    if len(overlap) == 0:
        print("SUCCESS: No experiment leakage detected.")
    else:
        raise ValueError("Experiment leakage detected!")

    print("\nSaved training data:", train_file)
    print("Saved testing data:", test_file)


if __name__ == "__main__":
    split_dataset()
