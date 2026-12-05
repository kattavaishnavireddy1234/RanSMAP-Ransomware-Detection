
from pathlib import Path
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler


def scale_features():

    print("\n========== FEATURE SCALING ==========\n")

    project_root = Path(__file__).resolve().parents[1]

    data_folder = project_root / "data" / "processed_features"

    train_file = data_folder / "train_data.csv"
    test_file = data_folder / "test_data.csv"

    # Load training and testing datasets
    train_data = pd.read_csv(train_file)
    test_data = pd.read_csv(test_file)

    # Select only the 23 numerical features
    excluded_columns = [
        "label",
        "experiment_id",
        "category"
    ]

    feature_columns = [
        column for column in train_data.columns
        if column not in excluded_columns
    ]

    X_train = train_data[feature_columns]
    X_test = test_data[feature_columns]

    # Create scaler
    scaler = StandardScaler()

    # Fit only on training data
    X_train_scaled = scaler.fit_transform(X_train)

    # Apply the same scaler to testing data
    X_test_scaled = scaler.transform(X_test)

    # Convert scaled arrays into DataFrames
    train_scaled = pd.DataFrame(
        X_train_scaled,
        columns=feature_columns
    )

    test_scaled = pd.DataFrame(
        X_test_scaled,
        columns=feature_columns
    )

    # Add labels and experiment information
    for column in ["experiment_id", "category", "label"]:
        train_scaled[column] = train_data[column].values
        test_scaled[column] = test_data[column].values

    # Save scaled datasets
    train_scaled.to_csv(
        data_folder / "train_scaled.csv",
        index=False
    )

    test_scaled.to_csv(
        data_folder / "test_scaled.csv",
        index=False
    )

    # Save scaler for future use
    joblib.dump(
        scaler,
        data_folder / "scaler.pkl"
    )

    print("Training data shape:", train_scaled.shape)
    print("Testing data shape:", test_scaled.shape)

    print("\nTraining feature mean:",
          round(X_train_scaled.mean(), 4))

    print("Training feature standard deviation:",
          round(X_train_scaled.std(), 4))

    print("\nMissing values in training:",
          train_scaled.isnull().sum().sum())

    print("Missing values in testing:",
          test_scaled.isnull().sum().sum())

    print("\nFeature scaling completed successfully!")


if __name__ == "__main__":
    scale_features()
