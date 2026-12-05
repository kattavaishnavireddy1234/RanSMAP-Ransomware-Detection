
from pathlib import Path
import pandas as pd

from storage_features import extract_storage_features
from memory_features import extract_memory_features


def combine_features(experiment_path):

    # Extract storage features.
    storage_features = extract_storage_features(experiment_path)

    # Extract memory features.
    memory_features = extract_memory_features(experiment_path)

    # Check that both use the same number of windows.
    if len(storage_features) != len(memory_features):
        raise ValueError("Storage and memory window counts do not match.")

    # Combine the two feature tables column-wise.
    combined_features = pd.concat(
        [storage_features, memory_features],
        axis=1
    )

    # Check the expected number of features.
    if combined_features.shape[1] != 23:
        raise ValueError("Expected exactly 23 features.")

    return combined_features


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    sample_path = (
        project_root
        / "data/raw/RanSMAP/dataset/extra/i3-gen12/ddr5-4800-16g/"
        / "AESCrypt/AESCrypt-20240228_10-57-21"
    )

    result = combine_features(sample_path)

    print("\n========== FEATURE COMBINATION ==========")
    print("Combined shape:", result.shape)
    print("\nAll feature columns:")
    print(result.columns.tolist())
    print("\nMissing values:", result.isnull().sum().sum())
    print("\nFirst 5 rows:")
    print(result.head())
