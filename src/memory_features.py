

from pathlib import Path
import pandas as pd

DETECTION_DURATION = 30
WINDOW_SIZE = 0.1
TOTAL_WINDOWS = 300

NANOSECONDS_PER_SECOND = 1_000_000_000
WINDOW_NS = 100_000_000

MEMORY_FILES = {
    "read": "mem_read.csv",
    "write": "mem_write.csv",
    "readwrite": "mem_readwrite.csv",
    "exec": "mem_exec.csv"
}

ACCESS_TYPES = [1, 2, 4]


def extract_memory_features(experiment_path):

    experiment_path = Path(experiment_path)
    memory_data = {}

    # Load memory CSV files.
    for operation, filename in MEMORY_FILES.items():

        file_path = experiment_path / filename

        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        data = pd.read_csv(file_path, header=None)

        if data.shape[1] < 6:
            raise ValueError(f"Unexpected CSV format: {filename}")

        data = data.iloc[:, :6].copy()

        data.columns = [
            "seconds", "nanoseconds", "gpa",
            "size", "entropy", "type"
        ]

        data["absolute_time"] = (
            data["seconds"].astype("int64") * NANOSECONDS_PER_SECOND
            + data["nanoseconds"].astype("int64")
        )

        memory_data[operation] = data

    # Common starting timestamp across all six CSV files.
    start_time = min(
        data["absolute_time"].min()
        for data in memory_data.values()
        if not data.empty
    )

    storage_files = ["ata_read.csv", "ata_write.csv"]

    for filename in storage_files:

        storage_path = experiment_path / filename

        storage_df = pd.read_csv(
            storage_path,
            header=None,
            usecols=[0, 1]
        )

        storage_time = (
            storage_df[0].astype("int64") * NANOSECONDS_PER_SECOND
            + storage_df[1].astype("int64")
        )

        start_time = min(start_time, storage_time.min())

    # Assign memory events to common 0.1-second windows.
    for data in memory_data.values():

        data["relative_time"] = data["absolute_time"] - start_time

        data["window"] = data["relative_time"] // WINDOW_NS

        data.drop(
            data[data["window"] >= TOTAL_WINDOWS].index,
            inplace=True
        )

    groups = {
        operation: data.groupby("window")
        for operation, data in memory_data.items()
    }

    features = []

    for window in range(TOTAL_WINDOWS):

        current = {}

        for operation in MEMORY_FILES:

            group = groups[operation]

            if window in group.groups:
                current[operation] = group.get_group(window)
            else:
                current[operation] = pd.DataFrame(
                    columns=["gpa", "entropy", "type"]
                )

        # Average write entropy and read/write entropy.
        write_entropy = (
            current["write"]["entropy"].mean()
            if not current["write"].empty else 0
        )

        readwrite_entropy = (
            current["readwrite"]["entropy"].mean()
            if not current["readwrite"].empty else 0
        )

        row = [write_entropy, readwrite_entropy]

        # Count each supported access type.
        for access_type in ACCESS_TYPES:

            for operation in MEMORY_FILES:

                count = (
                    (current[operation]["type"] == access_type).sum()
                    if not current[operation].empty else 0
                )

                row.append(count)

        # Sample variance of GPA.
        for operation in MEMORY_FILES:

            gpa_variance = (
                current[operation]["gpa"].var(ddof=1)
                if len(current[operation]) > 1 else 0
            )

            row.append(gpa_variance)

        features.append(row)

    columns = [
        "entropy_write",
        "entropy_readwrite"
    ]

    for access_type in ACCESS_TYPES:
        for operation in MEMORY_FILES:
            columns.append(
                f"{operation}_type_{access_type}_count"
            )

    for operation in MEMORY_FILES:
        columns.append(f"var_GPA_{operation}")

    result = pd.DataFrame(features, columns=columns)

    return result


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    sample_path = (
        project_root
        / "data/raw/RanSMAP/dataset/extra/i3-gen12/ddr5-4800-16g/"
        / "AESCrypt/AESCrypt-20240228_10-57-21"
    )

    result = extract_memory_features(sample_path)

    print("\n========== MEMORY FEATURE EXTRACTION ==========")
    print("Shape:", result.shape)
    print("\nFirst 5 windows:")
    print(result.head())
    print("\nMissing values:", result.isnull().sum().sum())
    print("Total memory features:", len(result.columns))
    print("Expected windows:", TOTAL_WINDOWS)
