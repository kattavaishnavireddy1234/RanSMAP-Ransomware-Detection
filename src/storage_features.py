

from pathlib import Path
import pandas as pd

DETECTION_DURATION = 30
WINDOW_SIZE = 0.1
TOTAL_WINDOWS = 300

NANOSECONDS_PER_SECOND = 1_000_000_000
WINDOW_NS = 100_000_000


def extract_storage_features(experiment_path):

    experiment_path = Path(experiment_path)

    read_data = pd.read_csv(
        experiment_path / "ata_read.csv", header=None
    )

    write_data = pd.read_csv(
        experiment_path / "ata_write.csv", header=None
    )

    read_data.columns = [
        "seconds", "nanoseconds", "lba",
        "size", "unused_1", "unused_2"
    ]

    write_data.columns = [
        "seconds", "nanoseconds", "lba",
        "size", "entropy", "unused"
    ]

    read_time = (
        read_data["seconds"].astype("int64") * NANOSECONDS_PER_SECOND
        + read_data["nanoseconds"].astype("int64")
    )

    write_time = (
        write_data["seconds"].astype("int64") * NANOSECONDS_PER_SECOND
        + write_data["nanoseconds"].astype("int64")
    )

    # Find the common start across storage and memory.
    start_time = min(read_time.min(), write_time.min())

    memory_files = [
        "mem_read.csv",
        "mem_write.csv",
        "mem_readwrite.csv",
        "mem_exec.csv"
    ]

    for filename in memory_files:
        memory_df = pd.read_csv(
            experiment_path / filename,
            header=None,
            usecols=[0, 1]
        )

        memory_time = (
            memory_df[0].astype("int64") * NANOSECONDS_PER_SECOND
            + memory_df[1].astype("int64")
        )

        start_time = min(start_time, memory_time.min())

    read_data["relative_time"] = read_time - start_time
    write_data["relative_time"] = write_time - start_time

    read_data["window"] = read_data["relative_time"] // WINDOW_NS
    write_data["window"] = write_data["relative_time"] // WINDOW_NS

    read_data = read_data[read_data["window"] < TOTAL_WINDOWS]
    write_data = write_data[write_data["window"] < TOTAL_WINDOWS]

    read_groups = read_data.groupby("window")
    write_groups = write_data.groupby("window")

    features = []

    for window in range(TOTAL_WINDOWS):

        reads = (
            read_groups.get_group(window)
            if window in read_groups.groups
            else pd.DataFrame()
        )

        writes = (
            write_groups.get_group(window)
            if window in write_groups.groups
            else pd.DataFrame()
        )

        read_throughput = (
            reads["size"].sum() / WINDOW_SIZE
            if not reads.empty else 0
        )

        write_throughput = (
            writes["size"].sum() / WINDOW_SIZE
            if not writes.empty else 0
        )

        read_variance = (
            reads["lba"].var(ddof=1)
            if len(reads) > 1 else 0
        )

        write_variance = (
            writes["lba"].var(ddof=1)
            if len(writes) > 1 else 0
        )

        write_entropy = (
            writes["entropy"].mean()
            if not writes.empty else 0
        )

        features.append([
            read_throughput,
            write_throughput,
            read_variance,
            write_variance,
            write_entropy
        ])

    columns = [
        "avg_read_throughput",
        "avg_write_throughput",
        "var_read_LBA",
        "var_write_LBA",
        "avg_write_entropy"
    ]

    result = pd.DataFrame(features, columns=columns)

    return result


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    sample_path = (
        project_root
        / "data/raw/RanSMAP/dataset/extra/i3-gen12/ddr5-4800-16g/"
        / "AESCrypt/AESCrypt-20240228_10-57-21"
    )

    result = extract_storage_features(sample_path)

    print("\n========== STORAGE FEATURE EXTRACTION ==========")
    print("Shape:", result.shape)
    print("\nFirst 5 windows:")
    print(result.head())
    print("\nMissing values:", result.isnull().sum().sum())
    print("Total feature columns:", len(result.columns))
    print("Expected windows:", TOTAL_WINDOWS)
