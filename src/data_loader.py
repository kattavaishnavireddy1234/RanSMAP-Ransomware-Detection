from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT / "data" / "raw" / "RanSMAP" / "dataset"
)

CSV_FILES = [
    "ata_read.csv",
    "ata_write.csv",
    "mem_exec.csv",
    "mem_read.csv",
    "mem_write.csv",
    "mem_readwrite.csv"
]

# --------------------------------------------------
# 2. APPLICATION CLASSIFICATION
# --------------------------------------------------

BENIGN_APPS = {
    "Idle",
    "Firefox",
    "Office",
    "SDelete",
    "Zip"
}

RANSOMWARE_APPS = {
    "AESCrypt",
    "Conti",
    "Darkside",
    "LockBit",
    "REvil",
    "Ryuk",
    "WannaCry"
}


def get_label(category):
    """
    0 = Benign
    1 = Ransomware
    None = Unknown category
    """

    applications = set(category.split("_"))

    if applications & RANSOMWARE_APPS:
        return 1

    if applications and applications.issubset(BENIGN_APPS):
        return 0

    return None


# --------------------------------------------------
# 3. FIND EXPERIMENT FOLDERS
# --------------------------------------------------

def discover_experiments():
    experiments = []

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_PATH}"
        )

    for csv_path in DATASET_PATH.rglob("ata_read.csv"):

        experiment_dir = csv_path.parent
        category = experiment_dir.parent.name

        label = get_label(category)

        if label is None:
            continue

        experiments.append({
            "experiment_path": experiment_dir,
            "category": category,
            "label": label
        })

    return experiments


# --------------------------------------------------
# 4. LOAD INDIVIDUAL CSV FILE
# --------------------------------------------------

def load_csv(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        return None

    try:
        data = pd.read_csv(
            file_path,
            header=None
        )

        return data

    except Exception as error:
        print(f"Error loading {file_path}: {error}")
        return None


# --------------------------------------------------
# 5. LOAD ONE EXPERIMENT
# --------------------------------------------------

def load_experiment(experiment_path):

    experiment_path = Path(experiment_path)

    experiment_data = {}

    for filename in CSV_FILES:

        file_path = experiment_path / filename

        experiment_data[filename] = load_csv(file_path)

    return experiment_data


# --------------------------------------------------
# 6. MAIN FUNCTION
# --------------------------------------------------

def load_dataset():

    experiments = discover_experiments()

    print("Total identified experiments:", len(experiments))

    benign = sum(
        item["label"] == 0 for item in experiments
    )

    ransomware = sum(
        item["label"] == 1 for item in experiments
    )

    print("Benign experiments:", benign)
    print("Ransomware experiments:", ransomware)

    return experiments


# --------------------------------------------------
# 7. TEST DATA LOADER
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========== RanSMAP DATA LOADER ==========\n")

    experiments = load_dataset()

    if experiments:

        first = experiments[0]

        print("\nFirst experiment:", first["category"])
        print("Label:", first["label"])
        print("Path:", first["experiment_path"])

        data = load_experiment(
            first["experiment_path"]
        )

        print("\nCSV FILE INFORMATION:")

        for filename, dataframe in data.items():

            if dataframe is not None:
                print(filename, dataframe.shape)
            else:
                print(filename, "Not available")

    else:
        print("No labelled experiments found.")
