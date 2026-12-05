
from pathlib import Path
import pandas as pd

from data_loader import discover_experiments
from feature_combination import combine_features


def process_dataset():

    all_experiments = discover_experiments()

    print("Total experiments found:", len(all_experiments))

    processed_data = []

    for index, experiment in enumerate(all_experiments):

        try:
            experiment_path = Path(experiment["experiment_path"])
            label = experiment["label"]
            category = experiment["category"]

            # Extract 23 features.
            features = combine_features(experiment_path)

            # Save experiment information for group-based splitting.
            features["experiment_id"] = f"exp_{index + 1:04d}"
            features["category"] = category
            features["label"] = label

            processed_data.append(features)

            print(
                f"Processed {index + 1}/{len(all_experiments)}: "
                f"{category}"
            )

        except Exception as error:
            print(
                f"Skipped {experiment['experiment_path']}: {error}"
            )

    if not processed_data:
        raise RuntimeError("No experiments were processed.")

    final_dataset = pd.concat(
        processed_data,
        ignore_index=True
    )

    project_root = Path(__file__).resolve().parents[1]

    output_folder = project_root / "data" / "processed_features"
    output_folder.mkdir(parents=True, exist_ok=True)

    output_file = output_folder / "ransmap_features.csv"

    final_dataset.to_csv(output_file, index=False)

    print("\n========== DATASET PROCESSING COMPLETE ==========")
    print("Final dataset shape:", final_dataset.shape)
    print("Feature columns:", 23)
    print("Total experiments processed:",
          final_dataset["experiment_id"].nunique())
    print("Missing values:", final_dataset.isnull().sum().sum())

    print("\nLabel distribution:")
    print(final_dataset["label"].value_counts())

    print("\nRows per experiment:")
    print(final_dataset.groupby("experiment_id").size().value_counts())

    print("\nSaved to:", output_file)


if __name__ == "__main__":
    process_dataset()



   