
from pathlib import Path

# Main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed_features"

# Output directories
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Project feature information
TOTAL_FEATURES = 23
STORAGE_FEATURES = 5
MEMORY_FEATURES = 18

# Classification labels
BENIGN_LABEL = 0
RANSOMWARE_LABEL = 1
NUM_CLASSES = 2

# Model architecture settings
CNN_KERNEL_SIZE = 10
POOL_SIZE = 2
LSTM_UNITS = 256
LSTM_LAYERS = 2

# Training settings
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 10

# Create required directories
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    print("Project configuration loaded successfully!")
    print("Project root:", PROJECT_ROOT)
    print("Raw dataset:", RAW_DATA_DIR)
    print("Processed data:", PROCESSED_DATA_DIR)
