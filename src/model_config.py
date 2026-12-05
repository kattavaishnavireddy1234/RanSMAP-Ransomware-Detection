
# ==========================================
# RanSMAP CNN-LSTM MODEL CONFIGURATION
# ==========================================

from pathlib import Path


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Dataset directory
DATA_DIR = PROJECT_ROOT / "data" / "processed_features"


# Model output directory
MODEL_DIR = PROJECT_ROOT / "models"


# Results directory
RESULTS_DIR = PROJECT_ROOT / "results"


# Create output directories
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# INPUT DATA CONFIGURATION
# ==========================================

SEQUENCE_LENGTH = 10

NUMBER_OF_FEATURES = 23

NUM_CLASSES = 2


# Class labels
BENIGN_LABEL = 0

RANSOMWARE_LABEL = 1


# ==========================================
# CNN CONFIGURATION
# ==========================================

CNN_FILTERS = 64

CNN_KERNEL_SIZE = 3

POOL_SIZE = 2

ACTIVATION = "relu"


# ==========================================
# LSTM CONFIGURATION
# ==========================================

LSTM_UNITS = 128

LSTM_LAYERS = 2

LSTM_DROPOUT = 0.3


# ==========================================
# TRAINING CONFIGURATION
# ==========================================

LEARNING_RATE = 0.001

BATCH_SIZE = 32

EPOCHS = 20

VALIDATION_SPLIT = 0.2


# ==========================================
# MODEL CONFIGURATION TEST
# ==========================================

if __name__ == "__main__":

    print("\n========== RanSMAP MODEL CONFIGURATION ==========\n")

    print("Project root:", PROJECT_ROOT)

    print("Dataset directory:", DATA_DIR)

    print("Model directory:", MODEL_DIR)

    print("Results directory:", RESULTS_DIR)

    print("\nINPUT CONFIGURATION")

    print("Sequence length:", SEQUENCE_LENGTH)

    print("Number of features:", NUMBER_OF_FEATURES)

    print("Number of classes:", NUM_CLASSES)

    print("\nCNN CONFIGURATION")

    print("CNN filters:", CNN_FILTERS)

    print("CNN kernel size:", CNN_KERNEL_SIZE)

    print("Pooling size:", POOL_SIZE)

    print("\nLSTM CONFIGURATION")

    print("LSTM units:", LSTM_UNITS)

    print("LSTM layers:", LSTM_LAYERS)

    print("\nTRAINING CONFIGURATION")

    print("Learning rate:", LEARNING_RATE)

    print("Batch size:", BATCH_SIZE)

    print("Epochs:", EPOCHS)

    print("\nConfiguration loaded successfully!")
