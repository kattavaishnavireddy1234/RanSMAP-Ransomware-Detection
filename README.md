# RanSMAP – Ransomware Detection Using Storage and Memory Access Patterns

## 1. Project Overview

RanSMAP is a machine-learning-based project focused on identifying ransomware and benign activity using storage and memory access patterns.

The project uses storage and memory features to prepare feature sequences for deep-learning-based classification.

## 2. Project Objectives

- Analyse storage and memory access patterns.
- Extract 5 storage features and 18 memory features.
- Prepare a 23-feature representation.
- Implement a 1D-CNN and LSTM-based deep-learning model.
- Classify activity as ransomware or benign.
- Evaluate the model using standard classification metrics.

## 3. Technologies Used

- Python 3.11
- Visual Studio Code
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Git and GitHub

## 4. Project Workflow

1. Dataset loading
2. Data preprocessing
3. Storage and memory feature extraction
4. Feature preparation
5. Training and testing data preparation
6. 1D-CNN and LSTM model implementation
7. Model training
8. Model evaluation
9. Final classification

## 5. Team Responsibilities

- Member 1: Data preprocessing
- Member 2: Feature extraction
- Member 3: CNN-LSTM implementation
- Member 4: Testing and evaluation
- Project Lead: Integration and final execution

## 6. Project Structure

- src/: Main implementation files
- tests/: Testing scripts
- training/: Model training and evaluation
- results/: Evaluation outputs
- models/: Saved trained models
- config.py: Common project configuration
- requirements.txt: Python dependencies

## 7. Installation

Create a virtual environment:

```bash
py -3.11 -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 8. Dataset

The original dataset is maintained separately from the GitHub source-code repository. Dataset paths are configured locally.

## 9. Classification Labels

- 0: Benign
- 1: Ransomware