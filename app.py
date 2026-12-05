
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_cnn_lstm.keras"
X_TEST_PATH = BASE_DIR / "data" / "processed_features" / "X_test.npy"
Y_TEST_PATH = BASE_DIR / "data" / "processed_features" / "y_test.npy"

# Page configuration
st.set_page_config(
    page_title="RanSMAP Detection System",
    page_icon="🛡️",
    layout="wide"
)

# Title
st.title("🛡️ RanSMAP - Ransomware Detection System")
st.write(
    "A deep-learning-based prototype using storage and memory access patterns."
)

st.info(
    "Demo mode: Predictions are made using prepared test samples. "
    "This prototype does not monitor your computer live."
)

# Load model and test data
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_test_data():
    X = np.load(X_TEST_PATH)
    y = np.load(Y_TEST_PATH)
    return X, y

try:
    model = load_model()
    X_test, y_test = load_test_data()

    st.success("Model and test dataset loaded successfully!")

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total test samples", len(X_test))
    col2.metric("Input windows", X_test.shape[1])
    col3.metric("Features", X_test.shape[2])

    st.divider()

    st.subheader("Ransomware Prediction")

    sample_number = st.number_input(
        "Select test sample number",
        min_value=1,
        max_value=len(X_test),
        value=1,
        step=1
    )

    if st.button("Analyze Sample", type="primary"):

        sample = X_test[sample_number - 1:sample_number]

        prediction = model.predict(sample, verbose=0)
        score = float(prediction[0][0])

        predicted_label = 1 if score >= 0.5 else 0

        st.subheader("Prediction Result")

        if predicted_label == 1:
            st.error("⚠️ Predicted Class: RANSOMWARE")
            confidence = score * 100
        else:
            st.success("✅ Predicted Class: BENIGN")
            confidence = (1 - score) * 100

        st.metric("Model score for predicted class", f"{confidence:.2f}%")

        actual_label = int(y_test[sample_number - 1])

        actual_name = (
            "RANSOMWARE" if actual_label == 1 else "BENIGN"
        )

        st.write(f"**Actual test label:** {actual_name}")

        if predicted_label == actual_label:
            st.success("Prediction matches the actual test label.")
        else:
            st.warning("Prediction does not match the actual test label.")

        st.caption(
            "The displayed confidence is the model's output score for "
            "the predicted class; it is not a calibrated probability."
        )

except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")

except Exception as error:
    st.error(f"An error occurred: {error}")
