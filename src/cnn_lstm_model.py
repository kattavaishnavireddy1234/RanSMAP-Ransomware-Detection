
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    MaxPooling1D,
    LSTM,
    Dense,
    Dropout
)

from model_config import (
    SEQUENCE_LENGTH,
    NUMBER_OF_FEATURES,
    CNN_FILTERS,
    CNN_KERNEL_SIZE,
    POOL_SIZE,
    LSTM_UNITS,
    LSTM_LAYERS,
    LSTM_DROPOUT,
    LEARNING_RATE
)


def build_cnn_lstm_model():

    print("\n========== BUILDING CNN-LSTM MODEL ==========\n")

    model = Sequential(name="RanSMAP_CNN_LSTM")

    # Input layer
    model.add(
        Input(
            shape=(SEQUENCE_LENGTH, NUMBER_OF_FEATURES)
        )
    )

    # CNN layer
    model.add(
        Conv1D(
            filters=CNN_FILTERS,
            kernel_size=CNN_KERNEL_SIZE,
            activation="relu",
            padding="same"
        )
    )

    # Max pooling layer
    model.add(
        MaxPooling1D(
            pool_size=POOL_SIZE
        )
    )

    # First LSTM layer
    model.add(
        LSTM(
            LSTM_UNITS,
            return_sequences=True
        )
    )

    # Second LSTM layer
    model.add(
        LSTM(
            LSTM_UNITS,
            return_sequences=False
        )
    )

    # Dropout layer
    model.add(
        Dropout(LSTM_DROPOUT)
    )

    # Dense layer
    model.add(
        Dense(
            64,
            activation="relu"
        )
    )

    # Output layer
    model.add(
        Dense(
            1,
            activation="sigmoid"
        )
    )

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall")
        ]
    )

    print("CNN-LSTM model created successfully!")

    print("\nMODEL SUMMARY:\n")

    model.summary()

    return model


if __name__ == "__main__":

    model = build_cnn_lstm_model()

    print("\nModel input shape:", model.input_shape)

    print("Model output shape:", model.output_shape)
