from __future__ import annotations

from .windows import CHANNELS, WINDOW


def build_model(window: int = WINDOW, channels: int = CHANNELS):
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=(window, channels)),
        layers.Conv1D(32, 5, activation="relu", padding="same"),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 5, activation="relu", padding="same"),
        layers.MaxPooling1D(2),
        layers.LSTM(32, unroll=True),  # unroll keeps the 32-step LSTM in TFLite builtin ops (no Flex delegate)
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model
