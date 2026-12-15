import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import joblib

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

def build_autoencoder(input_dim):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(4, activation="relu", name="bottleneck"),
        layers.Dense(8, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(input_dim, activation="linear")
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

def main():
    path = "outputs/X_train_scaled.csv"
    if not os.path.exists(path):
        raise FileNotFoundError("Run python data_preprocessing.py first.")

    X_train = pd.read_csv(path).values.astype("float32")
    model = build_autoencoder(X_train.shape[1])

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )
    history = model.fit(
        X_train, X_train,
        epochs=30,
        batch_size=256,
        validation_split=0.1,
        shuffle=True,
        callbacks=[early_stop],
        verbose=1
    )

    train_reconstruction = model.predict(X_train, verbose=0)
    train_errors = np.mean(np.square(X_train - train_reconstruction), axis=1)

    # A percentile-based threshold is an adjustable anomaly-score cutoff.
    threshold = float(np.percentile(train_errors, 99.5))

    model.save("models/autoencoder.keras")
    joblib.dump(threshold, "models/threshold.pkl")
    pd.DataFrame({"epoch": range(1, len(history.history["loss"]) + 1),
                  "loss": history.history["loss"],
                  "val_loss": history.history["val_loss"]}).to_csv(
        "outputs/training_history.csv", index=False
    )
    print("Autoencoder training complete.")
    print("Reconstruction-error threshold:", threshold)

if __name__ == "__main__":
    main()
