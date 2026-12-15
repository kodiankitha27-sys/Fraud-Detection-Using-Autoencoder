import os
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    confusion_matrix, classification_report, precision_score,
    recall_score, f1_score, accuracy_score
)
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

os.makedirs("outputs", exist_ok=True)

def report(name, y_true, y_pred):
    print(f"\n--- {name} ---")
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
    print("Precision:", round(precision_score(y_true, y_pred, zero_division=0), 4))
    print("Recall:", round(recall_score(y_true, y_pred, zero_division=0), 4))
    print("F1-score:", round(f1_score(y_true, y_pred, zero_division=0), 4))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0)
    }

def main():
    needed = [
        "outputs/X_train_scaled.csv", "outputs/X_test_scaled.csv",
        "outputs/y_test.csv", "models/autoencoder.keras",
        "models/threshold.pkl"
    ]
    for p in needed:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing {p}. Run preprocessing and training first.")

    X_train = pd.read_csv("outputs/X_train_scaled.csv").values
    X_test = pd.read_csv("outputs/X_test_scaled.csv").values
    y_test = pd.read_csv("outputs/y_test.csv").values.ravel().astype(int)

    model = load_model("models/autoencoder.keras")
    threshold = joblib.load("models/threshold.pkl")
    reconstructed = model.predict(X_test, verbose=0)
    errors = np.mean(np.square(X_test - reconstructed), axis=1)
    auto_pred = (errors > threshold).astype(int)

    results = [report("Autoencoder", y_test, auto_pred)]

    # Baseline comparisons. Labels are not passed to either model's fit method.
    iso = IsolationForest(
        n_estimators=100, contamination=0.005, random_state=42
    )
    iso.fit(X_train)
    iso_pred = (iso.predict(X_test) == -1).astype(int)
    results.append(report("Isolation Forest", y_test, iso_pred))

    # One-Class SVM can be computationally expensive on the full dataset.
    # Use a reproducible training sample for a practical comparison.
    rng = np.random.default_rng(42)
    sample_size = min(20000, len(X_train))
    sample_idx = rng.choice(len(X_train), size=sample_size, replace=False)
    svm = OneClassSVM(kernel="rbf", nu=0.005, gamma="scale")
    svm.fit(X_train[sample_idx])
    svm_pred = (svm.predict(X_test) == -1).astype(int)
    results.append(report("One-Class SVM", y_test, svm_pred))

    comparison = pd.DataFrame(results)
    comparison.to_csv("outputs/model_comparison.csv", index=False)

    test_results = pd.DataFrame({
        "Actual_Label_For_Evaluation": y_test,
        "Anomaly_Score": errors,
        "Predicted_Anomaly": auto_pred
    })
    test_results.to_csv("outputs/test_predictions.csv", index=False)

    print("\nSaved outputs/model_comparison.csv")
    print("Saved outputs/test_predictions.csv")
    print("\nNote: labels were used only to evaluate predictions, not to fit models.")

if __name__ == "__main__":
    main()
