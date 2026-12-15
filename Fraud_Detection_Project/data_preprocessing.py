import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

DATA_PATH = "dataset/creditcard.csv"
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            "Dataset not found. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and place it inside the dataset folder."
        )

    df = pd.read_csv(DATA_PATH)
    if "Class" not in df.columns:
        raise ValueError("Expected a 'Class' column in the Kaggle dataset.")

    # Keep labels separate. They are not included in the model input.
    X = df.drop(columns=["Class"])
    y = df["Class"].copy()

    # Random split without using labels for stratification or selection.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, shuffle=True
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(list(X.columns), "models/feature_columns.pkl")
    pd.DataFrame(X_train_scaled, columns=X.columns).to_csv(
        "outputs/X_train_scaled.csv", index=False
    )
    pd.DataFrame(X_test_scaled, columns=X.columns).to_csv(
        "outputs/X_test_scaled.csv", index=False
    )
    y_test.to_csv("outputs/y_test.csv", index=False)

    print("Dataset loaded successfully.")
    print("Original dataset shape:", df.shape)
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Features used:", len(X.columns))
    print("Labels were excluded from the model features.")
    print("Preprocessing complete.")

if __name__ == "__main__":
    main()
