import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Fraud Detection Dashboard", page_icon="🔎", layout="wide")
st.title("🔎 Credit Card Fraud Detection")
st.caption("Unsupervised anomaly detection using an Autoencoder")

required = ["models/autoencoder.keras", "models/scaler.pkl",
            "models/threshold.pkl", "models/feature_columns.pkl"]
if not all(os.path.exists(p) for p in required):
    st.error("Model files are missing. Run preprocessing and training scripts first.")
    st.stop()

model = load_model("models/autoencoder.keras")
scaler = joblib.load("models/scaler.pkl")
threshold = joblib.load("models/threshold.pkl")
features = joblib.load("models/feature_columns.pkl")

st.sidebar.header("Upload transactions")
uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
st.sidebar.write("CSV should contain the same feature columns as the training dataset, excluding Class.")

if uploaded is not None:
    raw = pd.read_csv(uploaded)
    missing = [c for c in features if c not in raw.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        st.stop()

    X = raw[features].copy()
    scaled = scaler.transform(X)
    reconstructed = model.predict(scaled, verbose=0)
    errors = np.mean(np.square(scaled - reconstructed), axis=1)
    flagged = errors > threshold

    result = raw.copy()
    result["Anomaly_Score"] = errors
    result["Detection_Result"] = np.where(flagged, "Suspicious", "Normal")

    a, b, c = st.columns(3)
    a.metric("Transactions analyzed", len(result))
    b.metric("Flagged as suspicious", int(flagged.sum()))
    c.metric("Normal transactions", int((~flagged).sum()))

    st.subheader("Detection results")
    st.dataframe(result, use_container_width=True)

    st.subheader("Anomaly score distribution")
    st.bar_chart(result["Anomaly_Score"])

    st.subheader("Flagged transactions")
    st.dataframe(result[result["Detection_Result"] == "Suspicious"],
                 use_container_width=True)

    csv = result.to_csv(index=False).encode("utf-8")
    st.download_button("Download detection results", csv,
                       "fraud_detection_results.csv", "text/csv")
else:
    st.info("Upload a CSV containing transaction features to begin detection.")
    st.write("The dashboard uses reconstruction error and the threshold learned during training.")
    st.metric("Learned anomaly threshold", f"{threshold:.8f}")
