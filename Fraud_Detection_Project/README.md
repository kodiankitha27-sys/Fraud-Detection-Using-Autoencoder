# Fraud Detection Using Autoencoders

An unsupervised anomaly-detection project that learns transaction patterns and flags unusual transactions using reconstruction error.

## Technology
- Python
- Pandas and NumPy
- TensorFlow/Keras Autoencoder
- Scikit-learn (Isolation Forest and One-Class SVM)
- Streamlit

## Dataset
Download the Credit Card Fraud Detection dataset from:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place `creditcard.csv` inside the `dataset/` folder.

## Setup
Open a terminal in this project folder and run:

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Run in this order
```bash
python data_preprocessing.py
python train_model.py
python evaluate_model.py
streamlit run app.py
```

The dashboard opens in your browser. Upload a CSV containing the same feature columns as the dataset, excluding `Class`.

## Method
1. The `Class` column is separated from input features.
2. Data is randomly divided into training and testing partitions without using labels for stratification or selecting training rows.
3. The autoencoder is fitted using only transaction features. Labels are not passed into model fitting.
4. Reconstruction mean squared error is calculated for each transaction.
5. The 99.5th percentile of training reconstruction errors is used as an initial anomaly threshold.
6. Test labels are used only for evaluation metrics.

## Important methodological limitation
The public Kaggle dataset contains labels, but this implementation deliberately does not use them to select normal-only training rows. Therefore, the training partition may contain a very small number of fraud transactions. This is an unsupervised, label-hidden training setup, not a guaranteed normal-only training set. To claim strictly normal-only training, replace the training data with a separately sourced and verified normal-only dataset, while keeping a separate labelled test set for evaluation.

The threshold is a starting choice, not a universal optimum. Changing the percentile changes the trade-off between false alarms and missed anomalies.

## Outputs
- `models/autoencoder.keras`: trained model
- `models/scaler.pkl`: fitted feature scaler
- `models/threshold.pkl`: anomaly threshold
- `outputs/model_comparison.csv`: evaluation comparison
- `outputs/test_predictions.csv`: test predictions and scores
- `outputs/training_history.csv`: training loss history
