# Project Report: Fraud Detection Using Autoencoders

## 1. Abstract
Fraudulent transactions are uncommon compared with legitimate transactions, making labelled fraud examples difficult to obtain. This project develops an anomaly-detection system using an autoencoder. The model learns transaction feature patterns without receiving fraud labels during fitting. It reconstructs input transactions and uses reconstruction error to identify unusual records. A Streamlit dashboard displays anomaly scores and flagged transactions. Performance is evaluated on a labelled test partition using precision, recall and F1-score.

## 2. Problem Statement
Traditional supervised fraud detection depends on labelled examples. In real situations, fraud labels may be scarce, delayed or unavailable. The proposed system explores unsupervised anomaly detection by learning patterns from transaction data and flagging records that are poorly reconstructed.

## 3. Proposed System
The system loads transaction data, separates the label column from model inputs, preprocesses numeric features, and trains an autoencoder. The reconstruction error is calculated using mean squared error. A percentile-based threshold is used to classify high-error transactions as suspicious. The model is evaluated against held-out labels and compared with Isolation Forest and One-Class SVM.

## 4. Modules
1. Dataset loading
2. Data preprocessing and scaling
3. Autoencoder construction and training
4. Reconstruction error and threshold selection
5. Model evaluation and comparison
6. Streamlit dashboard

## 5. Evaluation
The evaluation script reports accuracy, precision, recall, F1-score and confusion matrix for each model. Because fraud is rare, precision and recall should receive particular attention; accuracy alone can be misleading.

## 6. Limitations
The Kaggle dataset's training partition is not guaranteed to contain only normal transactions because labels are not used to select training rows. A verified normal-only training dataset is needed to make a strict normal-only training claim. The selected threshold is configurable and can cause false positives or false negatives.

## 7. Conclusion
This project demonstrates how an autoencoder can be used for unsupervised anomaly detection in transaction data. It provides a reproducible pipeline, evaluation metrics, baseline comparisons and an interactive dashboard.
