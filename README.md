# Retail Demand Forecasting & Anomaly Intelligence System

This project analyzes retail transaction data and turns it into business insights for demand planning, anomaly detection, customer segmentation, and product recommendation support.

The project is built for the Retail / CPG use case and is designed to demonstrate practical machine learning, SQL analytics, forecasting, anomaly detection, clustering, association rule mining, explainability, and Streamlit deployment.

---

## What This Project Does

- Cleans retail transaction data
- Calculates retail KPIs
- Runs SQL analytics using DuckDB
- Forecasts future demand using XGBoost
- Classifies high-demand days using SVM
- Evaluates SVM using Accuracy, Precision, Recall, F1-score, and ROC-AUC
- Detects abnormal sales patterns using Isolation Forest
- Segments customers using RFM features and K-Means clustering
- Finds products frequently bought together using association rule mining
- Explains model drivers using SHAP or feature importance fallback
- Provides optional TensorFlow/Keras LSTM forecasting for local execution
- Shows insights through a Streamlit dashboard

---

## Dataset

Recommended dataset:

**UCI Online Retail Dataset**

Expected columns:

```text
InvoiceNo
StockCode
Description
Quantity
InvoiceDate
UnitPrice
CustomerID
Country
```

The app also includes a built-in sample data generator, so the project can be tested without downloading the dataset first.

---

## Project Structure

```text
retail_demand_anomaly_intelligence/
│
├── app.py
├── requirements.txt
├── requirements-full-local.txt
├── runtime.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── association_rules.py
│   ├── anomaly.py
│   ├── clustering.py
│   ├── config.py
│   ├── data_loader.py
│   ├── explainability.py
│   ├── features.py
│   ├── forecasting.py
│   ├── lstm_module.py
│   ├── preprocessing.py
│   ├── recommendations.py
│   └── sql_analytics.py
│
├── data/
├── outputs/
├── screenshots/
└── models/
```

---

## Main Modules

### 1. Retail Overview

Shows overall sales performance, daily revenue trend, top products, and country-wise revenue.

### 2. SQL Analytics

Uses DuckDB SQL to calculate:

- Monthly revenue
- Monthly quantity sold
- Total orders
- Top products
- Country-level revenue
- Customer value

### 3. Demand Forecasting

Uses XGBoost Regressor to forecast future demand or revenue.

The data is split using a time-based 80/20 split. The data is not shuffled because this is a forecasting/time-series style problem, and future data should not leak into past training data.

### 4. SVM High-Demand Classification

Uses SVM to classify days into:

- High-demand days
- Low-demand days

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### 5. Anomaly Detection

Uses Isolation Forest to detect abnormal sales days such as:

- Sudden sales spikes
- Sudden sales drops
- Unusual revenue days
- Abnormal quantity movement

### 6. Customer Segmentation

Uses RFM features and K-Means clustering.

RFM means:

- Recency: how recently the customer purchased
- Frequency: how often the customer purchased
- Monetary: how much the customer spent

### 7. Market Basket Analysis

Uses association rule mining to identify products frequently bought together.

The output includes:

- Antecedents
- Consequents
- Support
- Confidence
- Lift

### 8. Explainability

Uses SHAP when available. If SHAP fails in the current environment, the project falls back to model feature importance.

### 9. Optional LSTM Forecasting

A TensorFlow/Keras LSTM module is included for local full setup.

TensorFlow is kept in `requirements-full-local.txt` because it is heavy for some free cloud deployment environments.

---

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Optional Full Local Setup

Use this only if you want to run TensorFlow/Keras LSTM locally:

```bash
pip install -r requirements-full-local.txt
```

---

## Screenshots to Add Before GitHub Push

Add screenshots to the `screenshots/` folder:

- SQL Analytics tab
- Demand Forecasting metrics
- Anomaly Detection scatter plot
- Customer Segmentation chart
- Market Basket rules table

---

## Skills Demonstrated

- Python
- SQL using DuckDB
- Retail analytics
- Forecasting
- Regression
- XGBoost
- SVM classification
- Precision, Recall, F1-score, ROC-AUC evaluation
- Isolation Forest anomaly detection
- K-Means clustering
- RFM segmentation
- Association rule mining
- SHAP / feature importance explainability
- Optional TensorFlow/Keras LSTM
- Streamlit dashboard development

---

## Resume Description

Built a Retail Demand Forecasting & Anomaly Intelligence System for retail transaction data. Implemented SQL analytics using DuckDB, demand forecasting with XGBoost, high-demand classification using SVM, anomaly detection with Isolation Forest, customer segmentation using K-Means and RFM, association rule mining for market basket analysis, and explainability using SHAP or feature importance. Developed a Streamlit dashboard to support inventory planning, anomaly review, customer segmentation, and retail decision-making.
