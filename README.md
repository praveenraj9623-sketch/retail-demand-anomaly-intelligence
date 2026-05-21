# Retail Demand Forecasting & Anomaly Intelligence System

Live App: https://retail-demand-anomaly-intelligence-tnhaqdfh4k8vqz6e6ybcqu.streamlit.app/

A production-style retail analytics and AI system built using Machine Learning, Deep Learning, SQL analytics, anomaly detection, clustering, association rule mining, explainable AI, and interactive Streamlit dashboards.

This project helps analyze retail sales data, forecast future demand, detect abnormal business patterns, segment customers, and generate business insights.

---

# Business Problem

Retail businesses generate large volumes of transaction data daily. Manual analysis becomes difficult when trying to:

- Forecast future product demand
- Detect abnormal sales behavior
- Identify high-value customers
- Discover buying patterns
- Generate explainable AI insights
- Support business decisions using data

This project provides an end-to-end AI-driven retail intelligence system for solving these challenges.

---

# Features

- Retail KPI dashboard
- SQL-based business analytics using DuckDB
- Demand forecasting using XGBoost
- High-demand classification using SVM
- Deep Learning forecasting using LSTM (TensorFlow/Keras)
- Anomaly detection using Isolation Forest
- Customer segmentation using K-Means clustering
- Market Basket Analysis using Association Rules
- SHAP explainability
- Streamlit interactive dashboard
- Business recommendation engine

---

# Machine Learning & AI Techniques Used

| Technique | Purpose |
|---|---|
| XGBoost | Retail demand forecasting |
| SVM | High-demand classification |
| LSTM | Deep learning time-series forecasting |
| Isolation Forest | Anomaly detection |
| K-Means Clustering | Customer segmentation |
| Association Rule Mining | Product recommendation patterns |
| SHAP | Explainable AI |
| DuckDB SQL | Business analytics queries |

---

# Dataset

Dataset Used:

UCI Online Retail Dataset

https://archive.ics.uci.edu/dataset/352/online+retail

Direct Download:

https://archive.ics.uci.edu/static/public/352/online+retail.zip

Expected dataset file:

```text
Online Retail.xlsx
```

---

# Project Structure

```text
retail-demand-anomaly-intelligence/
│
├── app.py
├── requirements.txt
├── requirements-full-local.txt
├── runtime.txt
├── README.md
│
├── src/
├── data/
├── screenshots/
├── outputs/
└── models/
```

---

# Installation

## 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/retail-demand-anomaly-intelligence.git
cd retail-demand-anomaly-intelligence
```

## 2. Create Virtual Environment

```bash
python -m venv .venv
```

## 3. Activate Virtual Environment

### Windows

```bash
.venv\Scripts\activate
```

### Linux / Mac

```bash
source .venv/bin/activate
```

## 4. Install Requirements

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

# Run Streamlit App

```bash
python -m streamlit run app.py
```

---

# TensorFlow / LSTM Setup (Optional)

The deployed Streamlit Cloud version uses lightweight dependencies.

To run the LSTM Deep Learning module locally:

```bash
python -m pip install -r requirements-full-local.txt
```

---

# How to Use

## Option 1 — Use Sample Data

Inside the app, click:

```text
Use Sample Retail Data
```

## Option 2 — Upload Real Dataset

Upload:

```text
Online Retail.xlsx
```

Then click:

```text
Analyze Retail Data
```

---

# Modules Included

## Retail Overview

- Revenue trends
- Orders
- Customers
- Products
- Country revenue
- Top-selling products

## SQL Analytics

Business analytics using DuckDB SQL:

- Monthly revenue
- Customer value
- Product performance
- Country sales

## Demand Forecasting

- XGBoost forecasting
- SVM classification
- Future sales prediction
- Evaluation metrics

## Anomaly Detection

- Isolation Forest
- Detect abnormal sales behavior

## Customer Segmentation

- RFM analysis
- K-Means clustering
- Customer groups

## Market Basket Analysis

- Association Rule Mining
- Frequently bought-together products

## Explainability

- SHAP explainable AI
- Feature importance analysis

## Business Recommendations

- AI-generated business insights
- Risk and opportunity identification

---

# Model Evaluation Metrics

| Metric | Included |
|---|---|
| Accuracy | Yes |
| Precision | Yes |
| Recall | Yes |
| F1-score | Yes |
| ROC-AUC | Yes |
| MAE | Yes |
| RMSE | Yes |
| R² | Yes |

---

# JD Skills Covered

This project covers the following Data Science / AI skills:

- Python
- SQL
- Machine Learning
- Deep Learning
- Forecasting
- Regression
- Classification
- XGBoost
- SVM
- TensorFlow
- Keras
- Clustering
- Anomaly Detection
- Association Rule Mining
- Explainable AI
- Retail Analytics
- Streamlit Deployment

---

# Deployment

Streamlit Cloud Deployment:

https://retail-demand-anomaly-intelligence-tnhaqdfh4k8vqz6e6ybcqu.streamlit.app/

---

# Screenshots

Add screenshots inside:

```text
screenshots/
```

Recommended screenshots:

```text
retail_overview.png
sql_analytics.png
demand_forecasting.png
anomaly_detection.png
customer_segmentation.png
market_basket.png
explainability.png
business_recommendations.png
```

---

# Limitations

- Forecasting is based on historical transaction data only
- External factors such as holidays, discounts, and campaigns are not included
- LSTM module is intended mainly for local execution
- The project is designed for portfolio and learning purposes, not direct enterprise deployment without monitoring pipelines

---

# Resume Description

Built an end-to-end Retail Demand Forecasting & Anomaly Intelligence System using Machine Learning, Deep Learning, SQL analytics, anomaly detection, clustering, SHAP explainability, and Streamlit dashboards. Implemented XGBoost forecasting, SVM classification, LSTM time-series forecasting, Isolation Forest anomaly detection, K-Means customer segmentation, and Association Rule Mining for retail business intelligence.

---

# Author

## Praveen Raj A

LinkedIn:
https://www.linkedin.com/in/praveen-raj-a-b05abb2a3/

GitHub:
https://github.com/praveenraj9623-sketch
