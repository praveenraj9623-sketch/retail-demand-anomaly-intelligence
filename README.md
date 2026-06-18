# Retail Demand Forecasting & Anomaly Intelligence System

**Live Application:** [Open Streamlit App](https://retail-demand-anomaly-intelligence-tnhaqdfh4k8vqz6e6ybcqu.streamlit.app/)

**GitHub Repository:** [praveenraj9623-sketch/retail-demand-anomaly-intelligence](https://github.com/praveenraj9623-sketch/retail-demand-anomaly-intelligence)

> A retail analytics platform for demand forecasting, anomaly detection, SQL analytics, customer segmentation, market basket analysis, model explainability, and business recommendations.

**[Open Live App ->](https://retail-demand-anomaly-intelligence-tnhaqdfh4k8vqz6e6ybcqu.streamlit.app/)**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![DuckDB](https://img.shields.io/badge/Analytics-DuckDB-FFC832?logo=duckdb&logoColor=black)](https://duckdb.org)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-FF6600)](https://xgboost.readthedocs.io)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-0F172A)](https://shap.readthedocs.io)
[![Portfolio](https://img.shields.io/badge/Portfolio-Praveen_Raj-0F172A)](https://praveenraj9623-sketch.github.io/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/praveenraj9623-sketch/retail-demand-anomaly-intelligence)

---

## What is This Project?

This project analyzes retail transaction data to detect demand patterns, forecast sales, identify anomalies, segment customers, discover product associations, and generate business recommendations through a Streamlit dashboard.

**Core outcome:** retail transactions -> cleaning -> SQL analytics -> forecasting -> anomaly detection -> segmentation -> recommendations -> dashboard.

---

## System Architecture

```mermaid
flowchart TD
    A["Retail Transactions<br/>Online Retail dataset or upload"] --> B["Data Loader"]
    B --> C["Preprocessing<br/>cleaning and feature creation"]
    C --> D["DuckDB SQL Analytics"]
    C --> E["Demand Forecasting"]
    C --> F["Anomaly Detection"]
    C --> G["Customer Segmentation"]
    C --> H["Market Basket Analysis"]
    E --> I["Explainability + Recommendations"]
    F --> I
    G --> I
    H --> I
    I --> J["Streamlit Dashboard"]
```

---

## Tech Stack

| Category | Tools & Libraries |
|---|---|
| Data Processing | Pandas, NumPy, OpenPyXL |
| SQL Analytics | DuckDB |
| Forecasting / ML | scikit-learn, XGBoost |
| Association Rules | mlxtend |
| Explainability | SHAP |
| Visualization | Streamlit, Plotly, Matplotlib |
| Optional Deep Learning | LSTM module via local full requirements |

---

## Main Modules

| Module | Purpose |
|---|---|
| `src/data_loader.py` | Load sample or uploaded retail data |
| `src/preprocessing.py` | Clean and prepare transactional fields |
| `src/sql_analytics.py` | DuckDB-powered SQL insights |
| `src/forecasting.py` | Demand forecasting logic |
| `src/anomaly.py` | Anomaly detection |
| `src/clustering.py` | Customer segmentation |
| `src/association_rules.py` | Market basket analysis |
| `src/explainability.py` | SHAP and model interpretation |
| `src/recommendations.py` | Business recommendations |
| `app.py` | Streamlit app |

---

## Quick Start

```bash
git clone https://github.com/praveenraj9623-sketch/retail-demand-anomaly-intelligence.git
cd retail-demand-anomaly-intelligence
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The local dashboard opens at:

```text
http://localhost:8501
```

---

## Dataset

The project is designed around online retail transaction data and supports sample or uploaded files. A common public source is the UCI Online Retail dataset:

https://archive.ics.uci.edu/dataset/352/online+retail

---

## Project Structure

```text
retail-demand-anomaly-intelligence/
|-- app.py
|-- requirements.txt
|-- requirements-full-local.txt
|-- runtime.txt
|-- data/
|-- screenshots/
`-- src/
    |-- anomaly.py
    |-- association_rules.py
    |-- clustering.py
    |-- data_loader.py
    |-- explainability.py
    |-- forecasting.py
    |-- preprocessing.py
    |-- recommendations.py
    `-- sql_analytics.py
```

---

## Limitations

- Forecast quality depends on historical coverage and seasonality.
- Uploaded datasets must contain compatible retail transaction columns.
- Optional LSTM workflow may require heavier local dependencies.

---

## Future Improvements

- Add scheduled data refresh.
- Add store and SKU-level forecasting.
- Add inventory optimization recommendations.
- Add model monitoring for anomaly thresholds.

---

## Author

Built by **Praveen Raj A**

- Portfolio: https://praveenraj9623-sketch.github.io/
- LinkedIn: https://www.linkedin.com/in/praveen-raj-a-b05abb2a3/
- GitHub: https://github.com/praveenraj9623-sketch
- Repository: https://github.com/praveenraj9623-sketch/retail-demand-anomaly-intelligence
- Live App: https://retail-demand-anomaly-intelligence-tnhaqdfh4k8vqz6e6ybcqu.streamlit.app/
