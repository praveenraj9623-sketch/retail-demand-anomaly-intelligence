import pandas as pd
from sklearn.ensemble import IsolationForest
from src.features import aggregate_daily_demand


def detect_sales_anomalies(df: pd.DataFrame, contamination: float = 0.03) -> pd.DataFrame:
    daily = aggregate_daily_demand(df)

    features = daily[["Revenue", "Quantity", "Orders", "Customers"]].copy()

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    )

    daily["AnomalyFlag"] = model.fit_predict(features)
    daily["AnomalyScore"] = model.decision_function(features)
    daily["IsAnomaly"] = daily["AnomalyFlag"].map({1: "Normal", -1: "Anomaly"})

    return daily
