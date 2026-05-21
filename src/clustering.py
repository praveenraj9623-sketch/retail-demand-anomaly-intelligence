import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from src.features import build_rfm_features


def segment_customers(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    rfm = build_rfm_features(df)

    if len(rfm) < n_clusters:
        rfm["Cluster"] = 0
        rfm["Segment"] = "General"
        return rfm

    features = rfm[["Recency", "Frequency", "Monetary"]]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    rfm["Cluster"] = model.fit_predict(X_scaled)

    cluster_summary = (
        rfm.groupby("Cluster")
        .agg(
            AvgRecency=("Recency", "mean"),
            AvgFrequency=("Frequency", "mean"),
            AvgMonetary=("Monetary", "mean"),
        )
        .reset_index()
    )

    high_value_cluster = cluster_summary.sort_values("AvgMonetary", ascending=False).iloc[0]["Cluster"]
    frequent_cluster = cluster_summary.sort_values("AvgFrequency", ascending=False).iloc[0]["Cluster"]
    inactive_cluster = cluster_summary.sort_values("AvgRecency", ascending=False).iloc[0]["Cluster"]

    def label_segment(row):
        if row["Cluster"] == high_value_cluster:
            return "High Value Customers"
        if row["Cluster"] == frequent_cluster:
            return "Frequent Buyers"
        if row["Cluster"] == inactive_cluster:
            return "At-Risk / Inactive Customers"
        return "Regular Customers"

    rfm["Segment"] = rfm.apply(label_segment, axis=1)

    return rfm
