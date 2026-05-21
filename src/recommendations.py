import pandas as pd


def build_business_recommendations(kpis: dict, anomaly_df=None, segment_df=None) -> list:
    recommendations = []

    revenue = kpis.get("Total Revenue", 0)
    orders = kpis.get("Total Orders", 0)
    avg_order_value = kpis.get("Average Order Value", 0)

    recommendations.append(
        f"Total revenue is {revenue:,.2f} across {orders:,} orders. Track high-revenue products for inventory planning."
    )

    recommendations.append(
        f"Average order value is {avg_order_value:,.2f}. Increase cross-sell opportunities to improve basket value."
    )

    if anomaly_df is not None and not anomaly_df.empty:
        anomaly_count = int((anomaly_df["IsAnomaly"] == "Anomaly").sum())
        recommendations.append(
            f"{anomaly_count} anomalous sales days were detected. Review these dates for stockouts, promotions, data errors, or unusual demand spikes."
        )

    if segment_df is not None and not segment_df.empty:
        segment_counts = segment_df["Segment"].value_counts().to_dict()
        recommendations.append(
            f"Customer segmentation identified groups such as {', '.join(segment_counts.keys())}. Use these groups for targeted marketing and retention."
        )

    recommendations.append(
        "Use forecasting outputs to plan stock levels and reduce overstock or stockout risk."
    )

    return recommendations
