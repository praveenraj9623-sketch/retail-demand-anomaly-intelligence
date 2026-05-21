from typing import List, Tuple
import pandas as pd


def aggregate_daily_demand(df: pd.DataFrame, target: str = "Revenue") -> pd.DataFrame:
    daily = (
        df.groupby("Date")
        .agg(
            Revenue=("Revenue", "sum"),
            Quantity=("Quantity", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
        )
        .reset_index()
        .sort_values("Date")
    )

    full_dates = pd.date_range(daily["Date"].min(), daily["Date"].max(), freq="D")
    daily = daily.set_index("Date").reindex(full_dates).fillna(0).rename_axis("Date").reset_index()

    daily["DayOfWeek"] = daily["Date"].dt.dayofweek
    daily["Month"] = daily["Date"].dt.month
    daily["WeekOfYear"] = daily["Date"].dt.isocalendar().week.astype(int)

    return daily


def create_supervised_features(daily: pd.DataFrame, target: str = "Revenue", lags: List[int] = None) -> pd.DataFrame:
    if lags is None:
        lags = [1, 2, 3, 7, 14]

    data = daily.copy()

    for lag in lags:
        data[f"{target}_lag_{lag}"] = data[target].shift(lag)

    data[f"{target}_rolling_7"] = data[target].shift(1).rolling(7).mean()
    data[f"{target}_rolling_14"] = data[target].shift(1).rolling(14).mean()
    data[f"{target}_rolling_std_7"] = data[target].shift(1).rolling(7).std()

    return data.dropna().reset_index(drop=True)


def prepare_forecasting_data(df: pd.DataFrame, target: str = "Revenue") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, List[str]]:
    daily = aggregate_daily_demand(df, target=target)
    supervised = create_supervised_features(daily, target=target)

    feature_cols = [
        c for c in supervised.columns
        if c not in ["Date", "Revenue", "Quantity", "Orders", "Customers"]
    ]

    X = supervised[feature_cols]
    y = supervised[target]

    return daily, supervised, X, y, feature_cols


def build_rfm_features(df: pd.DataFrame) -> pd.DataFrame:
    customer_df = df.dropna(subset=["CustomerID"]).copy()
    if customer_df.empty:
        return pd.DataFrame(columns=["CustomerID", "Recency", "Frequency", "Monetary"])

    reference_date = customer_df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        customer_df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
        .reset_index()
    )

    return rfm
