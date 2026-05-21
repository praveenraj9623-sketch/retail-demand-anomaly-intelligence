import pandas as pd


def validate_columns(df: pd.DataFrame) -> list:
    required = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
    return [c for c in required if c not in df.columns]


def clean_retail_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    missing = validate_columns(df)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["Description"] = df["Description"].astype(str).str.strip()
    df["Country"] = df["Country"].astype(str).str.strip()

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")

    df = df.dropna(subset=["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice"])
    df = df[~df["InvoiceNo"].str.upper().str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df[df["Description"].str.lower() != "nan"]

    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    df["Date"] = pd.to_datetime(df["InvoiceDate"].dt.date)
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["Day"] = df["InvoiceDate"].dt.day
    df["DayOfWeek"] = df["InvoiceDate"].dt.dayofweek
    df["WeekOfYear"] = df["InvoiceDate"].dt.isocalendar().week.astype(int)
    df["Hour"] = df["InvoiceDate"].dt.hour

    return df.reset_index(drop=True)


def build_kpi_summary(df: pd.DataFrame) -> dict:
    total_revenue = float(df["Revenue"].sum())
    total_orders = int(df["InvoiceNo"].nunique())
    total_customers = int(df["CustomerID"].nunique(dropna=True))
    total_products = int(df["StockCode"].nunique())
    avg_order_value = total_revenue / total_orders if total_orders else 0

    return {
        "Total Revenue": total_revenue,
        "Total Orders": total_orders,
        "Total Customers": total_customers,
        "Total Products": total_products,
        "Average Order Value": avg_order_value,
    }
