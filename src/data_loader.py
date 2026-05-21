import io
import numpy as np
import pandas as pd

from src.config import COLUMN_ALIASES


def normalize_column_name(col: str) -> str:
    clean = str(col).strip().lower().replace(" ", "").replace("-", "").replace(".", "")
    return COLUMN_ALIASES.get(clean, str(col).strip())


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [normalize_column_name(c) for c in df.columns]
    return df


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    data = uploaded_file.read()

    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(data), encoding_errors="ignore")
    elif name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(io.BytesIO(data))
    else:
        raise ValueError("Unsupported file type. Please upload CSV or Excel file.")

    return standardize_columns(df)


def generate_sample_retail_data(n_invoices: int = 1200, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    products = [
        ("P001", "White Ceramic Mug"),
        ("P002", "Vintage Tea Cup"),
        ("P003", "Gift Wrap Set"),
        ("P004", "Scented Candle"),
        ("P005", "Wooden Photo Frame"),
        ("P006", "Decorative Cushion"),
        ("P007", "Kitchen Storage Jar"),
        ("P008", "Handmade Notebook"),
        ("P009", "LED Table Lamp"),
        ("P010", "Christmas Ornament"),
        ("P011", "Glass Water Bottle"),
        ("P012", "Cotton Tote Bag"),
    ]

    countries = ["United Kingdom", "Germany", "France", "Netherlands", "Spain", "Portugal", "Australia"]
    customers = np.arange(10001, 10351)
    start_date = pd.Timestamp("2023-01-01")
    rows = []

    for i in range(n_invoices):
        invoice_no = f"{500000 + i}"
        invoice_date = start_date + pd.Timedelta(days=int(rng.integers(0, 365)))
        invoice_date = invoice_date + pd.Timedelta(hours=int(rng.integers(8, 22)))
        customer_id = int(rng.choice(customers))
        country = str(rng.choice(countries, p=[0.68, 0.08, 0.07, 0.05, 0.05, 0.03, 0.04]))

        basket_size = int(rng.integers(1, 6))
        chosen = rng.choice(len(products), size=basket_size, replace=False)

        for idx in chosen:
            stock_code, desc = products[idx]
            base_qty = int(rng.integers(1, 8))

            if "Christmas" in desc and invoice_date.month in [10, 11, 12]:
                base_qty += int(rng.integers(4, 14))

            if rng.random() < 0.012:
                base_qty *= int(rng.integers(8, 18))

            unit_price = round(float(rng.uniform(1.5, 25.0)), 2)

            rows.append(
                {
                    "InvoiceNo": invoice_no,
                    "StockCode": stock_code,
                    "Description": desc,
                    "Quantity": base_qty,
                    "InvoiceDate": invoice_date,
                    "UnitPrice": unit_price,
                    "CustomerID": customer_id,
                    "Country": country,
                }
            )

    return pd.DataFrame(rows)
