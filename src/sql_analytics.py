from typing import Dict
import duckdb
import pandas as pd


def run_sql_query(df: pd.DataFrame, query: str) -> pd.DataFrame:
    con = duckdb.connect(database=":memory:")
    con.register("retail", df)
    result = con.execute(query).df()
    con.close()
    return result


def get_sql_reports(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    reports = {}

    reports["Monthly Revenue"] = run_sql_query(
        df,
        """
        SELECT 
            Year,
            Month,
            ROUND(SUM(Revenue), 2) AS TotalRevenue,
            SUM(Quantity) AS TotalQuantity,
            COUNT(DISTINCT InvoiceNo) AS Orders
        FROM retail
        GROUP BY Year, Month
        ORDER BY Year, Month
        """
    )

    reports["Top Products"] = run_sql_query(
        df,
        """
        SELECT 
            Description,
            ROUND(SUM(Revenue), 2) AS Revenue,
            SUM(Quantity) AS QuantitySold,
            COUNT(DISTINCT InvoiceNo) AS Orders
        FROM retail
        GROUP BY Description
        ORDER BY Revenue DESC
        LIMIT 15
        """
    )

    reports["Country Revenue"] = run_sql_query(
        df,
        """
        SELECT 
            Country,
            ROUND(SUM(Revenue), 2) AS Revenue,
            COUNT(DISTINCT InvoiceNo) AS Orders,
            COUNT(DISTINCT CustomerID) AS Customers
        FROM retail
        GROUP BY Country
        ORDER BY Revenue DESC
        LIMIT 15
        """
    )

    reports["Customer Value"] = run_sql_query(
        df,
        """
        SELECT 
            CustomerID,
            ROUND(SUM(Revenue), 2) AS Revenue,
            COUNT(DISTINCT InvoiceNo) AS Orders,
            SUM(Quantity) AS QuantityPurchased
        FROM retail
        WHERE CustomerID IS NOT NULL
        GROUP BY CustomerID
        ORDER BY Revenue DESC
        LIMIT 15
        """
    )

    return reports
