import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None


def train_xgboost_forecaster(X: pd.DataFrame, y: pd.Series):
    """
    Uses a time-based 80/20 split.
    We do not shuffle because demand forecasting should respect time order.
    """
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    if XGBRegressor is not None:
        model = XGBRegressor(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
        )
        model_name = "XGBoost Regressor"
    else:
        model = RandomForestRegressor(n_estimators=200, random_state=42)
        model_name = "Random Forest Regressor fallback"

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = {
        "Model": model_name,
        "Split Strategy": "Time-based 80/20 split without shuffling",
        "MAE": float(mean_absolute_error(y_test, preds)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
        "R2": float(r2_score(y_test, preds)) if len(y_test) > 1 else 0.0,
    }

    return model, metrics, preds, y_test


def forecast_future(model, daily: pd.DataFrame, target: str, feature_cols: list, days: int = 14) -> pd.DataFrame:
    history = daily.copy()
    future_rows = []

    for _ in range(days):
        next_date = history["Date"].max() + pd.Timedelta(days=1)

        row = {
            "Date": next_date,
            "DayOfWeek": next_date.dayofweek,
            "Month": next_date.month,
            "WeekOfYear": int(next_date.isocalendar().week),
        }

        for lag in [1, 2, 3, 7, 14]:
            row[f"{target}_lag_{lag}"] = float(history[target].iloc[-lag]) if len(history) >= lag else float(history[target].mean())

        row[f"{target}_rolling_7"] = float(history[target].tail(7).mean())
        row[f"{target}_rolling_14"] = float(history[target].tail(14).mean())
        row[f"{target}_rolling_std_7"] = float(history[target].tail(7).std() or 0)

        X_future = pd.DataFrame([row])
        for col in feature_cols:
            if col not in X_future.columns:
                X_future[col] = 0

        y_pred = float(model.predict(X_future[feature_cols])[0])
        y_pred = max(y_pred, 0)

        row[target] = y_pred
        row["Revenue"] = y_pred if target == "Revenue" else 0
        row["Quantity"] = y_pred if target == "Quantity" else 0
        row["Orders"] = 0
        row["Customers"] = 0

        history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
        future_rows.append({"Date": next_date, f"Forecasted_{target}": y_pred})

    return pd.DataFrame(future_rows)


def train_svm_demand_classifier(X: pd.DataFrame, y: pd.Series):
    """
    Classifies high-demand vs low-demand days using SVM.
    Label is 1 if target value is above median, else 0.
    Evaluation includes Accuracy, Precision, Recall, F1-score, and ROC-AUC.
    """
    labels = (y > y.median()).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, shuffle=False
    )

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", probability=True, random_state=42)),
        ]
    )

    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probabilities = clf.predict_proba(X_test)[:, 1]

    try:
        roc_auc = float(roc_auc_score(y_test, probabilities))
    except Exception:
        roc_auc = 0.0

    metrics = {
        "Model": "SVM High-Demand Classifier",
        "Accuracy": float(accuracy_score(y_test, preds)),
        "Precision": float(precision_score(y_test, preds, zero_division=0)),
        "Recall": float(recall_score(y_test, preds, zero_division=0)),
        "F1-score": float(f1_score(y_test, preds, zero_division=0)),
        "ROC-AUC": roc_auc,
        "Split Strategy": "Time-based 80/20 split without shuffling",
    }

    report_dict = classification_report(
        y_test,
        preds,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report_dict).transpose().reset_index()
    report_df = report_df.rename(columns={"index": "Class"})

    return clf, metrics, report_df
