import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


def run_lstm_forecast(daily: pd.DataFrame, target: str = "Revenue", lookback: int = 14, epochs: int = 5):
    """
    Optional TensorFlow/Keras LSTM module.
    Works only if tensorflow is installed locally.
    """
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
    except Exception as e:
        return None, {
            "Status": "TensorFlow/Keras not installed",
            "Message": "Install requirements-full-local.txt to run the LSTM module locally.",
            "Error": str(e),
        }

    series = daily[target].values.reshape(-1, 1)

    if len(series) <= lookback + 10:
        return None, {
            "Status": "Not enough data",
            "Message": "Need more time-series data to train LSTM.",
        }

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series)

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i, 0])
        y.append(scaled[i, 0])

    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    model = Sequential(
        [
            LSTM(32, return_sequences=False, input_shape=(lookback, 1)),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )

    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train, y_train, epochs=epochs, batch_size=16, verbose=0)

    preds_scaled = model.predict(X_test, verbose=0)
    preds = scaler.inverse_transform(preds_scaled).flatten()
    actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    metrics = {
        "Status": "Success",
        "MAE": float(mean_absolute_error(actual, preds)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, preds))),
        "Epochs": epochs,
        "Lookback": lookback,
    }

    result_df = pd.DataFrame(
        {
            "Actual": actual,
            "Predicted": preds,
        }
    )

    return result_df, metrics
