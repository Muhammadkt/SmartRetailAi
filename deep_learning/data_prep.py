

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def create_sequences(data, seq_length=7):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

def prepare_lstm_data(parquet_path):
    df = pd.read_parquet(parquet_path)

    # Sort for time series
    df = df.sort_values("date")

    sales = df["sales"].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    sales_scaled = scaler.fit_transform(sales)

    X, y = create_sequences(sales_scaled)

    return X, y, scaler




