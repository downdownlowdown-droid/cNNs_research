from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset


def load_series(path, price_col: str = 'close', date_col: str = 'datetime'):
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    series = df[price_col].astype(np.float32)
    dates = df[date_col]
    return series, dates


def normalize_by_train(series: pd.Series, train_frac: float = 0.7):
    values = series.values.astype(np.float32)
    n_train = int(len(values) * train_frac)
    train_values = values[:n_train]
    mean = float(train_values.mean())
    std = float(train_values.std())
    if std == 0:
        std = 1.0
    series_norm = (series - mean) / std
    return series_norm, mean, std


def create_windows_array(values, window: int, horizon: int):
    X, y = [], []
    for i in range(len(values) - window - horizon + 1):
        X.append(values[i : i + window])
        y.append(values[i + window : i + window + horizon])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def split_train_val_test(X, y, train_frac: float = 0.7, val_frac: float = 0.15):
    n = len(X)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def prepare_time_series(
    path,
    price_col: str = 'close',
    date_col: str = 'datetime',
    window: int = 50,
    horizon: int = 1,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    normalize_on_train: bool = True,
):
    series, dates = load_series(path, price_col=price_col, date_col=date_col)
    if normalize_on_train:
        series_norm, mean, std = normalize_by_train(series, train_frac=train_frac)
    else:
        values = series.values.astype(np.float32)
        mean = float(values.mean())
        std = float(values.std()) or 1.0
        series_norm = (series - mean) / std
    values_norm = series_norm.values.astype(np.float32)
    X, y = create_windows_array(values_norm, window=window, horizon=horizon)
    splits = split_train_val_test(X, y, train_frac=train_frac, val_frac=val_frac)
    return splits, mean, std, dates


def make_loaders(
    X_train,
    y_train,
    X_val,
    y_val,
    batch_size: int = 64,
    shuffle_train: bool = True,
):
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.squeeze(-1), dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val.squeeze(-1), dtype=torch.float32)
    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds = TensorDataset(X_val_t, y_val_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle_train)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
