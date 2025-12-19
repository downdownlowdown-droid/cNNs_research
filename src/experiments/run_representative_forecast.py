"""
Quick representative-level forecasting experiment.
- Uses existing metrics_full_labeled.parquet with class_primary.
- Selects representative series per market/class (typical/weak/extreme).
- Runs all models with fixed configs on log-returns, horizons [1,5], K=5 roll points.
- Saves detailed predictions and aggregated metrics, with checkpoints for resumability.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.features.series_classification import add_rule_based_labels  # reuse helpers if needed
from src.models import (
    VanillaMLP,
    ChaoticMLP,
    ChaoticLogisticNet,
    LSTMForecast,
    LSTMForecastChaotic,
    ESN,
)
from src.models.transient_esn import TransientChaoticESN


@dataclass
class Config:
    metrics_path: Path = Path(r"C:\Users\Дмитрий\Desktop\база\ИТМО\Курсовая_cNNs\cNNs_proj\data\processed\metrics_full_labeled.parquet")
    ru_dir: Path = Path(r"C:\Users\Дмитрий\Desktop\база\ИТМО\Курсовая_cNNs\cNNs_proj\data\raw\ru\D1")
    us_dir: Path = Path(r"C:\Users\Дмитрий\Desktop\база\ИТМО\Курсовая_cNNs\cNNs_proj\data\raw\us\Stocks")
    out_dir: Path = Path("artifacts/experiments")
    horizons: Tuple[int, ...] = (1, 5)
    lookback: int = 64
    window_train: int = 1024
    min_train: int = 512
    max_epochs: int = 15
    patience: int = 3
    K: int = 5
    seed: int = 42
    multi_horizon_mode: str = "direct"  # or "iterated"


def load_metrics(cfg: Config) -> pd.DataFrame:
    path = cfg.metrics_path
    if not path.exists():
        raise FileNotFoundError(f"metrics file not found at {path}")
    df = pd.read_parquet(path)
    return df


def numeric_features(df: pd.DataFrame) -> List[str]:
    exclude = {"market", "ticker", "series_id", "class_primary", "predictability_bin", "tags", "file_path", "freq",
               "date_start", "date_end"}
    num_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    keep = []
    for c in num_cols:
        if df[c].isna().mean() <= 0.3:
            keep.append(c)
    return keep


def select_key_metrics(columns: List[str], primary: str) -> List[str]:
    mapping = {
        "complex_chaotic_like": ["perm_entropy", "entropy", "lz_complexity", "complexity", "chaos_score", "-predictability_score"],
        "heavy_tail": ["heavy_tail_score", "kurtosis", "excess_kurtosis", "tailness"],
        "persistent_trending": ["predictability_score", "memory_score", "trend_score", "hurst_H"],
        "mean_reverting_or_short_memory": ["mean_reversion_score", "short_memory_score", "-memory_score", "-integrated_acf"],
        "mixed": [],
    }
    keys = mapping.get(primary, [])
    selected = []
    for k in keys:
        if k.startswith("-"):
            base = k[1:]
            if base in columns:
                selected.append(k)
        else:
            if k in columns:
                selected.append(k)
    return selected


def select_representatives(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    reps = []
    feats_all = numeric_features(df)
    for (mkt, cls), sub in df[df["class_primary"] != "unclassified"].groupby(["market", "class_primary"]):
        if len(sub) == 0:
            continue
        feats = [f for f in feats_all if f in sub.columns]
        if not feats:
            continue
        # z-score
        sub_z = sub[feats].apply(lambda s: (s - s.mean()) / (s.std(ddof=1) if s.std(ddof=1) != 0 else 1), axis=0)
        centroid = sub_z.mean(axis=0)
        dist = np.sqrt(((sub_z - centroid) ** 2).sum(axis=1))
        sub = sub.assign(distance_to_centroid=dist)
        keys = select_key_metrics(feats, cls)
        if keys:
            # handle negated keys
            strength_cols = []
            for k in keys:
                if k.startswith("-"):
                    base = k[1:]
                    if base in sub_z.columns:
                        strength_cols.append(-sub_z[base])
                else:
                    if k in sub_z.columns:
                        strength_cols.append(sub_z[k])
            if strength_cols:
                strength = pd.concat(strength_cols, axis=1).mean(axis=1)
            else:
                strength = pd.Series(0, index=sub.index)
        else:
            strength = pd.Series(0, index=sub.index)
        sub = sub.assign(class_strength_score=strength)
        sub = sub.sort_values("distance_to_centroid")
        roles = []
        if len(sub) >= 3:
            typical_idx = sub.index[0]
            extreme_idx = sub.sort_values("class_strength_score", ascending=False).index[0]
            weak_idx = sub.sort_values("class_strength_score", ascending=True).index[0]
            selected = []
            for idx, role in [(typical_idx, "typical"), (weak_idx, "weak_member"), (extreme_idx, "extreme")]:
                if idx in selected:
                    continue
                row = sub.loc[idx]
                reps.append(
                    {
                        "market": mkt,
                        "ticker": row["series_id"] if "series_id" in row else row.get("ticker", ""),
                        "class_primary": cls,
                        "role": role,
                        "class_strength_score": row["class_strength_score"],
                        "distance_to_centroid": row["distance_to_centroid"],
                        "file_path": row.get("file_path", ""),
                    }
                )
                selected.append(idx)
        else:
            for idx in sub.index:
                row = sub.loc[idx]
                reps.append(
                    {
                        "market": mkt,
                        "ticker": row["series_id"] if "series_id" in row else row.get("ticker", ""),
                        "class_primary": cls,
                        "role": "typical",
                        "class_strength_score": row["class_strength_score"],
                        "distance_to_centroid": row["distance_to_centroid"],
                        "file_path": row.get("file_path", ""),
                    }
                )
    reps_df = pd.DataFrame(reps)
    out_rep = cfg.out_dir / "selected_representatives.parquet"
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    reps_df.to_parquet(out_rep, index=False)
    print("Saved representatives:", out_rep, "rows", len(reps_df))
    return reps_df


def load_returns(row: pd.Series, cfg: Config) -> np.ndarray:
    path = Path(row["file_path"])
    if not path.exists():
        raise FileNotFoundError(path)
    if row["market"] == "ru":
        df = pd.read_csv(path)
        date_col = "datetime" if "datetime" in df.columns else None
        price_col = "close"
    else:
        df = pd.read_csv(path)
        date_col = "Date" if "Date" in df.columns else None
        price_col = "Close"
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.sort_values(date_col)
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    prices = df[price_col].replace([np.inf, -np.inf], np.nan).dropna()
    prices = prices[prices > 0]
    returns = np.log(prices.values[1:] / prices.values[:-1])
    returns = returns[np.isfinite(returns)]
    return returns


def make_roll_points(T: int, cfg: Config) -> List[int]:
    qs = [0.6, 0.7, 0.8, 0.9, 0.95]
    points = sorted({int(q * T) for q in qs})
    return [p for p in points if p >= cfg.min_train]


def make_dataset(r: np.ndarray, end_idx: int, cfg: Config, horizon: int):
    train_end = end_idx
    train_start = max(0, train_end - cfg.window_train)
    train = r[train_start:train_end]
    if len(train) < cfg.min_train:
        return None
    X = []
    y = []
    for t in range(len(train) - cfg.lookback - horizon + 1):
        X.append(train[t : t + cfg.lookback])
        y.append(train[t + cfg.lookback + horizon - 1])
    if len(X) == 0:
        return None
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    # test point
    if train_end + horizon > len(r):
        return None
    X_test = r[train_end - cfg.lookback : train_end]
    y_true = r[train_end + horizon - 1]
    return X, y, X_test.reshape(1, -1), y_true, train_start, train_end


def mae(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.mean(np.abs(a - b)))


def rmse(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def directional_accuracy(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.mean(np.sign(a) == np.sign(b)))


class NaiveLast:
    def predict(self, X):
        return np.repeat(X[:, -1], 1)


def fit_predict(model_name: str, window: int, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, cfg: Config, device: torch.device):
    if model_name == "NaiveLast":
        return np.array([X_test[0, -1]], dtype=np.float32)
    if model_name == "VanillaMLP":
        model = VanillaMLP(input_size=window, hidden_size=128)
        return train_torch_model(model, X_train, y_train, X_test, cfg, device)
    if model_name == "ChaoticMLP":
        model = ChaoticMLP(input_size=window, hidden_size=64, r=3.8)
        return train_torch_model(model, X_train, y_train, X_test, cfg, device)
    if model_name == "ChaoticLogisticNet":
        model = ChaoticLogisticNet(window_size=window, hidden_size=64, r_min=2.6, r_max=3.2, beta=0.1, train_r=False)
        return train_torch_model(model, X_train, y_train, X_test, cfg, device)
    if model_name == "LSTMForecast":
        model = LSTMForecast(input_size=1, hidden_size=64, num_layers=2, dropout=0.1)
        return train_torch_model(model, X_train[..., None], y_train, X_test[..., None], cfg, device, lstm=True)
    if model_name == "LSTMForecastChaotic":
        model = LSTMForecastChaotic(input_size=1, hidden_size=64, num_layers=2, dropout=0.1, r=3.9)
        return train_torch_model(model, X_train[..., None], y_train, X_test[..., None], cfg, device, lstm=True)
    if model_name == "ChaoticESN":
        model = ESN(n_inputs=1, n_reservoir=200, spectral_radius=1.5, input_scale=0.1, leak_rate=1.0, ridge_alpha=1e-4, seed=cfg.seed)
        model.fit(X_train, y_train.reshape(-1, 1))
        pred = model.predict(X_test)
        return np.array([pred[0, 0]])
    if model_name == "TransientChaoticESN":
        model = TransientChaoticESN(n_inputs=1, n_reservoir=200, spectral_radius=1.5, input_scale=0.1, leak_rate=1.0, ridge_alpha=1e-4, g_start=1.5, g_end=0.9, seed=cfg.seed)
        model.fit(X_train, y_train.reshape(-1, 1))
        pred = model.predict(X_test)
        return np.array([pred[0, 0]])
    raise ValueError(model_name)


def train_torch_model(model, X_train, y_train, X_test, cfg: Config, device: torch.device, lstm: bool = False):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()
    Xtr = torch.tensor(X_train, dtype=torch.float32, device=device)
    ytr = torch.tensor(y_train, dtype=torch.float32, device=device)
    best = math.inf
    patience = cfg.patience
    for epoch in range(cfg.max_epochs):
        model.train()
        opt.zero_grad()
        pred = model(Xtr).squeeze(-1)
        loss = loss_fn(pred, ytr)
        loss.backward()
        opt.step()
        if loss.item() < best - 1e-6:
            best = loss.item()
            patience = cfg.patience
        else:
            patience -= 1
        if patience <= 0:
            break
    model.eval()
    with torch.no_grad():
        Xt = torch.tensor(X_test, dtype=torch.float32, device=device)
        pred = model(Xt).squeeze(-1).cpu().numpy()
    return pred


def aggregate_metrics(pred_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # by series
    series_cols = ["market", "ticker", "class_primary", "role", "model", "horizon"]
    agg_funcs = {
        "abs_error": "mean",
        "sq_error": "mean",
        "sign_hit": "mean",
        "mase": "mean",
        "roll_id": "count",
    }
    ser = pred_df.groupby(series_cols).agg(agg_funcs).reset_index()
    ser = ser.rename(columns={"abs_error": "MAE", "sq_error": "MSE", "sign_hit": "DA", "mase": "MASE", "roll_id": "n_rolls"})
    ser["RMSE"] = np.sqrt(ser["MSE"])
    ser = ser.drop(columns=["MSE"])
    # by class
    cls_cols = ["market", "class_primary", "role", "model", "horizon"]
    cls = ser.groupby(cls_cols)[["MAE", "RMSE", "DA", "MASE"]].median().reset_index()
    # wins table by (market,class_primary,role,horizon)
    wins_rows = []
    for (mkt, cls_name, role, h), g in ser.groupby(["market", "class_primary", "role", "horizon"]):
        best = g.sort_values("MASE").iloc[0]
        wins_rows.append({"market": mkt, "class_primary": cls_name, "role": role, "horizon": h, "best_model": best["model"], "best_MASE": best["MASE"]})
    wins = pd.DataFrame(wins_rows)
    return ser, cls, wins


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_path", type=Path, default=Config.metrics_path)
    parser.add_argument("--out_dir", type=Path, default=Config.out_dir)
    parser.add_argument("--n_jobs", type=int, default=1)
    parser.add_argument("--multi_horizon_mode", type=str, default="direct", choices=["direct", "iterated"])
    args = parser.parse_args(argv)

    cfg = Config(metrics_path=args.metrics_path, out_dir=args.out_dir, multi_horizon_mode=args.multi_horizon_mode)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CUDA available:", torch.cuda.is_available(), "device:", device)

    df_metrics = load_metrics(cfg)
    reps = select_representatives(df_metrics, cfg)

    pred_rows = []
    done_path = cfg.out_dir / "checkpoints" / "done_series.json"
    done_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if done_path.exists():
        done = set(json.loads(done_path.read_text(encoding="utf-8")))
        print("Loaded done count:", len(done))

    total = len(reps)
    models = ["NaiveLast", "VanillaMLP", "ChaoticMLP", "ChaoticLogisticNet", "LSTMForecast", "LSTMForecastChaotic", "ChaoticESN", "TransientChaoticESN"]
    for idx, rep in enumerate(tqdm(reps.itertuples(index=False), total=total, desc="series")):
        key = f"{rep.market}|{rep.ticker}"
        if key in done:
            continue
        try:
            r = load_returns(pd.Series(rep._asdict()), cfg)
        except Exception as e:
            print("Load error", key, e)
            done.add(key)
            done_path.write_text(json.dumps(list(done)))
            continue
        if len(r) < cfg.min_train + cfg.lookback + max(cfg.horizons):
            done.add(key)
            done_path.write_text(json.dumps(list(done)))
            continue
        roll_points = make_roll_points(len(r), cfg)
        for roll_id, t_end in enumerate(roll_points):
            for h in cfg.horizons:
                ds = make_dataset(r, t_end, cfg, horizon=h)
                if ds is None:
                    continue
                X_tr, y_tr, X_te, y_true, train_start, train_end = ds
                naive_pred = np.array([X_te[0, -1]])
                mae_naive = mae(y_true, naive_pred)
                mase_denom = mae_naive + 1e-12
                for model_name in models:
                    try:
                        y_pred = fit_predict(model_name, cfg.lookback, X_tr, y_tr, X_te, cfg, device)
                    except Exception as e:
                        y_pred = np.array([np.nan])
                    if y_pred.shape[0] != 1:
                        y_pred = np.array([y_pred.flatten()[0]])
                    abs_err = float(abs(y_true - y_pred[0]))
                    sq_err = float((y_true - y_pred[0]) ** 2)
                    da = float(np.sign(y_true) == np.sign(y_pred[0]))
                    mase_val = abs_err / mase_denom
                    pred_rows.append(
                        {
                            "market": rep.market,
                            "ticker": rep.ticker,
                            "class_primary": rep.class_primary,
                            "role": rep.role,
                            "model": model_name,
                            "horizon": h,
                            "roll_id": roll_id,
                            "train_end_idx": train_end,
                            "y_true": float(y_true),
                            "y_pred": float(y_pred[0]),
                            "abs_error": abs_err,
                            "sq_error": sq_err,
                            "sign_hit": da,
                            "mase": mase_val,
                            "train_size": len(X_tr),
                            "device": str(device),
                        }
                    )
        done.add(key)
        done_path.write_text(json.dumps(list(done)))
    if len(pred_rows) >= 100:
            pd.DataFrame(pred_rows).to_parquet(cfg.out_dir / "predictions_long_checkpoint.parquet", index=False)

    pred_df = pd.DataFrame(pred_rows)
    pred_path = cfg.out_dir / "predictions_long.parquet"
    pred_df.to_parquet(pred_path, index=False)
    print("Saved predictions:", pred_path, "rows", len(pred_df))

    ser, cls, wins = aggregate_metrics(pred_df)
    ser.to_parquet(cfg.out_dir / "metrics_by_series.parquet", index=False)
    cls.to_parquet(cfg.out_dir / "metrics_by_class.parquet", index=False)
    wins.to_parquet(cfg.out_dir / "wins_table.parquet", index=False)
    print("Saved aggregates to", cfg.out_dir)


if __name__ == "__main__":
    main()
