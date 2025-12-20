"""
Trajectory forecasting experiment on representative series.

Iterated (rollout from 1-step model) and direct control-point forecasts for horizons H in {5, 30, 100}.
Splits for each horizon are selected via K=3 roll points. Training: lookback=64, window_train=1024,
min_train=512, max_epochs=15, patience=3.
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

from src.experiments.run_representative_forecast import (
    Config as BaseCfg,
    select_representatives,
    load_returns,
    make_roll_points,
    make_dataset,
    fit_predict,
    mae,
    rmse,
)


@dataclass
class Config:
    metrics_path: Path = Path(r"C:\Users\Дмитрий\Desktop\база\ИТМО\Курсовая_cNNs\cNNs_proj\data\processed\metrics_full_labeled.parquet")
    reps_path: Path = Path("artifacts/experiments/selected_representatives.parquet")
    out_dir: Path = Path("artifacts/experiments_paths")
    horizons: Tuple[int, ...] = (5, 30, 100)
    lookback: int = 64
    window_train: int = 1024
    min_train: int = 512
    K: int = 3
    max_epochs: int = 15
    patience: int = 3
    seed: int = 42


def step_controls(H: int) -> List[int]:
    if H == 5:
        return list(range(1, 6))
    if H == 30:
        return [1, 5, 10, 20, 30]
    if H == 100:
        return [1, 5, 10, 20, 30, 50, 100]
    return [1, H]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=Config.out_dir)
    parser.add_argument("--horizons", type=str, default="5,30,100", help="Comma-separated horizons")
    parser.add_argument("--max_series", type=int, default=None)
    args = parser.parse_args(argv)

    horizons = tuple(int(h.strip()) for h in args.horizons.split(",") if h.strip())
    cfg = Config(out_dir=args.out_dir, horizons=horizons)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CUDA available:", torch.cuda.is_available(), "device:", device)

    if not cfg.metrics_path.exists():
        raise FileNotFoundError(f"metrics file not found at {cfg.metrics_path}")
    df_metrics = pd.read_parquet(cfg.metrics_path)
    if cfg.reps_path.exists():
        reps = pd.read_parquet(cfg.reps_path)
    else:
        reps = select_representatives(df_metrics, BaseCfg(metrics_path=cfg.metrics_path))
    if args.max_series is not None:
        reps = reps.head(args.max_series)
    print("Representatives:", len(reps))

    models = [
        "NaiveLast",
        "VanillaMLP",
        "ChaoticMLP",
        "ChaoticLogisticNet",
        "LSTMForecast",
        "LSTMForecastChaotic",
        "ChaoticESN",
        "TransientChaoticESN",
    ]

    out_dir = cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "predictions_paths_checkpoint.parquet"
    done_path = out_dir / "checkpoints" / "done_series.json"
    done_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if done_path.exists():
        done = set(json.loads(done_path.read_text(encoding="utf-8")))
        print("Loaded done count:", len(done))

    pred_rows: List[Dict] = []
    if ckpt_path.exists():
        try:
            pred_rows = pd.read_parquet(ckpt_path).to_dict(orient="records")
            print("Loaded checkpoint rows:", len(pred_rows))
        except Exception:
            pred_rows = []

    total = len(reps)
    for rep_idx, rep in enumerate(tqdm(reps.itertuples(index=False), total=total, desc="series"), 1):
        key = f"{rep.market}|{rep.ticker}"
        if key in done:
            continue
        print(f"[{rep_idx}/{total}] {key}")
        try:
            r = load_returns(pd.Series(rep._asdict()), BaseCfg())
        except Exception as e:
            print("Load error", key, e)
            done.add(key)
            done_path.write_text(json.dumps(list(done)))
            continue
        if len(r) < cfg.min_train + cfg.lookback + max(cfg.horizons):
            done.add(key)
            done_path.write_text(json.dumps(list(done)))
            continue
        roll_points = make_roll_points(len(r), BaseCfg(min_train=cfg.min_train, window_train=cfg.window_train))
        roll_points = roll_points[: cfg.K]
        for roll_id, t_end in enumerate(roll_points):
            print(f"  roll_id={roll_id}, train_end={t_end}")
            for H in cfg.horizons:
                print(f"    horizon={H}")
                if t_end + H > len(r):
                    continue
                true_future = r[t_end : t_end + H]
                # iterated
                ds1 = make_dataset(r, t_end, BaseCfg(lookback=cfg.lookback, window_train=cfg.window_train, min_train=cfg.min_train), horizon=1)
                if ds1 is None:
                    continue
                X_tr1, y_tr1, X_te1, _ytrue1, _ts, train_end = ds1
                for model_name in models:
                    try:
                        pred1 = fit_predict(model_name, cfg.lookback, X_tr1, y_tr1, X_te1, BaseCfg(max_epochs=cfg.max_epochs, patience=cfg.patience, seed=cfg.seed), device)
                    except Exception:
                        pred1 = np.array([np.nan])
                    path_pred = []
                    last_window = X_te1[0].copy()
                    for k in range(H):
                        if k == 0:
                            yk = pred1[0]
                        else:
                            X_in = last_window.reshape(1, -1)
                            try:
                                yk = fit_predict(model_name, cfg.lookback, X_tr1, y_tr1, X_in, BaseCfg(max_epochs=0, patience=0, seed=cfg.seed), device)[0]
                            except Exception:
                                yk = np.nan
                        path_pred.append(yk)
                        last_window = np.concatenate([last_window[1:], [yk]])
                    path_pred = np.array(path_pred)
                    cum_true = np.cumsum(true_future)
                    cum_pred = np.cumsum(path_pred)
                    for step, (yt, yp, ct, cp) in enumerate(zip(true_future, path_pred, cum_true, cum_pred), 1):
                        pred_rows.append(
                            {
                                "market": rep.market,
                                "ticker": rep.ticker,
                                "class_primary": rep.class_primary,
                                "role": rep.role,
                                "model": model_name,
                                "mode": "iterated",
                                "horizon_total": H,
                                "step": step,
                                "roll_id": roll_id,
                                "train_end_idx": train_end,
                                "y_true": float(yt),
                                "y_pred": float(yp),
                                "cum_true": float(ct),
                                "cum_pred": float(cp),
                                "mae": float(abs(yt - yp)),
                                "rmse": float((yt - yp) ** 2),
                            }
                        )
                # direct control steps
                steps = step_controls(H)
                for step in steps:
                    ds_k = make_dataset(r, t_end, BaseCfg(lookback=cfg.lookback, window_train=cfg.window_train, min_train=cfg.min_train), horizon=step)
                    if ds_k is None:
                        continue
                    X_trk, y_trk, X_tek, y_true_k, _ts, train_end = ds_k
                    for model_name in models:
                        try:
                            y_pred_k = fit_predict(model_name, cfg.lookback, X_trk, y_trk, X_tek, BaseCfg(max_epochs=cfg.max_epochs, patience=cfg.patience, seed=cfg.seed), device)[0]
                        except Exception:
                            y_pred_k = np.nan
                        cum_true = float(np.sum(true_future[:step]))
                        cum_pred = float(np.sum([y_pred_k]))
                        pred_rows.append(
                            {
                                "market": rep.market,
                                "ticker": rep.ticker,
                                "class_primary": rep.class_primary,
                                "role": rep.role,
                                "model": model_name,
                                "mode": "direct",
                                "horizon_total": H,
                                "step": step,
                                "roll_id": roll_id,
                                "train_end_idx": train_end,
                                "y_true": float(true_future[step - 1]),
                                "y_pred": float(y_pred_k),
                                "cum_true": cum_true,
                                "cum_pred": cum_pred,
                                "mae": float(abs(true_future[step - 1] - y_pred_k)),
                                "rmse": float((true_future[step - 1] - y_pred_k) ** 2),
                            }
                        )
        done.add(key)
        done_path.write_text(json.dumps(list(done)))
        if len(pred_rows) >= 200:
            pd.DataFrame(pred_rows).to_parquet(ckpt_path, index=False)

    pred_df = pd.DataFrame(pred_rows)
    out_pred = out_dir / "predictions_paths.parquet"
    pred_df.to_parquet(out_pred, index=False)
    print("Saved predictions:", out_pred, "rows", len(pred_df))

    agg_rows = []
    for (mkt, tkr, cls, role, model, mode, H), g in pred_df.groupby(
        ["market", "ticker", "class_primary", "role", "model", "mode", "horizon_total"]
    ):
        mae_path = g["mae"].mean()
        rmse_path = np.sqrt(g["rmse"].mean())
        last = g[g["step"] == g["step"].max()].iloc[-1]
        mae_cum = abs(last["cum_true"] - last["cum_pred"])
        rmse_cum = math.sqrt((last["cum_true"] - last["cum_pred"]) ** 2)
        agg_rows.append(
            {
                "market": mkt,
                "ticker": tkr,
                "class_primary": cls,
                "role": role,
                "model": model,
                "mode": mode,
                "horizon_total": H,
                "MAE_path": mae_path,
                "RMSE_path": rmse_path,
                "MAE_cum": mae_cum,
                "RMSE_cum": rmse_cum,
            }
        )
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_parquet(out_dir / "metrics_paths_by_series.parquet", index=False)
    class_df = agg_df.groupby(["market", "class_primary", "role", "model", "mode", "horizon_total"])[
        ["MAE_path", "RMSE_path", "MAE_cum", "RMSE_cum"]
    ].median().reset_index()
    class_df.to_parquet(out_dir / "metrics_paths_by_class.parquet", index=False)
    print("Saved aggregates to", out_dir)


if __name__ == "__main__":
    main()
