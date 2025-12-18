"""
Compute chaos-style metrics using existing functions in `src/features/chaos_metrics`.

Logic matches the original notebook:
- Uses compute_all_metrics on price series (close/Close), not log-returns.
- Skips series already present in existing result files.
- RU: process all files under data/raw/ru/D1.
- US: keep existing metrics and add exactly 150 random new tickers (seeded) so that
      the final US table has 250 rows.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.features.chaos_metrics import compute_all_metrics

# Paths
PROJECT_ROOT = Path(r"C:\Users\Дмитрий\Desktop\база\ИТМО\Курсовая_cNNs\cNNs_proj")
RU_DIR = PROJECT_ROOT / "data" / "raw" / "ru" / "D1"
US_DIR = PROJECT_ROOT / "data" / "raw" / "us" / "Stocks"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
RU_OUT = OUT_DIR / "metrics_ru_full.parquet"
US_OUT = OUT_DIR / "metrics_us_full.parquet"
ALL_OUT = OUT_DIR / "metrics_full.parquet"

# Seed for reproducible US sampling
SEED = 42


def load_ru_series(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").set_index("datetime")
    s = df["close"].astype(float).replace([np.inf, -np.inf], np.nan).ffill().bfill()
    return s


def load_us_series(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").set_index("Date")
    s = df["Close"].astype(float).replace([np.inf, -np.inf], np.nan).ffill().bfill()
    return s


def load_existing(paths: Iterable[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        if p.exists():
            try:
                frames.append(pd.read_parquet(p))
            except Exception:
                continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, axis=0, ignore_index=True)
    # drop duplicates by series_id keeping first
    if "series_id" in df.columns:
        df = df.drop_duplicates(subset=["series_id"])
    return df


def compute_market(files: List[Path], market: str, loader, out_path: Path, skip_ids: set, max_series: int | None = None) -> pd.DataFrame:
    existing = load_existing([out_path])
    if not existing.empty:
        skip_ids |= set(existing["series_id"].unique())
        print(f"[{market}] Found existing file {out_path}, skipping {len(skip_ids)} already processed.")

    if max_series is not None:
        files = files[:max_series]

    new_rows = []
    for path in tqdm(files, desc=f"{market.upper()} metrics", total=len(files)):
        series_id = path.stem
        if series_id in skip_ids:
            continue
        try:
            s = loader(path)
            if len(s) < 200:
                row = {
                    "market": market,
                    "series_id": series_id,
                    "file_path": str(path),
                    "n_points": len(s),
                    "error": "too_short",
                }
            else:
                metrics = compute_all_metrics(s.values)
                row = {
                    "market": market,
                    "series_id": series_id,
                    "file_path": str(path),
                    "n_points": len(s),
                    "error": None,
                }
                row.update(metrics)
        except Exception as e:
            row = {
                "market": market,
                "series_id": series_id,
                "file_path": str(path),
                "n_points": np.nan,
                "error": repr(e),
            }
        new_rows.append(row)
        if len(new_rows) >= 10:
            tmp = pd.DataFrame(new_rows)
            existing = pd.concat([existing, tmp], ignore_index=True)
            existing.to_parquet(out_path, index=False)
            new_rows = []
    if new_rows:
        tmp = pd.DataFrame(new_rows)
        existing = pd.concat([existing, tmp], ignore_index=True)
        existing.to_parquet(out_path, index=False)
    return existing


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # RU: all files, skip processed (including old 100-file results)
    ru_existing = load_existing([RU_OUT, OUT_DIR / "metrics_ru_first100.parquet"])
    ru_skip = set(ru_existing["series_id"].unique()) if not ru_existing.empty else set()
    ru_files = sorted(RU_DIR.glob("*.csv"))
    df_ru = compute_market(ru_files, "ru", load_ru_series, RU_OUT, ru_skip, max_series=None)

    # US: keep existing (from old/new), then add random sample to reach 250
    us_existing = load_existing([US_OUT, OUT_DIR / "metrics_us_first100.parquet"])
    us_skip = set(us_existing["series_id"].unique()) if not us_existing.empty else set()
    us_files_all = sorted(US_DIR.glob("*.txt"))
    random.seed(SEED)
    need = max(0, 250 - len(us_skip))
    candidates = [p for p in us_files_all if p.stem not in us_skip]
    random.shuffle(candidates)
    us_files = candidates[: max(need, 0)]
    print(f"[us] existing={len(us_skip)}, need_add={need}, will process={len(us_files)}")
    df_us_new = compute_market(us_files, "us", load_us_series, US_OUT, us_skip, max_series=None)
    # merge with old us_existing to ensure total rows
    if not us_existing.empty:
        df_us = pd.concat([us_existing, df_us_new], ignore_index=True).drop_duplicates(subset=["series_id"])
        df_us.to_parquet(US_OUT, index=False)
    else:
        df_us = df_us_new

    # Combined
    df_all = pd.concat([df_ru, df_us], axis=0, ignore_index=True)
    df_all.to_parquet(ALL_OUT, index=False)
    print("Saved RU:", RU_OUT)
    print("Saved US:", US_OUT)
    print("Saved ALL:", ALL_OUT)


if __name__ == "__main__":
    main()
