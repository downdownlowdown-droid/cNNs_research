"""
CLI runner for rule-based classification of time series metrics.

Reads RU/US parquet metrics, applies rule-based labeling, saves labeled files,
and prints summary stats.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.features.series_classification import add_rule_based_labels, sanity_checks


def load_metrics(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")
    return pd.read_parquet(path)


def classify_market(path: Path, market: str) -> pd.DataFrame:
    df = load_metrics(path)
    return add_rule_based_labels(df, market=market)


def save_outputs(df_ru: pd.DataFrame, df_us: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ru_path = out_dir / "metrics_ru_first100_labeled.parquet"
    us_path = out_dir / "metrics_us_first100_labeled.parquet"
    all_path = out_dir / "metrics_first100_labeled.parquet"
    df_ru.to_parquet(ru_path, index=False)
    df_us.to_parquet(us_path, index=False)
    pd.concat([df_ru, df_us], axis=0, ignore_index=True).to_parquet(all_path, index=False)
    print(f"Saved: {ru_path}")
    print(f"Saved: {us_path}")
    print(f"Saved: {all_path}")


def print_summaries(df: pd.DataFrame) -> None:
    print("\nClass counts by market:")
    print(df.groupby(["market", "class_primary"]).size())

    print("\nMean predictability_score by class:")
    print(df.groupby("class_primary")["predictability_score"].mean())

    print("\nTop-5 by predictability_score:")
    cols = ["market", "series_id", "predictability_score", "class_primary", "tags"]
    print(df.sort_values("predictability_score", ascending=False)[cols].head(5))

    print("\nBottom-5 by predictability_score:")
    print(df.sort_values("predictability_score", ascending=True)[cols].head(5))


def main() -> int:
    root = Path.cwd()
    data_dir = root / "data" / "processed"
    ru_path = data_dir / "metrics_ru_first100.parquet"
    us_path = data_dir / "metrics_us_first100.parquet"

    df_ru = classify_market(ru_path, market="ru")
    df_us = classify_market(us_path, market="us")

    save_outputs(df_ru, df_us, out_dir=data_dir)

    labeled = pd.concat([df_ru, df_us], axis=0, ignore_index=True)
    print_summaries(labeled)

    ok_ru, issues_ru = sanity_checks(df_ru)
    ok_us, issues_us = sanity_checks(df_us)
    if not ok_ru or not ok_us:
        print("\nSanity check issues:")
        print("RU:", issues_ru)
        print("US:", issues_us)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
