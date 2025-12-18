"""
Rule-based classification and predictability scoring for time series metrics.

Core entry point: add_rule_based_labels(df, market) -> DataFrame with new columns.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd

REQUIRED_COLS = [
    "market",
    "series_id",
    "error",
    "hurst_H",
    "noise_Fn",
    "integrated_acf",
    "perm_entropy",
    "lz_complexity",
    "kurtosis",
    "hill_alpha",
    "lyapunov_lambda1",
]

# Allowed primary classes
PRIMARY_CLASSES = [
    "noise_like",
    "complex_chaotic_like",
    "heavy_tail",
    "persistent_trending",
    "mean_reverting_or_short_memory",
    "mixed",
    "unclassified",
]

PREDICTABILITY_LABELS = ["Q1", "Q2", "Q3", "Q4", "Q5"]


def _valid_rows(df: pd.DataFrame) -> pd.Series:
    """Rows eligible for scoring/classification."""
    no_error = df["error"].isna() | (df["error"] != "too_short")
    needed = ["hurst_H", "noise_Fn", "integrated_acf", "perm_entropy", "lz_complexity"]
    no_nan = df[needed].notna().all(axis=1)
    return no_error & no_nan


def _quantiles(df: pd.DataFrame, cols: Iterable[str]) -> dict:
    """Compute q25/q75 on valid rows for given columns."""
    qs = {}
    valid = _valid_rows(df)
    for col in cols:
        series = df.loc[valid, col].dropna()
        if series.empty:
            qs[col] = {"q25": np.nan, "q75": np.nan}
        else:
            qs[col] = {"q25": float(series.quantile(0.25)), "q75": float(series.quantile(0.75))}
    return qs


def _percentile_ranks(series: pd.Series) -> pd.Series:
    """Percentile rank in [0,1] with NaN preserved."""
    return series.rank(pct=True)


def _tag_list(tags: List[str]) -> str:
    """Join unique tags with semicolon."""
    uniq = []
    for t in tags:
        if t not in uniq:
            uniq.append(t)
    return ";".join(uniq)


def add_rule_based_labels(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """
    Add rule-based predictability labels and classes for one market (ru or us).
    - compute quantile-based boolean flags
    - compute predictability_score and bin
    - assign class_primary via priority rules
    - add tags and auxiliary columns
    """
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    df["market"] = market  # enforce provided market label

    valid_mask = _valid_rows(df)
    q = _quantiles(
        df,
        [
            "hurst_H",
            "noise_Fn",
            "integrated_acf",
            "perm_entropy",
            "lz_complexity",
            "kurtosis",
            "hill_alpha",
            "lyapunov_lambda1",
        ],
    )

    # Quantile-based high/low flags
    def hi(col):  # type: ignore
        return df[col] >= q[col]["q75"]

    def lo(col):  # type: ignore
        return df[col] <= q[col]["q25"]

    hurst_high = hi("hurst_H")
    hurst_low = lo("hurst_H")
    noise_high = hi("noise_Fn")
    noise_low = lo("noise_Fn")
    acf_high = hi("integrated_acf")
    acf_low = lo("integrated_acf")
    ent_high = hi("perm_entropy")
    ent_low = lo("perm_entropy")
    lz_high = hi("lz_complexity")
    lz_low = lo("lz_complexity")
    kurt_high = hi("kurtosis")
    hill_heavytail = df["hill_alpha"] <= q["hill_alpha"]["q25"]

    lyap_raw = df["lyapunov_lambda1"]
    lyap_valid = lyap_raw.notna() & np.isfinite(lyap_raw)
    lyap_high = lyap_valid & hi("lyapunov_lambda1")

    # Percentile ranks for predictability score
    p_hurst = _percentile_ranks(df["hurst_H"])
    p_acf = _percentile_ranks(df["integrated_acf"])
    p_noise = _percentile_ranks(df["noise_Fn"])
    p_entropy = _percentile_ranks(df["perm_entropy"])
    p_lz = _percentile_ranks(df["lz_complexity"])
    p_kurt = _percentile_ranks(df["kurtosis"])
    p_hill = _percentile_ranks(df["hill_alpha"])

    mem = (p_hurst + p_acf) / 2.0
    noise_comp = p_noise
    complexity = (p_entropy + p_lz) / 2.0
    tails = (p_kurt + (1 - p_hill)) / 2.0

    predictability_score = mem - noise_comp - complexity - tails
    predictability_score = predictability_score.where(valid_mask)

    df["predictability_score"] = predictability_score
    df["predictability_bin"] = pd.NA
    try:
        df.loc[valid_mask, "predictability_bin"] = pd.qcut(
            df.loc[valid_mask, "predictability_score"],
            q=5,
            labels=PREDICTABILITY_LABELS,
        )
    except ValueError:
        # Not enough unique values; leave bins as NA
        df.loc[valid_mask, "predictability_bin"] = pd.NA

    # Class assignment with priority
    class_primary = pd.Series("mixed", index=df.index, dtype="object")

    noise_like = noise_high & ent_high & acf_low
    class_primary.loc[noise_like] = "noise_like"

    complex_like = ent_high & lz_high & (~noise_high)
    class_primary.loc[(class_primary == "mixed") & complex_like] = "complex_chaotic_like"

    heavy_tail = kurt_high | hill_heavytail
    class_primary.loc[(class_primary == "mixed") & heavy_tail] = "heavy_tail"

    persistent = hurst_high & acf_high & (~noise_high)
    class_primary.loc[(class_primary == "mixed") & persistent] = "persistent_trending"

    mean_revert = hurst_low & acf_high & (~noise_high)
    class_primary.loc[(class_primary == "mixed") & mean_revert] = "mean_reverting_or_short_memory"

    class_primary = class_primary.where(valid_mask, "unclassified")
    df["class_primary"] = class_primary

    # Tags
    # use Series aligned to df.index to avoid positional/index mismatches
    tags = pd.Series([[] for _ in range(len(df))], index=df.index, dtype=object)
    for idx in df.index:
        row_tags: List[str] = []
        if heavy_tail.loc[idx]:
            row_tags.append("heavy_tail")
        if noise_high.loc[idx]:
            row_tags.append("high_noise")
        if acf_high.loc[idx]:
            row_tags.append("high_memory")
        if ent_high.loc[idx]:
            row_tags.append("high_entropy")
        if lz_high.loc[idx]:
            row_tags.append("high_lz")
        if lyap_valid.loc[idx] and lyap_high.loc[idx]:
            row_tags.append("lyap_positive")
        tags.at[idx] = row_tags
    df["tags"] = tags.apply(_tag_list)

    # Lyapunov validity and reason
    df["lyap_valid"] = lyap_valid
    reasons = pd.Series(index=df.index, dtype=object)
    for idx in df.index:
        r: List[str] = []
        if class_primary.loc[idx] == "unclassified":
            r.append("unclassified")
        if noise_like.loc[idx]:
            r.append("rule:noise_like")
        if complex_like.loc[idx]:
            r.append("rule:complex_chaotic_like")
        if heavy_tail.loc[idx]:
            r.append("rule:heavy_tail")
        if persistent.loc[idx]:
            r.append("rule:persistent_trending")
        if mean_revert.loc[idx]:
            r.append("rule:mean_reverting_or_short_memory")
        if lyap_high.loc[idx]:
            r.append("lyap_high")
        reasons.at[idx] = _tag_list(r)
    df["classification_reason"] = reasons

    return df


def sanity_checks(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Minimal sanity checks on labeled dataframe."""
    issues: List[str] = []
    if not df["predictability_bin"].dropna().isin(PREDICTABILITY_LABELS).all():
        issues.append("predictability_bin contains unexpected labels")
    if not df["class_primary"].isin(PRIMARY_CLASSES).all():
        issues.append("class_primary contains unexpected labels")
    unclassified_mask = df["class_primary"] == "unclassified"
    invalid_mask = ~_valid_rows(df)
    if not unclassified_mask.equals(invalid_mask):
        diff = (unclassified_mask != invalid_mask).sum()
        issues.append(f"unclassified mismatch count {diff}")
    return (len(issues) == 0, issues)
