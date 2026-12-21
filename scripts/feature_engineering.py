# scripts/feature_engineering.py
"""Shared feature engineering utilities for AgriPrice Sentinel.

All functions mirror the exact logic used during model training, guaranteeing
feature‑set parity for components C, D, and E.
"""

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features available at prediction time.

    No future information is used; the implementation is identical to the
    `add_features` function in `scripts/ensemble_xgboost.py`.
    """
    df = df.copy()
    p = df["Modal_Price"]

    # 1. Price momentum (price_change_<lag>)
    for lag in [1, 3, 7, 14, 30, 60, 90]:
        col = f"modal_price_lag_{lag}"
        if col in df.columns:
            df[f"price_change_{lag}"] = p - df[col]

    # 2. Percentage returns (return_<lag>)
    for lag in [1, 7, 30, 90]:
        col = f"modal_price_lag_{lag}"
        if col in df.columns:
            df[f"return_{lag}"] = (p - df[col]) / df[col].replace(0, np.nan)

    # 3. Volatility proxy features
    lag14 = [f"modal_price_lag_{l}" for l in [1, 3, 7, 14]]
    lag60 = [f"modal_price_lag_{l}" for l in [1, 3, 7, 14, 30, 60]]
    lag90 = [f"modal_price_lag_{l}" for l in [1, 3, 7, 14, 30, 60, 90]]
    df["rolling_std_14_proxy"] = df[lag14].std(axis=1)
    df["rolling_std_60_proxy"] = df[lag60].std(axis=1)
    df["rolling_std_90_proxy"] = df[lag90].std(axis=1)

    # 4. Rolling statistics from lag columns
    df["rolling_median_7_proxy"] = df[[f"modal_price_lag_{l}" for l in [1, 3, 7]]].median(axis=1)
    df["rolling_median_30_proxy"] = df[[f"modal_price_lag_{l}" for l in [1, 3, 7, 14, 30]]].median(axis=1)
    df["rolling_median_90_proxy"] = df[lag90].median(axis=1)
    df["rolling_min_30_proxy"] = df[[f"modal_price_lag_{l}" for l in [1, 3, 7, 14, 30]]].min(axis=1)
    df["rolling_max_30_proxy"] = df[[f"modal_price_lag_{l}" for l in [1, 3, 7, 14, 30]]].max(axis=1)
    df["rolling_min_90_proxy"] = df[lag90].min(axis=1)
    df["rolling_max_90_proxy"] = df[lag90].max(axis=1)

    # 5. Position relative to rolling means
    df["distance_from_roll_mean_30"] = p - df["modal_price_roll_mean_30"]
    df["distance_from_roll_mean_7"] = p - df["modal_price_roll_mean_7"]
    r30 = df["rolling_max_30_proxy"] - df["rolling_min_30_proxy"]
    r90 = df["rolling_max_90_proxy"] - df["rolling_min_90_proxy"]
    df["position_in_30d_range"] = (p - df["rolling_min_30_proxy"]) / r30.replace(0, np.nan)
    df["position_in_90d_range"] = (p - df["rolling_min_90_proxy"]) / r90.replace(0, np.nan)

    # 6. Seasonal features
    dt = pd.to_datetime(df["Arrival_Date"])
    df["quarter"] = dt.dt.quarter
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int).values
    df["sin_week"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["cos_week"] = np.cos(2 * np.pi * df["week_of_year"] / 52)
    df["sin_quarter"] = np.sin(2 * np.pi * df["quarter"] / 4)
    df["cos_quarter"] = np.cos(2 * np.pi * df["quarter"] / 4)

    # 7. Relative entity features (same day, same commodity/market)
    comm_med = df.groupby(["Commodity", dt.dt.date])["Modal_Price"].transform("median")
    df["relative_to_comm_date"] = p / comm_med.replace(0, np.nan)
    mkt_med = df.groupby(["Market", dt.dt.date])["Modal_Price"].transform("median")
    df["relative_to_market_date"] = p / mkt_med.replace(0, np.nan)

    return df


def add_hist_stats(df_train: pd.DataFrame, df_other: pd.DataFrame) -> None:
    """Calculate historical statistics from the training split and map them to
    another dataframe (validation or test). The operation mutates both dataframes
    in‑place to match the original pipeline.
    """
    cm = df_train.groupby("Commodity")["Modal_Price"].median()
    cs = df_train.groupby("Commodity")["Modal_Price"].std()
    mm = df_train.groupby("Market")["Modal_Price"].median()
    ms = df_train.groupby("Market")["Modal_Price"].std()
    for df in (df_train, df_other):
        df["hist_comm_median"] = df["Commodity"].map(cm)
        df["hist_comm_std"] = df["Commodity"].map(cs)
        df["hist_market_median"] = df["Market"].map(mm)
        df["hist_market_std"] = df["Market"].map(ms)
        df["price_vs_comm_hist"] = df["Modal_Price"] / df["hist_comm_median"].replace(0, np.nan)
        df["price_vs_market_hist"] = df["Modal_Price"] / df["hist_market_median"].replace(0, np.nan)


def verify_feature_parity(df: pd.DataFrame, required: list[str]) -> None:
    """Validate that all required feature columns are present.

    Raises
    ------
    ValueError
        If any column from ``required`` is missing.
    """
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {sorted(missing)}")

# Exported symbols
__all__ = ["add_features", "add_hist_stats", "verify_feature_parity"]
