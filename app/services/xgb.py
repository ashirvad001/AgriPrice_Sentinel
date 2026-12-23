"""Frozen CPU ensemble. No training, scaler, network access or Keras dependency."""
from datetime import date, timedelta
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
import pandas as pd

SCHEMA = json.loads((Path(__file__).resolve().parents[2] / "config/xgboost.json").read_bytes())
HORIZONS = (30, 60, 90)
LAGS = (1, 3, 7, 14, 30, 60, 90)
KINDS = ("regression", "direction", "P10", "P50", "P90")


class BundleError(RuntimeError):
    pass


class FeatureError(ValueError):
    pass


def path_for(h, c, kind):
    if kind.startswith("P"):
        return f"data/models/probabilistic/quantile_{h}d_{kind}_{c}.json"
    return f"data/models/direction/xgb_{kind}_{h}d_{c}.json"


def verified(root, name):
    spec = SCHEMA["files"][name]
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.stat().st_size != spec["size_bytes"]:
        raise BundleError("Invalid bundle file")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise BundleError("Checksum mismatch")
    return data


def validate_schema(booster, component, kind):
    names = SCHEMA["features"][component]
    if booster.feature_names != names or booster.feature_types != ["float"] * len(names):
        raise BundleError("Incompatible feature schema")
    objective = json.loads(booster.save_config())["learner"]["objective"]
    expected = {"regression": "reg:squarederror", "direction": "multi:softprob"}
    if objective["name"] != expected.get(kind, "reg:quantileerror"):
        raise BundleError("Incompatible objective")
    if kind.startswith("P"):
        alpha = json.loads(objective["quantile_loss_param"]["quantile_alpha"])
        if not np.allclose(alpha, [int(kind[1:]) / 100]):
            raise BundleError("Quantile level mismatch")


class Ensemble:
    def __init__(self, root):
        import xgboost as xgb

        root = Path(root).resolve(strict=True)
        self.references = json.loads(verified(root, "references.json"))
        self.boosters = {}
        for h in HORIZONS:
            components = SCHEMA["weights"][str(h)]
            if not np.isclose(sum(components.values()), 1) or min(components.values()) <= 0:
                raise BundleError("Invalid component weights")
            for c in components:
                for kind in KINDS:
                    model = xgb.Booster()
                    model.load_model(bytearray(verified(root, path_for(h, c, kind))))
                    model.set_param({"device": "cpu", "nthread": 1})
                    validate_schema(model, c, kind)
                    self.boosters[h, c, kind] = model

    def predict(self, frame, h):
        """Return raw weighted outputs. Evaluation counts rejected prices before rearrangement."""
        if h not in HORIZONS:
            raise FeatureError("Unsupported horizon")
        result = {}
        for c, weight in SCHEMA["weights"][str(h)].items():
            matrix = ordered(frame, c)
            for kind in KINDS:
                values = self.boosters[h, c, kind].inplace_predict(matrix).astype(np.float64)
                expected = (len(frame), 3) if kind == "direction" else (len(frame),)
                if values.shape != expected or not np.isfinite(values).all():
                    raise BundleError("Invalid model output")
                result[kind] = result.get(kind, 0) + weight * values
        probs = result["direction"]
        if np.any((probs < 0) | (probs > 1)) or not np.allclose(probs.sum(axis=1), 1, atol=1e-5):
            raise BundleError("Invalid probabilities")
        return result


@lru_cache(maxsize=1)
def _load(root):
    try:
        return Ensemble(root)
    except Exception as exc:
        raise BundleError("Model bundle unavailable or incompatible") from exc


_load_lock = threading.Lock()


def registry(root):
    with _load_lock:
        return _load(root)


def ordered(frame, component):
    names = SCHEMA["features"][component]
    if not frame.columns.is_unique or not set(names).issubset(frame):
        raise FeatureError("Missing or duplicate feature")
    matrix = frame[names].astype("float32")
    # Only masked lags, differences and undefined sample/range statistics allow native NaN.
    required = [n for n in names if not n.startswith(
        ("modal_price_lag_", "modal_price_change_", "price_change_", "return_",
         "rolling_", "position_in_", "modal_price_roll_std_"))]
    if matrix[required].isna().any().any() or np.isinf(matrix.to_numpy()).any():
        raise FeatureError("Missing required input or non-finite feature")
    return matrix


def base_row(prices, day, code, commodity, market, commodity_median, market_median):
    """Masked daily slots preserve calendar lags. No interpolation across market closures."""
    if day not in prices or len(prices) < 2 or min(prices) > day - timedelta(days=90):
        raise FeatureError("Need an observed origin and at least 90 days of history")
    if any(d > day for d in prices):
        raise FeatureError("Future observation in history")
    try:
        code = float(code)
        values = np.array([prices.get(day - timedelta(days=i), np.nan) for i in range(91)],
                          dtype=np.float32)
        inputs = np.asarray([*prices.values(), commodity_median, market_median], dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FeatureError("Missing price, reference or commodity code") from exc
    if not np.isfinite(inputs).all() or np.any(inputs <= 0) or not code.is_integer() or code <= 0:
        raise FeatureError("Invalid price, reference or commodity code")
    row = dict(Commodity=commodity, Market=market, Commodity_Code=code, Arrival_Date=day,
               Modal_Price=values[0], comm_day=commodity_median, market_day=market_median)
    for lag in LAGS:
        row[f"modal_price_lag_{lag}"] = values[lag]
    for n in (7, 30):
        observed = values[:n][~np.isnan(values[:n])].astype(float)
        if n == 30 and len(observed) < 2:
            raise FeatureError("Insufficient recent observations")
        for name, value in (("mean", observed.mean()), ("min", observed.min()),
                            ("max", observed.max()), ("std", observed.std(ddof=1)
                                                     if len(observed) > 1 else np.nan)):
            row[f"modal_price_roll_{name}_{n}"] = np.float32(value)
    return row


def fingerprint(row):
    """Bind a checked historical window to the actual inputs including peer medians."""
    values = {k: (str(v) if isinstance(v, (date, str)) else
                  float(v) if np.isfinite(v) else None) for k, v in row.items()}
    data = json.dumps([SCHEMA["version"], values], sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def features(rows, references):
    """Use as-of peer medians supplied before target filtering. Never fit on the request."""
    df = rows.copy()
    p = df["Modal_Price"].astype("float32")
    dt = pd.to_datetime(df["Arrival_Date"]).dt
    df["month"] = dt.month
    df["week"] = df["week_of_year"] = dt.isocalendar().week.astype(int)
    df["quarter"] = dt.quarter
    df["day_of_year"] = dt.dayofyear
    for col, period, prefix in (("month", 12, False), ("day_of_year", 365.25, False),
                                ("week", 52, True), ("quarter", 4, True)):
        radians = 2 * np.pi * df[col] / period
        for op in ("sin", "cos"):
            df[f"{op}_{col}" if prefix else f"{col}_{op}"] = getattr(np, op)(radians)
    for n in LAGS:
        lag = df[f"modal_price_lag_{n}"].astype("float32")
        df[f"price_change_{n}"] = p - lag
        if n in (7, 30):
            df[f"modal_price_change_{n}"] = p - lag
            df[f"distance_from_roll_mean_{n}"] = p - df[f"modal_price_roll_mean_{n}"]
        if n in (1, 7, 30, 90):
            df[f"return_{n}"] = (p - lag) / lag.replace(0, np.nan)
        if n < 7:
            continue
        sample = df[[f"modal_price_lag_{k}" for k in LAGS if k <= n]]
        if n in (14, 60, 90):
            df[f"rolling_std_{n}_proxy"] = sample.std(axis=1)
        if n in (7, 30, 90):
            df[f"rolling_median_{n}_proxy"] = sample.median(axis=1)
        if n in (30, 90):
            low, high = sample.min(axis=1), sample.max(axis=1)
            df[f"rolling_min_{n}_proxy"] = low
            df[f"rolling_max_{n}_proxy"] = high
            df[f"position_in_{n}d_range"] = (p - low) / (high - low).replace(0, np.nan)
    for col, key in (("Market", "market"), ("Commodity", "comm")):
        for index, stat in enumerate(("median", "std")):
            mapping = {k: v[index] for k, v in references[col].items()}
            df[f"hist_{key}_{stat}"] = df[col].map(mapping)
        df[f"price_vs_{key}_hist"] = p / df[f"hist_{key}_median"]
        df[f"relative_to_{key}_date"] = p / df[f"{key}_day"]
    return df
