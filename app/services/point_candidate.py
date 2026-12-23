"""Point-only research candidates. No production registry or peer observations."""
from datetime import timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.xgb import LAGS, HORIZONS, FeatureError, BundleError

CONTRACT = "series-calendar-v1"
LOOKBACK = 120
OBJECTIVES = ("direct", "relative")
FEATURES = (
    "price", "commodity_code", "month", "iso_week", "doy_sin", "doy_cos", "month_sin", "month_cos",
    *(f"lag_{n}" for n in LAGS),
    *(f"{s}_{w}" for w in (7, 30, 90) for s in ("mean", "std", "median", "count", "min", "max",
                                                 "price_vs_median", "cv")),
    *(f"{s}_{n}" for n in (1, 7, 30, 90) for s in ("momentum", "return")),
)
OPTIONAL = {k for k in FEATURES if k.startswith(("lag_", "std_", "cv_", "momentum_", "return_"))}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_matrix(frame):
    if tuple(frame.columns) != FEATURES or any(t != np.float32 for t in frame.dtypes):
        raise FeatureError("Feature name, order or type mismatch")
    if np.isinf(frame.to_numpy()).any() or frame.drop(columns=list(OPTIONAL)).isna().any().any():
        raise FeatureError("Invalid or missing required feature")
    code = frame.commodity_code
    if ((frame.price <= 0).any() or (code <= 0).any()
            or (code > 2**24).any() or (code != np.floor(code)).any()):
        raise FeatureError("Invalid price or code")
    return frame


def features(slots, origins, codes):
    """Column k is the observed price exactly k calendar days before the origin."""
    x = np.asarray(slots, dtype=np.float64)
    dates = pd.DatetimeIndex(origins)
    code = np.asarray(codes, dtype=float)
    if x.shape != (len(dates), LOOKBACK+1) or code.shape != (len(dates),) or dates.hasnans:
        raise FeatureError("Invalid observation window")
    if not np.isfinite(code).all() or np.any((code <= 0) | (code != np.floor(code)) | (code > 2**24)):
        raise FeatureError("Invalid commodity code")
    if np.isinf(x).any() or (x <= 0).any() or np.isnan(x[:, 0]).any():
        raise FeatureError("Invalid observed price")
    if np.isnan(x[:, 90:]).all(axis=1).any() or (np.isfinite(x[:, :30]).sum(axis=1) < 2).any():
        raise FeatureError("Insufficient history")
    p = x[:, 0]
    day_angle = 2*np.pi*dates.dayofyear/365.25
    month_angle = 2*np.pi*dates.month/12
    data = dict(price=p, commodity_code=code, month=dates.month, iso_week=dates.isocalendar().week.to_numpy(),
                doy_sin=np.sin(day_angle), doy_cos=np.cos(day_angle),
                month_sin=np.sin(month_angle), month_cos=np.cos(month_angle))
    for n in LAGS:
        data[f"lag_{n}"] = x[:, n]
    for n in (7, 30, 90):
        a = x[:, :n]
        count = np.isfinite(a).sum(axis=1)
        mean = np.nanmean(a, axis=1)
        # Sample std is undefined with fewer than two reports. Never backfill a missing day.
        std = np.sqrt(np.nansum((a-mean[:, None])**2, axis=1) / np.where(count > 1, count-1, np.nan))
        med = np.nanmedian(a, axis=1)
        for name, value in (("mean", mean), ("std", std), ("median", med), ("count", count),
                            ("min", np.nanmin(a, axis=1)), ("max", np.nanmax(a, axis=1)),
                            ("price_vs_median", p/med), ("cv", std/mean)):
            data[f"{name}_{n}"] = value
    for n in (1, 7, 30, 90):
        data[f"momentum_{n}"] = p-x[:, n]
        data[f"return_{n}"] = p/x[:, n]-1
    return checked_matrix(pd.DataFrame(data, dtype=np.float32))


def from_history(observations, origin):
    """Accept only one canonical series and a single integer commodity code."""
    seen, codes, ids = {}, set(), set()
    for row in observations:
        day = row["fetch_date"]
        if day > origin or day in seen or day < origin-timedelta(days=LOOKBACK):
            raise FeatureError("Duplicate or out-of-window observation")
        try:
            code = float(row["raw_data"]["commodity_code"])
            price = float(row["modal_price"])
        except (TypeError, KeyError, ValueError, OverflowError):
            raise FeatureError("Missing code or price") from None
        if not np.isfinite(price) or price <= 0:
            raise FeatureError("Invalid price")
        seen[day] = price
        codes.add(code)
        ids.add(row["series_id"])
    if len(ids) != 1 or len(codes) != 1:
        raise FeatureError("Ambiguous identity or code")
    window = [seen.get(origin-timedelta(days=i), np.nan) for i in range(LOOKBACK+1)]
    return features([window], [origin], [codes.pop()])


def invert(raw, price, kind):
    raw = np.asarray(raw, dtype=float)
    if kind not in OBJECTIVES or raw.shape != np.shape(price):
        raise BundleError("Invalid target contract")
    with np.errstate(over="ignore"):
        output = raw if kind == "direct" else np.exp(raw) * price
    if not np.isfinite(output).all():
        raise BundleError("Nonfinite prediction")
    return output


class PointBundle:
    def __init__(self, root, manifest_sha256):
        import xgboost as xgb
        root = Path(root).resolve()
        try:
            raw = (root / "manifest.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != manifest_sha256:
                raise BundleError("Unexpected manifest")
            self.manifest = m = json.loads(raw)
            if (m["contract"] != CONTRACT or m["features"] != list(FEATURES) or m["dtype"] != "float32"
                    or m["live_approved"] is not False or m["unit"] != "INR/quintal"):
                raise BundleError("Incompatible candidate")
            self.models = {}
            for h in HORIZONS:
                for kind in OBJECTIVES:
                    name = f"{kind}-{h}.json"
                    path = (root / name).resolve()
                    if not path.is_relative_to(root) or path.stat().st_size > 32*1024**2:
                        raise BundleError("Invalid model path or size")
                    data = path.read_bytes()
                    if hashlib.sha256(data).hexdigest() != m["models"][name]["sha256"]:
                        raise BundleError("Model integrity failure")
                    model = xgb.Booster()
                    model.load_model(bytearray(data))
                    model.set_param({"device": "cpu", "nthread": 1})
                    if model.feature_names != list(FEATURES) or model.feature_types != ["float"]*len(FEATURES):
                        raise BundleError("Incompatible model inputs")
                    if model.num_boosted_rounds() != m["models"][name]["rounds"]:
                        raise BundleError("Unpruned candidate")
                    self.models[h, kind] = model
        except (OSError, ValueError, KeyError, TypeError, xgb.core.XGBoostError) as exc:
            raise BundleError("Candidate package unavailable or invalid") from exc

    def predict(self, frame, h, kind, *, audit=False):
        checked_matrix(frame)
        if (h, kind) not in self.models:
            raise FeatureError("Unknown point candidate")
        raw = self.models[h, kind].inplace_predict(frame)
        pred = invert(raw, frame.price.to_numpy(dtype=float), kind)
        if not audit and np.any(pred <= 0):
            raise BundleError("Nonpositive forecast")
        return pred
