"""Bounded benchmark and six development-only point fits. No registry promotion."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

from app.services.point_candidate import (
    CONTRACT, FEATURES, OPTIONAL, HORIZONS, OBJECTIVES, checked_matrix, digest, invert,
)
from scripts.pilot_data import SEED, PERIODS, PRIORITY, file_id, materialize
from scripts.build_targets import eligible
from scripts.causal_training import development_bounds

PARAMS = dict(objective="reg:squarederror", tree_method="hist", device="cpu", nthread=3,
              max_depth=6, max_bin=128, eta=.07, subsample=.9, colsample_bytree=.9,
              min_child_weight=12, reg_lambda=3, seed=SEED, disable_default_eval_metric=1)
MAX_ROUNDS = 240
PATIENCE = 20


def peak_mb():
    if os.name == "nt":
        import ctypes
        info = (ctypes.c_size_t * 10)()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(-1), ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError("Cannot read process memory")
        return round(info[1] / 1e6, 2)
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                 (1 if sys.platform == "darwin" else 1024) / 1e6, 2)


def resources():
    if shutil.disk_usage(Path.cwd()).free < 6 * 1024**3:
        raise RuntimeError("Insufficient scratch space")
    if os.name == "nt":
        import ctypes
        status = (ctypes.c_uint64*8)()
        status[0] = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) or status[2] < 1800*1024**2:
            raise RuntimeError("Leave at least 1800 MiB available before the next fit")


def load_frame(folder, split):
    files = sorted((folder / split).glob("*.parquet"))
    if not files:
        raise ValueError("Missing materialized partition")
    frame = pd.concat((pd.read_parquet(p) for p in files), ignore_index=True)
    start, boundary, _, _ = PERIODS[split]
    if split != "retrospective":
        start, boundary = development_bounds(start, boundary)
    if (frame.duplicated(["series_id", "Arrival_Date"]).any()
            or not frame.Arrival_Date.between(str(start), str(boundary), inclusive="left").all()):
        raise ValueError("Invalid origins")
    for h in HORIZONS:
        y, day = frame[f"target_{h}d"], frame[f"target_date_{h}d"]
        if (not eligible(frame, split, h).equals(y.notna()) or (day >= str(boundary)).any()
                or not np.isfinite(y.dropna()).all() or not y.notna().equals(day.notna())):
            raise ValueError("Invalid or leaking target")
    return frame


def fit(train, validation, h, kind, *, rounds=MAX_ROUNDS, device="cpu"):
    if h not in HORIZONS or kind not in OBJECTIVES or not 1 <= rounds <= MAX_ROUNDS:
        raise ValueError("Unknown experiment")
    if train[f"target_date_{h}d"].max() >= validation.Arrival_Date.min():
        raise ValueError("Training labels cross validation origins")
    t = time.perf_counter()
    matrices, data = [], []
    for df in (train, validation):
        x = checked_matrix(df[list(FEATURES)])
        y = df[f"target_{h}d"].to_numpy(float)
        price = x.price.to_numpy(float)
        if not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError("Genuine positive outcomes required")
        label = y if kind == "direct" else np.log(y/price)
        d = xgb.DMatrix(x, label=label, nthread=3)
        matrices.append(d)
        data.append((price, y))
    tr, val = matrices

    def actual_mae(pred, dmatrix):
        current, truth = data[1]
        return "price_mae", float(np.mean(abs(invert(pred, current, kind)-truth)))

    results = {}
    booster = xgb.train(dict(PARAMS, device=device), tr, num_boost_round=rounds, evals=[(val, "dev")],
                        custom_metric=actual_mae, early_stopping_rounds=PATIENCE, maximize=False,
                        evals_result=results, verbose_eval=False)
    best = booster.best_iteration+1
    model = booster[:best]
    seconds = time.perf_counter()-t
    report = dict(rounds=best, attempted=len(results["dev"]["price_mae"]), fit_s=seconds,
                  device=json.loads(booster.save_config())["learner"]["generic_param"]["device"],
                  train_n=len(train), validation_n=len(validation),
                  train_last_target=str(train[f"target_date_{h}d"].max().date()),
                  validation_last_target=str(validation[f"target_date_{h}d"].max().date()))
    for name, matrix, (price, y) in zip(("train","validation"), matrices, data):
        pred = invert(model.predict(matrix), price, kind)
        report[name+"_mae"] = float(abs(pred-y).mean())
        report[name+"_persistence_mae"] = float(abs(price-y).mean())
        report[name+"_nonpositive"] = int((pred <= 0).sum())
    return model, report


def benchmark(folder):
    frame = load_frame(folder, "train")
    rows = frame.loc[frame.target_30d.notna()]
    cutoff = rows.Arrival_Date.max()
    tr = rows.loc[rows.target_date_30d < cutoff]
    val = rows.loc[rows.Arrival_Date == cutoff]
    output = {}
    for device in ("cpu", "cuda"):
        resources()
        try:
            with warnings.catch_warnings(record=True) as notices:
                model, result = fit(tr, val, 30, "direct", rounds=40, device=device)
            result.update(peak_mb=peak_mb(), bytes=len(model.save_raw(raw_format="json")),
                          warnings=len(notices))
            if not result["device"].startswith(device):
                output[device] = dict(available=False, actual_device=result["device"],
                                      warning_types=[n.category.__name__ for n in notices])
            else:
                output[device] = result
        except xgb.core.XGBoostError as exc:
            if device != "cuda":
                raise
            output[device] = dict(available=False, reason=str(exc).splitlines()[0][:220])
    print(json.dumps(output, indent=2))
    with (folder / "benchmark.json").open("x") as f:
        json.dump(output, f, indent=2)


def train_candidates(folder, bundle):
    resources()
    started = time.perf_counter()
    bundle.mkdir(parents=True, exist_ok=False)
    manifest = dict(contract=CONTRACT, version=bundle.name, live_approved=False, unit="INR/quintal",
        created_utc=datetime.now(timezone.utc).isoformat(), seed=SEED, features=list(FEATURES),
        dtype="float32", native_missing=sorted(OPTIONAL), hyperparameters=PARAMS, max_rounds=MAX_ROUNDS,
        early_stopping=dict(patience=PATIENCE, monitor="validation MAE INR/quintal", keep="best"),
        boundaries={key: dict(start=str(v[0]), exclusive_end=str(v[1]), stride=v[2], cap=v[3])
                    for key, v in PERIODS.items()},
        sampling=dict(method="systematic within each date ordered by crop, state, price decade and seeded tie",
                      train_priority=PRIORITY, boost="min(1.6, eligible/cap)", validation_boost=1),
        preprocessing=dict(scaler=None, fitted_references={}, commodity_code="observed integer",
            historical_statistics="current-inclusive 7/30/90 calendar-day windows on the same series",
            peers="excluded, publication time unavailable", interpolation=False, lookback_days=120,
            identity=["crop","state","district","market","variety","grade"],
            transforms={"direct":"price", "relative":"log(target/origin), inverse origin*exp(output)"}),
        source_fingerprints=json.loads((folder/"sources.json").read_text()), models={},
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, pyarrow=__import__("pyarrow").__version__,
                      xgboost=xgb.__version__, duckdb=__import__("duckdb").__version__),
        code={str(p):digest(p) for p in map(Path, ("scripts/pilot_train.py", "scripts/pilot_data.py",
            "scripts/build_targets.py", "scripts/causal_training.py", "app/market_data.py",
            "app/services/xgb.py", "app/services/point_candidate.py"))},
        membership={})
    train, val = [load_frame(folder, split) for split in ("train", "validation")]
    for split, df in (("train", train), ("validation", val)):
        path = folder / (split+"-membership.parquet")
        if path.exists():
            raise FileExistsError(path)
        df.drop(columns=list(FEATURES[2:])).to_parquet(path, index=False)
        manifest["membership"][split] = dict(**file_id(path), rows=len(df),
            rule="file order where target_Hd present", shards=[file_id(p) for p in sorted((folder/split).glob("*.parquet"))])
    for h in HORIZONS:
        resources()
        tr = train.loc[eligible(train, "train", h)]
        dev = val.loc[eligible(val, "validation", h)]
        if not (100_000 <= len(tr) <= 300_000):
            raise ValueError(f"Out of pilot size bounds: {len(tr)}")
        for kind in OBJECTIVES:
            resources()
            model, result = fit(tr, dev, h, kind)
            path = bundle / f"{kind}-{h}.json"
            model.save_model(path)
            result.update(**file_id(path), process_peak_mb=peak_mb())
            manifest["models"][path.name] = result
            print(path.name, result, flush=True)
            del model
        del tr, dev
    manifest.update(training_wall_s=time.perf_counter()-started, peak_mb=peak_mb())
    with (bundle/"manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
    print("Manifest SHA256", digest(bundle/"manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "prepare", "train", "later"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    resources()
    if args.mode == "benchmark":
        if not args.folder.exists():
            materialize(args.folder, ["train"], benchmark=True)
        benchmark(args.folder)
    elif args.mode == "train":
        if not args.bundle:
            parser.error("--bundle required for training")
        train_candidates(args.folder, args.bundle)
    else:
        materialize(args.folder, ["train","validation"] if args.mode == "prepare" else ["retrospective"])
    print("Elapsed seconds", round(time.perf_counter()-start, 3), "peak MB", peak_mb())
