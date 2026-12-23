"""
Walk-Forward Validation for XGBoost Forecasting Models
=======================================================
Leakage-safe chronological walk-forward with 3 expanding windows.
Uses DuckDB for out-of-core parquet access. Does NOT modify any existing files.
"""

import os, sys, json, time, gc
import numpy as np
import pandas as pd
import xgboost as xgb
import duckdb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

P = lambda *a, **kw: (print(*a, **kw), sys.stdout.flush())

# ── Paths ────────────────────────────────────────────────────────────────
PARQUET   = "data/processed/forecast_dataset.parquet"

# ── Columns to pull from parquet ─────────────────────────────────────────
BASE_COLS = [
    "State", "Market", "Commodity",
    "Arrival_Date", "Modal_Price", "Commodity_Code", "is_interpolated",
    "modal_price_lag_1", "modal_price_lag_3", "modal_price_lag_7",
    "modal_price_lag_14", "modal_price_lag_30", "modal_price_lag_60", "modal_price_lag_90",
    "modal_price_roll_mean_7", "modal_price_roll_std_7",
    "modal_price_roll_min_7", "modal_price_roll_max_7",
    "modal_price_roll_mean_30", "modal_price_roll_std_30",
    "modal_price_roll_min_30", "modal_price_roll_max_30",
    "modal_price_change_7", "modal_price_change_30",
    "month", "week", "day_of_year", "season",
    "day_of_year_sin", "day_of_year_cos", "month_sin", "month_cos",
    "target_30d", "target_60d", "target_90d",
]
COL_STR = ", ".join(f'"{c}"' for c in BASE_COLS)

MAX_TRAIN = 500_000
MAX_VAL   = 100_000

# ── Walk-forward windows (strictly before FINAL TEST which starts 2023-04-26) ──
# Split config: train_end/val_start = 2020-10-20, val_end/test_start = 2023-04-26
# We carve 3 windows from the pre-test period:
WINDOWS = [
    {"name": "Window_1",
     "train_start": "2005-01-01", "train_end": "2018-01-01",
     "val_start":   "2018-01-01", "val_end":   "2019-10-01"},
    {"name": "Window_2",
     "train_start": "2005-01-01", "train_end": "2019-10-01",
     "val_start":   "2019-10-01", "val_end":   "2021-07-01"},
    {"name": "Window_3",
     "train_start": "2005-01-01", "train_end": "2021-07-01",
     "val_start":   "2021-07-01", "val_end":   "2023-04-26"},
]

# ── XGBoost config (user-specified best config) ─────────────────────────
XGB_PARAMS = dict(
    max_depth=8, learning_rate=0.03, min_child_weight=5,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0, reg_lambda=1,
    tree_method="hist", objective="reg:squarederror",
    eval_metric="mae", n_jobs=-1, random_state=42,
)

# ── Horizon configs (from task4_best_models.json) ────────────────────────
HORIZONS = {
    "30d": {"target": "target_30d", "n_est": 560, "features_set": "D"},
    "60d": {"target": "target_60d", "n_est": 462, "features_set": "E"},
    "90d": {"target": "target_90d", "n_est": 499, "features_set": "E"},
}

# ── Feature sets (from new_feature_config.json) ─────────────────────────
# Loaded at runtime to stay consistent with the experiment that produced the models
from app.services.xgb import SCHEMA
from scripts.causal_training import query_data, candidate_dir
FEATURE_SETS = SCHEMA["features"]


def calc_metrics(y_true, y_pred, y_prev):
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2   = float(r2_score(y_true, y_pred))
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    smape = float(np.mean(np.where(denom == 0, 0, np.abs(y_true - y_pred) / denom)) * 100)
    wape  = float(np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-8))
    dir_acc = float(np.mean(np.sign(y_true - y_prev) == np.sign(y_pred - y_prev)))
    return dict(MAE=mae, RMSE=rmse, R2=r2, sMAPE=smape, WAPE=wape, DirAcc=dir_acc)


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    OUT_DIR = candidate_dir('walk-forward')
    P("=" * 70)
    P("  WALK-FORWARD VALIDATION")
    P("=" * 70)

    con = duckdb.connect()

    results = {}
    leakage_audit = {}

    for w in WINDOWS:
        wn = w["name"]
        P(f"\n{'-'*60}")
        P(f"  {wn}  TRAIN: {w['train_start']} -> {w['train_end']}")
        P(f"           VAL:   {w['val_start']}  -> {w['val_end']}")
        P(f"{'-'*60}")

        results[wn] = {}
        leakage_audit[wn] = {"leakage_detected": False, "checks": []}

        for h_name, h_cfg in HORIZONS.items():
            target = h_cfg["target"]
            n_est  = h_cfg["n_est"]
            feat_key = h_cfg["features_set"]
            features = FEATURE_SETS[feat_key]

            P(f"\n  [{wn}] {h_name} (features={feat_key}, {len(features)} cols, n_est={n_est})")

            # ── Extract train ────────────────────────────────────────
            P(f"    Querying train rows ...", end="")
            t0 = time.time()
            df_train = query_data(con, w["train_start"], w["train_end"], target, MAX_TRAIN)
            df_val = query_data(con, w["val_start"], w["val_end"], target, MAX_VAL)
            P(f" {len(df_val):,} rows ({time.time()-t0:.1f}s)")

            # ── Leakage checks ───────────────────────────────────────
            train_max = df_train["Arrival_Date"].max()
            val_min   = df_val["Arrival_Date"].min()
            train_end_ts = pd.to_datetime(w["train_end"])

            check = {
                "horizon": h_name,
                "train_date_range": f"{df_train['Arrival_Date'].min()} -> {train_max}",
                "val_date_range":   f"{val_min} -> {df_val['Arrival_Date'].max()}",
                "train_max_before_val_start": bool(train_max + pd.Timedelta(days=int(h_name[:-1])) < pd.to_datetime(w["val_start"])),
                "val_min_at_or_after_val_start": bool(val_min >= pd.to_datetime(w["val_start"])),
                "no_overlap": bool(train_max < val_min),
            }
            if not (check["train_max_before_val_start"] and check["val_min_at_or_after_val_start"]):
                leakage_audit[wn]["leakage_detected"] = True
            leakage_audit[wn]["checks"].append(check)
            P(f"    Leakage check: overlap={not check['no_overlap']}")

            # ── Feature engineering ──────────────────────────────────
            P(f"    Engineering features ...", end="")
            t0 = time.time()

            P(f" done ({time.time()-t0:.1f}s)")

            # ── Prepare arrays ───────────────────────────────────────
            # Filter to features actually present (safety)
            avail_feats = [f for f in features if f in df_train.columns and f in df_val.columns]
            missing = set(features) - set(avail_feats)
            if missing:
                P(f"    WARNING: {len(missing)} features missing: {missing}")

            X_tr = df_train[avail_feats].replace([np.inf, -np.inf], np.nan).astype(np.float32)
            y_tr = df_train[target].values.astype(np.float32)
            X_vl = df_val[avail_feats].replace([np.inf, -np.inf], np.nan).astype(np.float32)
            y_vl = df_val[target].values.astype(np.float32)
            y_prev = df_val["Modal_Price"].values.astype(np.float32)

            # ── Train ────────────────────────────────────────────────
            P(f"    Training XGBoost (n_est={n_est}) ...", end="")
            t0 = time.time()
            model = xgb.XGBRegressor(**XGB_PARAMS, n_estimators=n_est)
            model.fit(X_tr, y_tr, verbose=False)
            train_time = time.time() - t0
            P(f" {train_time:.1f}s")

            # ── Predict & evaluate ───────────────────────────────────
            preds = model.predict(X_vl)
            metrics = calc_metrics(y_vl, preds, y_prev)
            metrics["train_samples"] = int(len(df_train))
            metrics["val_samples"]   = int(len(df_val))
            metrics["train_time"]    = round(train_time, 1)
            metrics["features_used"] = feat_key
            metrics["n_features"]    = len(avail_feats)

            results[wn][h_name] = metrics
            P(f"    -> MAE={metrics['MAE']:.1f}  RMSE={metrics['RMSE']:.1f}  "
              f"R2={metrics['R2']:.4f}  DirAcc={metrics['DirAcc']:.4f}")

            del model, df_train, df_val, X_tr, X_vl
            gc.collect()

    con.close()

    # ── Save results ─────────────────────────────────────────────────────
    P(f"\n{'='*70}")
    P("  SAVING RESULTS")
    P(f"{'='*70}")

    with open(os.path.join(OUT_DIR, "walk_forward_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    with open(os.path.join(OUT_DIR, "leakage_audit.json"), "w") as f:
        json.dump(leakage_audit, f, indent=2, default=str)

    rows = []
    for wn, wres in results.items():
        for hn, m in wres.items():
            rows.append({"Window": wn, "Horizon": hn, **m})
    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(OUT_DIR, "walk_forward_results.csv"), index=False)

    # ── Summary ──────────────────────────────────────────────────────────
    P(f"\n{'='*70}")
    P("  WALK-FORWARD SUMMARY")
    P(f"{'='*70}")

    ref_mae = {"30d": 511.1, "60d": 646.1, "90d": 717.4}

    for hn in ["30d", "60d", "90d"]:
        maes = [results[wn][hn]["MAE"] for wn in results]
        P(f"\n  {hn}:")
        for i, wn in enumerate(results):
            m = results[wn][hn]
            P(f"    {wn}: MAE={m['MAE']:.1f}  RMSE={m['RMSE']:.1f}  "
              f"R2={m['R2']:.4f}  sMAPE={m['sMAPE']:.2f}  "
              f"WAPE={m['WAPE']:.4f}  DirAcc={m['DirAcc']:.4f}  "
              f"train={m['train_samples']:,}  val={m['val_samples']:,}  "
              f"time={m['train_time']:.1f}s")
        mean_mae = np.mean(maes)
        std_mae  = np.std(maes)
        P(f"    Mean MAE: {mean_mae:.1f} +/- {std_mae:.1f}  "
          f"(ref={ref_mae[hn]:.1f}, Delta={mean_mae - ref_mae[hn]:+.1f})")

    # Overall leakage summary
    any_leak = any(la["leakage_detected"] for la in leakage_audit.values())
    P(f"\n  Leakage audit: {'FAIL !!' if any_leak else 'PASS OK'}")

    P(f"\n  Files saved:")
    P(f"    {OUT_DIR}/walk_forward_results.json")
    P(f"    {OUT_DIR}/walk_forward_results.csv")
    P(f"    {OUT_DIR}/leakage_audit.json")
    P(f"\n{'='*70}")
    P("  DONE — walk-forward validation complete.")
    P(f"{'='*70}")


if __name__ == "__main__":
    main()
