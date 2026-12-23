"""
XGBoost Ensemble Evaluation — Leakage-Safe
============================================
Tasks:
  1. Train C/D/E feature-set models per horizon on SAME validation rows
  2. Test ensemble methods (simple avg, pairwise avg, val-weighted)
  3. Full metrics comparison
  4. Honest assessment of ensemble value
  5. Walk-forward confirmation (same 3 windows)
  6. Leakage audit

Does NOT:
  - Touch FINAL TEST (>= 2023-04-26)
  - Modify forecast_dataset.parquet, split_config.json, preprocessor.json
  - Create new parquet files
  - Train TFT / BiLSTM
  - Use future information
"""

import os, sys, json, time, gc, itertools

# Fix Windows cp1252 encoding issues

import numpy as np
import pandas as pd
import xgboost as xgb
import duckdb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

P = lambda *a, **kw: (print(*a, **kw), sys.stdout.flush())

# ── Paths ────────────────────────────────────────────────────────────────
PARQUET = "data/processed/forecast_dataset.parquet"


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

# ── Development split (strictly before FINAL TEST) ──────────────────────
# train_end / val_start = 2020-10-20
# val_end / test_start  = 2023-04-26  (FINAL TEST boundary — never crossed)
DEV_TRAIN_START = "2005-01-01"
DEV_TRAIN_END   = "2020-10-20"
DEV_VAL_START   = "2020-10-20"
DEV_VAL_END     = "2023-04-26"

# ── Walk-forward windows (same as walk_forward.py) ──────────────────────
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

# ── XGBoost config (best tuned — same as walk_forward.py) ───────────────
XGB_PARAMS = dict(
    max_depth=8, learning_rate=0.03, min_child_weight=5,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0, reg_lambda=1,
    tree_method="hist", objective="reg:squarederror",
    eval_metric="mae", n_jobs=-1, random_state=42,
)

# ── Horizon configs (from task4_best_models.json) ────────────────────────
HORIZONS = {
    "30d": {"target": "target_30d", "n_est": 560, "best_feat": "D"},
    "60d": {"target": "target_60d", "n_est": 462, "best_feat": "E"},
    "90d": {"target": "target_90d", "n_est": 499, "best_feat": "E"},
}

# Feature sets to ensemble
ENSEMBLE_FEAT_SETS = ["C", "D", "E"]

# ── Feature sets (from new_feature_config.json) ─────────────────────────
from app.services.xgb import SCHEMA
from scripts.causal_training import CHECKS, query_data, candidate_dir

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





def prepare_features(df_train, df_val):
    # query_data has already engineered inputs using as-of peer groups and warm-up references.
    return df_train, df_val


def get_Xy(df, features, target):
    """Extract feature matrix and target from dataframe."""
    avail = [f for f in features if f in df.columns]
    X = df[avail].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    y = df[target].values.astype(np.float32)
    return X, y, avail


def train_predict(X_tr, y_tr, X_vl, n_est):
    """Train XGBoost and predict on validation."""
    model = xgb.XGBRegressor(**XGB_PARAMS, n_estimators=n_est)
    model.fit(X_tr, y_tr, verbose=False)
    preds = model.predict(X_vl)
    del model
    gc.collect()
    return preds


def compute_val_weights(preds_dict, y_true):
    """Compute validation-weighted ensemble weights from inverse MAE."""
    maes = {}
    for name, preds in preds_dict.items():
        maes[name] = mean_absolute_error(y_true, preds)

    # Inverse MAE weighting
    inv_maes = {k: 1.0 / v for k, v in maes.items()}
    total = sum(inv_maes.values())
    weights = {k: v / total for k, v in inv_maes.items()}
    return weights, maes


def weighted_ensemble(preds_dict, weights):
    """Combine predictions using weights."""
    result = None
    for name, w in weights.items():
        if result is None:
            result = w * preds_dict[name]
        else:
            result += w * preds_dict[name]
    return result


# ══════════════════════════════════════════════════════════════════════════
#  TASK 1 & 2 & 3: Development split evaluation
# ══════════════════════════════════════════════════════════════════════════
def run_dev_evaluation(con):
    """Train C/D/E models on dev split, test all ensemble methods."""
    P("=" * 70)
    P("  TASK 1-3: DEVELOPMENT SPLIT EVALUATION")
    P("=" * 70)

    all_results = {}
    all_weights = {}
    all_correlations = {}

    for h_name, h_cfg in HORIZONS.items():
        target   = h_cfg["target"]
        n_est    = h_cfg["n_est"]
        best_fs  = h_cfg["best_feat"]

        P(f"\n{'─'*60}")
        P(f"  Horizon: {h_name} (target={target}, n_est={n_est})")
        P(f"{'─'*60}")

        # ── Load data (same rows for all feature sets) ──────────────
        P(f"  Loading train data ...", end="")
        t0 = time.time()
        df_train_raw = query_data(con, DEV_TRAIN_START, DEV_TRAIN_END, target, MAX_TRAIN)
        P(f" {len(df_train_raw):,} rows ({time.time()-t0:.1f}s)")

        P(f"  Loading val data ...", end="")
        t0 = time.time()
        df_val_raw = query_data(con, DEV_VAL_START, DEV_VAL_END, target, MAX_VAL)
        P(f" {len(df_val_raw):,} rows ({time.time()-t0:.1f}s)")

        # ── Feature engineering ─────────────────────────────────────
        P(f"  Engineering features ...", end="")
        t0 = time.time()
        df_train, df_val = prepare_features(df_train_raw.copy(), df_val_raw.copy())
        P(f" done ({time.time()-t0:.1f}s)")

        y_val  = df_val[target].values.astype(np.float32)
        y_prev = df_val["Modal_Price"].values.astype(np.float32)

        # ── Train C/D/E models on SAME data ─────────────────────────
        preds = {}
        model_metrics = {}

        for fs_name in ENSEMBLE_FEAT_SETS:
            features = FEATURE_SETS[fs_name]
            P(f"\n  Training {fs_name} model ({len(features)} features) ...", end="")
            t0 = time.time()

            X_tr, y_tr, avail = get_Xy(df_train, features, target)
            X_vl, _, _        = get_Xy(df_val, features, target)

            preds[fs_name] = train_predict(X_tr, y_tr, X_vl, n_est)
            train_time = time.time() - t0
            P(f" {train_time:.1f}s")

            m = calc_metrics(y_val, preds[fs_name], y_prev)
            m["train_time"] = round(train_time, 1)
            m["n_features"] = len(avail)
            model_metrics[fs_name] = m
            P(f"    {fs_name}: MAE={m['MAE']:.1f}  RMSE={m['RMSE']:.1f}  "
              f"R2={m['R2']:.4f}  DirAcc={m['DirAcc']:.4f}")

        # ── Prediction correlations ─────────────────────────────────
        corr = {}
        for a, b in itertools.combinations(ENSEMBLE_FEAT_SETS, 2):
            r = float(np.corrcoef(preds[a], preds[b])[0, 1])
            corr[f"{a}_{b}"] = round(r, 6)
        all_correlations[h_name] = corr
        P(f"\n  Prediction correlations:")
        for pair, r in corr.items():
            P(f"    {pair}: {r:.6f}")

        # ── Ensemble methods ────────────────────────────────────────
        P(f"\n  Testing ensemble methods ...")

        ensemble_results = {}

        # A. Best single model
        best_single = min(model_metrics, key=lambda k: model_metrics[k]["MAE"])
        ensemble_results["best_single"] = {
            "method": f"Best single ({best_single})",
            "feature_set": best_single,
            **model_metrics[best_single],
        }
        P(f"    Best single: {best_single} -> MAE={model_metrics[best_single]['MAE']:.1f}")

        # B. Simple average (C+D+E)
        avg_pred = np.mean([preds[fs] for fs in ENSEMBLE_FEAT_SETS], axis=0)
        m = calc_metrics(y_val, avg_pred, y_prev)
        ensemble_results["avg_CDE"] = {"method": "Average(C,D,E)", **m}
        P(f"    Avg(C,D,E): MAE={m['MAE']:.1f}")

        # C. Two-model averages
        for a, b in itertools.combinations(ENSEMBLE_FEAT_SETS, 2):
            pair_pred = np.mean([preds[a], preds[b]], axis=0)
            m = calc_metrics(y_val, pair_pred, y_prev)
            key = f"avg_{a}{b}"
            ensemble_results[key] = {"method": f"Average({a},{b})", **m}
            P(f"    Avg({a},{b}): MAE={m['MAE']:.1f}")

        # D. Validation-weighted ensemble
        weights, component_maes = compute_val_weights(preds, y_val)
        all_weights[h_name] = weights
        P(f"\n  Validation weights: {', '.join(f'{k}={v:.4f}' for k, v in weights.items())}")

        wtd_pred = weighted_ensemble(preds, weights)
        m = calc_metrics(y_val, wtd_pred, y_prev)
        ensemble_results["weighted_CDE"] = {"method": "Weighted(C,D,E)", "weights": weights, **m}
        P(f"    Weighted(C,D,E): MAE={m['MAE']:.1f}")

        # Two-model weighted ensembles
        for a, b in itertools.combinations(ENSEMBLE_FEAT_SETS, 2):
            pair_preds = {a: preds[a], b: preds[b]}
            pair_weights, _ = compute_val_weights(pair_preds, y_val)
            pair_wtd = weighted_ensemble(pair_preds, pair_weights)
            m = calc_metrics(y_val, pair_wtd, y_prev)
            key = f"weighted_{a}{b}"
            ensemble_results[key] = {
                "method": f"Weighted({a},{b})",
                "weights": pair_weights,
                **m,
            }
            P(f"    Weighted({a},{b}): MAE={m['MAE']:.1f}  "
              f"(w={', '.join(f'{k}={v:.4f}' for k, v in pair_weights.items())})")

        # ── Persistence baseline ────────────────────────────────────
        persist_m = calc_metrics(y_val, y_prev, y_prev)
        ensemble_results["persistence"] = {"method": "Persistence (baseline)", **persist_m}
        P(f"\n  Persistence baseline: MAE={persist_m['MAE']:.1f}")

        # ── Store individual model results too ──────────────────────
        for fs_name in ENSEMBLE_FEAT_SETS:
            ensemble_results[f"single_{fs_name}"] = {
                "method": f"Single {fs_name}",
                **model_metrics[fs_name],
            }

        all_results[h_name] = ensemble_results

        del df_train, df_val, df_train_raw, df_val_raw, preds
        gc.collect()

    return all_results, all_weights, all_correlations


# ══════════════════════════════════════════════════════════════════════════
#  TASK 4: Determine if ensemble is worth keeping
# ══════════════════════════════════════════════════════════════════════════
def evaluate_ensemble_value(results):
    """Determine the best method per horizon and if ensemble beats single."""
    P("\n" + "=" * 70)
    P("  TASK 4: ENSEMBLE VALUE ASSESSMENT")
    P("=" * 70)

    decisions = {}

    for h_name in HORIZONS:
        hr = results[h_name]

        # Find best single model
        single_keys = [k for k in hr if k.startswith("single_")]
        best_single_key = min(single_keys, key=lambda k: hr[k]["MAE"])
        best_single_mae = hr[best_single_key]["MAE"]
        best_single_name = hr[best_single_key]["method"]

        # Find best ensemble
        ens_keys = [k for k in hr if k.startswith("avg_") or k.startswith("weighted_")]
        best_ens_key = min(ens_keys, key=lambda k: hr[k]["MAE"])
        best_ens_mae = hr[best_ens_key]["MAE"]
        best_ens_name = hr[best_ens_key]["method"]

        # Find overall best
        all_model_keys = single_keys + ens_keys
        best_overall_key = min(all_model_keys, key=lambda k: hr[k]["MAE"])
        best_overall_mae = hr[best_overall_key]["MAE"]

        improvement = best_single_mae - best_ens_mae
        improvement_pct = (improvement / best_single_mae) * 100

        # Threshold: ensemble must improve MAE by at least 0.5% to be "meaningful"
        ensemble_worth_it = improvement_pct > 0.5

        decisions[h_name] = {
            "best_single": best_single_name,
            "best_single_MAE": round(best_single_mae, 1),
            "best_ensemble": best_ens_name,
            "best_ensemble_MAE": round(best_ens_mae, 1),
            "improvement_MAE": round(improvement, 1),
            "improvement_pct": round(improvement_pct, 2),
            "ensemble_recommended": ensemble_worth_it,
            "best_overall": hr[best_overall_key]["method"],
            "best_overall_MAE": round(best_overall_mae, 1),
            "best_overall_key": best_overall_key,
        }

        P(f"\n  {h_name}:")
        P(f"    Best single:   {best_single_name} -> MAE={best_single_mae:.1f}")
        P(f"    Best ensemble: {best_ens_name} -> MAE={best_ens_mae:.1f}")
        P(f"    Improvement:   {improvement:.1f} ({improvement_pct:.2f}%)")
        P(f"    Verdict:       {'✓ KEEP ensemble' if ensemble_worth_it else '✗ Ensemble NOT worth keeping'}")

    return decisions


# ══════════════════════════════════════════════════════════════════════════
#  TASK 5: Walk-forward confirmation
# ══════════════════════════════════════════════════════════════════════════
def run_walk_forward(con):
    """Run walk-forward for best ensemble config per horizon."""
    P("\n" + "=" * 70)
    P("  TASK 5: WALK-FORWARD CONFIRMATION")
    P("=" * 70)

    wf_results = {}

    for h_name, h_cfg in HORIZONS.items():
        target = h_cfg["target"]
        n_est  = h_cfg["n_est"]

        P(f"\n{'─'*60}")
        P(f"  {h_name}: Walk-forward policy = equal CDE")
        P(f"{'─'*60}")

        wf_results[h_name] = {"windows": {}, "config": "avg_CDE"}
        window_maes = []

        for w in WINDOWS:
            wn = w["name"]
            P(f"\n  [{wn}] Train: {w['train_start']} -> {w['train_end']}")
            P(f"          Val:   {w['val_start']}  -> {w['val_end']}")

            # Load data
            P(f"    Loading data ...", end="")
            t0 = time.time()
            df_train_raw = query_data(con, w["train_start"], w["train_end"], target, MAX_TRAIN)
            df_val_raw   = query_data(con, w["val_start"], w["val_end"], target, MAX_VAL)
            P(f" train={len(df_train_raw):,}, val={len(df_val_raw):,} ({time.time()-t0:.1f}s)")

            # Feature engineering
            df_train, df_val = prepare_features(df_train_raw.copy(), df_val_raw.copy())

            y_val  = df_val[target].values.astype(np.float32)
            y_prev = df_val["Modal_Price"].values.astype(np.float32)

            # Fixed before all folds. Never reuse later validation-selected weights.
            preds = []
            for fs_name in ("C", "D", "E"):
                names = FEATURE_SETS[fs_name]
                X_tr, y_tr, _ = get_Xy(df_train, names, target)
                X_vl, _, _ = get_Xy(df_val, names, target)
                preds.append(train_predict(X_tr, y_tr, X_vl, n_est))
            final_preds = np.mean(preds, axis=0)

            metrics = calc_metrics(y_val, final_preds, y_prev)
            metrics["train_samples"] = int(len(df_train))
            metrics["val_samples"]   = int(len(df_val))
            wf_results[h_name]["windows"][wn] = metrics
            window_maes.append(metrics["MAE"])

            P(f"    -> MAE={metrics['MAE']:.1f}  RMSE={metrics['RMSE']:.1f}  "
              f"R2={metrics['R2']:.4f}  DirAcc={metrics['DirAcc']:.4f}")

            del df_train, df_val, df_train_raw, df_val_raw
            gc.collect()

        mean_mae = float(np.mean(window_maes))
        std_mae  = float(np.std(window_maes))
        wf_results[h_name]["mean_MAE"] = round(mean_mae, 1)
        wf_results[h_name]["std_MAE"]  = round(std_mae, 1)
        P(f"  {h_name} fixed equal-weight CDE, mean MAE {mean_mae:.1f} ± {std_mae:.1f}")

    return wf_results


# ══════════════════════════════════════════════════════════════════════════
#  TASK 6: Leakage Audit
# ══════════════════════════════════════════════════════════════════════════
def run_leakage_audit(decisions):
    """Comprehensive leakage audit."""
    P("\n" + "=" * 70)
    P("  TASK 6: LEAKAGE AUDIT")
    P("=" * 70)

    checks = list(CHECKS)
    overall_clean = bool(checks) and all(c["passed"] for c in checks)

    for c in checks:
        status = "PASS" if c["passed"] else "FAIL"
        P(f"  [{status}] {c['check']}")

    P(f"\n  Overall: {'CLEAN' if overall_clean else 'LEAKAGE DETECTED!!'}")

    return {"checks": checks, "overall_clean": overall_clean}


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    OUT_DIR = candidate_dir("ensemble")
    P("=" * 70)
    P("  XGBOOST ENSEMBLE EVALUATION")
    P("  Leakage-safe · Same val rows · Honest assessment")
    P("=" * 70)

    con = duckdb.connect()
    t_start = time.time()

    # ── Tasks 1-3: Dev evaluation ────────────────────────────────────
    dev_results, all_weights, all_correlations = run_dev_evaluation(con)

    # ── Task 4: Assess ensemble value ────────────────────────────────
    decisions = evaluate_ensemble_value(dev_results)

    # ── Task 5: Walk-forward confirmation ────────────────────────────
    wf_results = run_walk_forward(con)

    con.close()

    # ── Task 6: Leakage audit ────────────────────────────────────────
    leakage = run_leakage_audit(decisions)

    total_time = time.time() - t_start

    # ══════════════════════════════════════════════════════════════════
    #  Save results
    # ══════════════════════════════════════════════════════════════════
    P("\n" + "=" * 70)
    P("  SAVING RESULTS")
    P("=" * 70)

    # ensemble_results.json — comprehensive
    output = {
        "dev_evaluation": dev_results,
        "decisions": decisions,
        "walk_forward": wf_results,
        "correlations": all_correlations,
        "total_time_seconds": round(total_time, 1),
    }
    with open(os.path.join(OUT_DIR, "ensemble_results.json"), "w") as f:
        json.dump(output, f, indent=2, default=str)

    # ensemble_results.csv — flat table
    rows = []
    for h_name, hr in dev_results.items():
        for method_key, m in hr.items():
            row = {"horizon": h_name, "method_key": method_key}
            for k, v in m.items():
                if k != "weights":
                    row[k] = v
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "ensemble_results.csv"), index=False)

    # ensemble_weights.json
    with open(os.path.join(OUT_DIR, "ensemble_weights.json"), "w") as f:
        json.dump(all_weights, f, indent=2)

    # leakage_audit.json
    with open(os.path.join(OUT_DIR, "leakage_audit.json"), "w") as f:
        json.dump(leakage, f, indent=2)

    # ══════════════════════════════════════════════════════════════════
    #  FINAL REPORT
    # ══════════════════════════════════════════════════════════════════
    P("\n" + "=" * 70)
    P("  FINAL REPORT")
    P("=" * 70)

    for h_name in HORIZONS:
        dec = decisions[h_name]
        wf  = wf_results[h_name]

        P(f"\n  {h_name}:")
        P(f"    1. Best single model:    {dec['best_single']}")
        P(f"    2. Best ensemble:        {dec['best_ensemble']}")
        P(f"    3. Single-model MAE:     {dec['best_single_MAE']}")
        P(f"    4. Ensemble MAE:         {dec['best_ensemble_MAE']}")
        P(f"    5. Improvement:          {dec['improvement_MAE']} ({dec['improvement_pct']:.2f}%)")
        P(f"    6. WF mean MAE:          {wf['mean_MAE']} ± {wf['std_MAE']}")
        P(f"    7. Pred correlations:    {all_correlations[h_name]}")
        P(f"    8. Ensemble worth it?    {'YES' if dec['ensemble_recommended'] else 'NO'}")

    P(f"\n  9. Leakage audit:          {'PASS' if leakage['overall_clean'] else 'FAIL'}")
    P(f"\n  10. Files created:")
    P(f"      {OUT_DIR}/ensemble_results.json")
    P(f"      {OUT_DIR}/ensemble_results.csv")
    P(f"      {OUT_DIR}/ensemble_weights.json")
    P(f"      {OUT_DIR}/leakage_audit.json")
    P(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f}min)")

    P("\n" + "=" * 70)
    P("  DONE — Ensemble evaluation complete. STOPPING HERE.")
    P("  No probabilistic forecasting, deep learning, or FINAL TEST.")
    P("=" * 70)


if __name__ == "__main__":
    main()
