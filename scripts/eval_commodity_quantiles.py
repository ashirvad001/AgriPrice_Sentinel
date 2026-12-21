import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from scripts.run_final_evaluation_and_freeze import (
    PARQUET,
    FINAL_TEST_START,
    FINAL_TEST_END,
    MAX_TRAIN_STATS_ROWS,
    MAX_TEST_EVAL_SAMPLES,
    FEATURE_SETS,
    HORIZON_CONFIGS,
    add_features,
    add_hist_stats,
)

def evaluate_per_commodity():
    con = duckdb.connect()
    base_cols = [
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
    col_str = ", ".join(f'"{c}"' for c in base_cols)

    df_train_stats = con.execute(f"""
        SELECT {col_str}
        FROM '{PARQUET}'
        WHERE Arrival_Date >= '2005-01-01' AND Arrival_Date < '2020-10-20'
          AND (is_interpolated = 0 OR is_interpolated = false)
          AND Modal_Price > 0
        LIMIT {MAX_TRAIN_STATS_ROWS}
    """).df()

    df_test_raw = con.execute(f"""
        SELECT {col_str}
        FROM '{PARQUET}'
        WHERE Arrival_Date >= '{FINAL_TEST_START}' AND Arrival_Date <= '{FINAL_TEST_END}'
          AND (is_interpolated = 0 OR is_interpolated = false)
          AND Modal_Price > 0
          AND target_30d IS NOT NULL AND target_60d IS NOT NULL AND target_90d IS NOT NULL
        LIMIT {MAX_TEST_EVAL_SAMPLES}
    """).df()
    con.close()

    df_test = add_features(df_test_raw)
    add_hist_stats(df_train_stats, df_test)

    top_comms = df_test["Commodity"].value_counts().head(8).index.tolist()

    per_comm_prob = {}
    for h in ["30d", "60d", "90d"]:
        cfg = HORIZON_CONFIGS[h]
        y_true = df_test[cfg["target"]].values
        comps = cfg["prob_components"]
        weights = cfg["reg_weights"]
        q_preds = {}
        for q in ["P10", "P50", "P90"]:
            q_ens = np.zeros_like(y_true, dtype=np.float64)
            for c in comps:
                m = xgb.Booster()
                m.load_model(f"data/models/probabilistic/quantile_{h}_{q}_{c}.json")
                q_ens += weights[c] * m.predict(xgb.DMatrix(df_test[FEATURE_SETS[c]]))
            q_preds[q] = q_ens

        df_test[f"p10_{h}"] = q_preds["P10"]
        df_test[f"p50_{h}"] = q_preds["P50"]
        df_test[f"p90_{h}"] = q_preds["P90"]
        df_test[f"in_{h}"] = (y_true >= q_preds["P10"]) & (y_true <= q_preds["P90"])
        df_test[f"cross_{h}"] = (q_preds["P10"] > q_preds["P50"]) | (q_preds["P50"] > q_preds["P90"])

        per_comm_prob[h] = {}
        for comm in top_comms:
            sub = df_test[df_test["Commodity"] == comm]
            cov = float(sub[f"in_{h}"].mean() * 100.0)
            mw = float((sub[f"p90_{h}"] - sub[f"p10_{h}"]).mean())
            cr = float(sub[f"cross_{h}"].mean() * 100.0)
            per_comm_prob[h][comm] = {
                "count": len(sub),
                "coverage_pct": round(cov, 2),
                "mean_width_inr": round(mw, 2),
                "crossing_rate_pct": round(cr, 2),
            }

    with open("evaluation_results/final_audit/per_commodity_quantiles.json", "w", encoding="utf-8") as f:
        json.dump(per_comm_prob, f, indent=2)

    print("Per-commodity probabilistic quantiles calculated successfully:")
    print(json.dumps(per_comm_prob, indent=2))

if __name__ == "__main__":
    evaluate_per_commodity()
