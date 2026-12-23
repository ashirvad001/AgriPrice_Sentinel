"""Retrospective audit only. Never overwrite, select, tune or freeze models here."""
import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from app.services.xgb import HORIZONS, SCHEMA, features, registry
from scripts.build_targets import batches, eligible, PARTITIONS


def metrics(group):
    actual = group.actual.to_numpy()
    price = group.Modal_Price.to_numpy(dtype=float)
    row = dict(n=len(group), commodities=group.Commodity.nunique(), states=group.State.nunique(),
               markets=group[["State", "District", "Market"]].drop_duplicates().shape[0],
               days=group.Arrival_Date.nunique())
    for name, pred in (("persistence", price), ("xgb", group.pred.to_numpy())):
        diff = abs(pred - actual)
        row.update({name + "_" + k: float(v) for k, v in dict(
            mae=diff.mean(), rmse=np.sqrt(np.mean(diff**2)), wape_pct=100*diff.sum()/actual.sum(),
            smape_pct=200*np.mean(diff/(abs(pred)+actual)),
            direction_pct=100*np.mean(np.sign(pred-price) == np.sign(actual-price))).items()})
    row["mae_gain_pct"] = (100*(1-row["xgb_mae"]/row["persistence_mae"])
                           if row["persistence_mae"] else None)
    row.update(coverage_pct=float(100*np.mean((group.low<=actual) & (actual<=group.high))),
               mean_width=float((group.high-group.low).mean()),
               class_accuracy_pct=float(100*np.mean(group.direction==np.where(
                   actual<price*.95, 0, np.where(actual>price*1.05, 2, 1)))),
               crossed=int(group.crossed.sum()), invalid=int(group.invalid.sum()))
    return row


def evaluate(con, model, split, stride):
    for batch in batches(con, split, stride):
        raw = batch.df()
        supported = (raw.Commodity.isin(model.references["Commodity"])
                     & raw.Market.isin(model.references["Market"]))
        for h in HORIZONS:
            mask = eligible(raw, split, h)
            # Labels and target dates never enter feature engineering or sampling of peers.
            df = raw.loc[mask & supported].copy()
            if df.empty:
                continue
            frame = features(df.drop(columns=df.filter(regex="^target_").columns), model.references)
            out = model.predict(frame, h)
            q = np.column_stack([out[k] for k in ("P10", "P50", "P90")])
            sorted_q = np.sort(q, axis=1)
            result = df[["Commodity", "Market", "State", "District", "Variety", "Grade",
                         "Arrival_Date", "Modal_Price"]].copy()
            result["horizon"] = h
            result["actual"] = df[f"target_{h}d"]
            result["pred"] = out["regression"]
            result["low"], result["high"] = sorted_q[:, 0], sorted_q[:, 2]
            result["crossed"] = (sorted_q != q).any(axis=1)
            result["invalid"] = (result.pred <= 0) | (result.low <= 0)
            result["direction"] = out["direction"].argmax(axis=1)
            yield result, int((mask & ~supported).sum())


def main(default_split="retrospective"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, default=17, help="Fixed calendar step, chosen before scoring")
    args = parser.parse_args()
    model = registry(args.bundle)
    args.output.mkdir(parents=True, exist_ok=False)
    unsupported = dict.fromkeys(HORIZONS, 0)
    frames = []
    with duckdb.connect(config={"threads": 3, "memory_limit": "2GB"}) as con:
        for df, excluded in evaluate(con, model, default_split, args.stride):
            h = int(df.horizon.iloc[0])
            unsupported[h] += excluded
            frames.append(df)
            print(default_split, h, len(df), flush=True)
    data = pd.concat(frames, ignore_index=True).sort_values(
        ["horizon", "Arrival_Date", "State", "District", "Market", "Commodity", "Variety", "Grade"])
    report = dict(status="retrospective development only", version=SCHEMA["version"],
                  period=list(map(str, PARTITIONS[default_split])), end_exclusive=True,
                  stride=args.stride, unsupported=unsupported,
                  metrics={int(h): metrics(g) for h, g in data.groupby("horizon")})
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    pd.DataFrame([dict(horizon=h, commodity=c, **metrics(g))
                  for (h, c), g in data.groupby(["horizon", "Commodity"])]).to_csv(
                      args.output / "by-commodity.csv", index=False)
    data.groupby(["horizon", "State", "District", "Market"]).size().rename("n").to_csv(
        args.output / "by-market.csv")


if __name__ == "__main__":
    main()
