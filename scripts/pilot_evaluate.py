"""Matched comparisons. Freeze a validation decision before scoring the later archive."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.point_candidate import PointBundle, FEATURES, OBJECTIVES, HORIZONS, digest
from scripts.pilot_data import PRIORITY, PERIODS, file_id
from scripts.pilot_train import load_frame, resources, peak_mb

MARKET = ["state", "district", "market"]
RULE = ("On all validation labels per horizon, select lowest MAE among persistence and point models "
        "with no nonpositive validation prices and RMSE no worse than persistence. Ties favor persistence.")


def coverage(frame):
    return dict(rows=len(frame), days=frame.Arrival_Date.nunique(), crops=frame.crop.nunique(),
                states=frame.state.nunique(), markets=len(frame[MARKET].drop_duplicates()),
                series=frame.series_id.nunique(), price_range=[float(frame.price.min()), float(frame.price.max())],
                priority={k: int((frame.crop == k).sum()) for k in PRIORITY})


def groups(df, keys):
    by = df.groupby(keys, sort=True)
    out = by.agg(n=("ae", "size"), mae=("ae", "mean"), mse=("se", "mean"), bias=("error", "mean"),
                 smape_pct=("smape", "mean"), direction_pct=("direction", "mean"),
                 nonpositive=("invalid", "sum"), baseline=("base", "mean"),
                 scale=("actual", "mean"), maximum=("ae", "max"))
    out["rmse"] = np.sqrt(out.pop("mse"))
    out["wape_pct"] = 100*out.mae/out.pop("scale")
    out["mae_gain_pct"] = 100*(1-out.mae/out.baseline.replace(0, np.nan))
    percentiles = by.ae.quantile([.5, .9, .95, .99]).unstack()
    percentiles.columns = ["median", "p90", "p95", "p99"]
    return out.join(percentiles).reset_index()


def errors(df, name):
    err = df[name]-df.actual
    return df.assign(error=err, ae=err.abs(), se=err**2, invalid=(df[name] <= 0).astype(int),
        base=(df.price-df.actual).abs(), smape=200*err.abs()/(df.actual+df[name].abs()),
        direction=100*(np.sign(df[name]-df.price) == np.sign(df.actual-df.price)).astype(float))


def select(rows):
    base = next(r for r in rows if r["model"] == "persistence")
    return min((r for r in rows if r["nonpositive"] == 0 and r["rmse"] <= base["rmse"]),
               key=lambda r: (r["mae"], r["model"] != "persistence"))["model"]


def evaluate(folder, output, bundle, pin, decision=None):
    resources()
    package = PointBundle(bundle, pin)
    split = "retrospective" if decision else "validation"
    code = digest(__file__)
    if decision:
        selection = json.loads(decision.read_text())
        if (selection["pin"] != pin or selection["split"] != "validation"
                or selection["evaluator"] != code or selection["rule"] != RULE):
            raise ValueError("Select using validation and the same frozen package and evaluation code first")
    shards = [file_id(p) for p in sorted((folder/split).glob("*.parquet"))]
    if not decision and package.manifest["membership"][split]["shards"] != shards:
        raise ValueError("Validation membership changed")
    output.mkdir(parents=True, exist_ok=False)
    frame = load_frame(folder, split)
    report = dict(split=split, pin=pin, evaluator=code, rule=RULE, created_utc=datetime.now(timezone.utc).isoformat(),
                  validation_sha256=digest(decision) if decision else None,
                  selected=selection["selected"] if decision else {}, shards=shards,
                  sources=json.loads((folder/"sources.json").read_text()), coverage=coverage(frame),
                  before_sampling=int(frame.groupby("Arrival_Date").eligible_at_origin.first().sum()),
                  horizons={})
    if not decision:
        train = pd.read_parquet(folder/"train-membership.parquet")
        report["training"] = dict(origins=coverage(train), any_label=coverage(
            train[train[[f"target_{h}d" for h in HORIZONS]].notna().any(axis=1)]),
            by_horizon={str(h):coverage(train[train[f"target_{h}d"].notna()]) for h in HORIZONS})
        del train
    metrics, tails, detail = [], [], {"crop": [], "market": [], "segments": []}
    for h in HORIZONS:
        part = frame[frame[f"target_{h}d"].notna()]
        obs = part[["series_id","crop",*MARKET,"Arrival_Date","price","count_30","lag_7"]].copy()
        obs["actual"], obs["target_date"] = part[f"target_{h}d"], part[f"target_date_{h}d"]
        obs["seasonal"], obs["persistence"] = part[f"seasonal_{h}d"], obs.price
        for kind in OBJECTIVES:
            obs[kind] = package.predict(part[list(FEATURES)], h, kind, audit=True)
        obs.to_parquet(output/f"scored-{h}.parquet", index=False)
        report["horizons"][str(h)] = dict(coverage(obs), seasonal_n=int(obs.seasonal.notna().sum()),
            in_bounds=int((frame.Arrival_Date + pd.Timedelta(days=h) < str(PERIODS[split][1])).sum()),
            first_target=str(obs.target_date.min().date()), last_target=str(obs.target_date.max().date()))
        for cohort, sample in (("all", obs), ("common", obs.dropna(subset=["seasonal"]))):
            names = ["persistence", *OBJECTIVES] + (["seasonal"] if cohort == "common" else [])
            if sample.empty:
                continue
            comparison = []
            for name in names:
                ids = dict(split=split, days=h, cohort=cohort, model=name)
                df = errors(sample, name)
                summary = groups(df.assign(**ids), list(ids)).to_dict("records")[0]
                metrics.append(summary)
                comparison.append(summary)
                for key, fields in (("market", MARKET), ("crop", ["crop"])):
                    detail[key].append(groups(df, fields).assign(**ids))
                if cohort == "all":
                    for label, condition in (("origin_ge_10000", df.price >= 10000),
                                             ("under_10_reports_in_30d", df.count_30 < 10),
                                             ("lag7_missing", df.lag_7.isna())):
                        detail["segments"].append(groups(df.assign(flag=condition), ["flag"])
                                                  .assign(segment=label, **ids))
                    tails.append(df.nlargest(10, "ae").assign(**ids, prediction=lambda x: x[name])[
                        [*ids,"series_id","crop",*MARKET,"Arrival_Date","target_date","count_30",
                         "price","prediction","actual","ae"]])
            if cohort == "all" and not decision:
                report["selected"][str(h)] = select(comparison)
    for key, tables in {**detail, "extremes":tails, "summary":[pd.DataFrame(metrics)]}.items():
        table = pd.concat(tables, ignore_index=True)
        # Quote potentially active spreadsheet formulas from external market labels.
        for col in ["crop", *MARKET]:
            if col in table:
                unsafe = table[col].str.match(r"^[=+@-]")
                table.loc[unsafe, col] = "'" + table.loc[unsafe, col]
        table.to_csv(output/(key+".csv"), index=False, float_format="%.8f")
    report.update(peak_mb=peak_mb(), outputs=[file_id(p) for p in sorted(output.iterdir())])
    with (output/"report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(split, report["selected"], digest(output/"report.json"), "peak MB", peak_mb())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--decision", type=Path, help="Validation report required to score later observations")
    evaluate(**vars(parser.parse_args()))
