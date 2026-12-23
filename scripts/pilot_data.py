"""Bounded annual reads, calendar sampling and immutable point-model membership."""
from datetime import date, timedelta
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from app.market_data import FIELDS, canonical, observation_names, make_series
from app.services.point_candidate import features, digest, LOOKBACK
from scripts.build_targets import RAW, HORIZONS, VALID, TEST, eligible
from scripts.causal_training import WARMUP_END

SEED = 4107
# Start, exclusive label boundary, calendar stride and maximum origins per day.
PERIODS = {
    "train": (date(2016, 1, 1), VALID, 29, 3700),
    "validation": (VALID, TEST, 41, 2200),
    "retrospective": (TEST, date(2025, 10, 1), 41, 2200),
}
PRIORITY = ("wheat", "rice", "potato", "onion", "tomato")
COLUMNS = ("commodity", "state", "district", "market", "variety", "grade")


def source_files(first, last):
    return [RAW / f"{y}.parquet" for y in range(first.year, (last-timedelta(days=1)).year+1)]


def file_id(path):
    return dict(name=path.name, bytes=path.stat().st_size, sha256=digest(path))


class Archive:
    """Dictionary-encode labels once per file, deduplicate by canonical series and day."""
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.ids, self.labels, self.files = {}, [], {}
        self.con = duckdb.connect(config={"threads": 2, "memory_limit": "640MB",
            "preserve_insertion_order": False, "temp_directory": str(self.folder / "spill"),
            "max_temp_directory_size": "2GB"})

    def close(self):
        self.con.close()

    def compact(self, source):
        target = self.folder / source.name
        if target.exists():
            return target
        self.files[source.name] = file_id(source)
        con = self.con
        con.read_parquet(str(source)).create_view("annual", replace=True)
        cols = ", ".join(COLUMNS)
        # Annual raw files have no interpolation flags. Reject a different contract.
        if set(c.lower() for c in con.table("annual").columns) != set(COLUMNS) | {
            "arrival_date", "min_price", "max_price", "modal_price", "commodity_code"}:
            raise ValueError("Unexpected annual observation schema")
        labels = con.execute(f"SELECT DISTINCT {cols} FROM annual ORDER BY {cols}").df()
        labels.columns = list(COLUMNS)
        ids = []
        for values in labels.itertuples(index=False, name=None):
            try:
                names = observation_names(dict(zip(COLUMNS, values)))
            except ValueError:
                ids.append(-1)
                continue
            key = tuple(canonical(names[k]) for k in FIELDS)
            if key not in self.ids:
                self.ids[key] = len(self.labels)
                self.labels.append((*key, make_series(key)))
            ids.append(self.ids[key])
        labels["sid"] = np.array(ids, dtype=np.int32)
        con.register("identity_map", labels)
        join = " AND ".join(f"a.{c} IS NOT DISTINCT FROM m.{c}" for c in COLUMNS)
        # Keep exact dates and original prices. Discard contradictory duplicates, no averaging.
        query = f"""
            SELECT m.sid, try_cast(a.Arrival_Date AS DATE) AS day, min(a.Modal_Price)::DOUBLE AS price,
                   min(a.Commodity_Code)::INTEGER AS code
            FROM annual a JOIN identity_map m ON {join}
            WHERE m.sid>=0 AND a.Min_Price>0 AND isfinite(a.Max_Price)
              AND a.Modal_Price BETWEEN a.Min_Price AND a.Max_Price
              AND a.Commodity_Code BETWEEN 1 AND 16777216
              AND a.Commodity_Code=floor(a.Commodity_Code)
              AND day IS NOT NULL
            GROUP BY 1,2
            HAVING min(a.Min_Price)=max(a.Min_Price) AND min(a.Max_Price)=max(a.Max_Price)
               AND min(a.Modal_Price)=max(a.Modal_Price) AND min(a.Commodity_Code)=max(a.Commodity_Code)
        """
        con.sql(query).write_parquet(str(target))
        con.unregister("identity_map")
        return target

    def read(self, first, last):
        paths = [str(self.compact(p)) for p in source_files(first, last)]
        df = self.con.execute("""SELECT sid, day-? AS i, price, code FROM read_parquet(?)
                                  WHERE day>=? AND day<?""", [first, paths, first, last]).df()
        if df.duplicated(["sid", "i"]).any():
            raise ValueError("Overlapping annual sources, reconcile duplicate series dates first")
        return df

    def frames(self, split, *, dates=None, cap=None):
        start, boundary, stride, limit = PERIODS[split]
        assert start >= date.fromisoformat(WARMUP_END)
        if dates is None:
            dates = [start+timedelta(days=d) for d in range(0, (boundary-start).days-30, stride)]
        if any(not start <= d < boundary for d in dates):
            raise ValueError("Invalid origins")
        for i in range(0, len(dates), 4):
            group = dates[i:i+4]
            first = min(group)-timedelta(days=366)
            last = min(boundary, max(group)+timedelta(days=91))
            data = self.read(first, last)
            # Only materialize series with an observed origin in this block.
            offsets = [(d-first).days for d in group]
            ids = np.sort(data.loc[data.i.isin(offsets), "sid"].unique())
            meta = pd.DataFrame([self.labels[j] for j in ids], columns=[*FIELDS, "series_id"])
            pos = np.full(len(self.labels), -1, dtype=np.int32)
            pos[ids] = np.arange(len(ids))
            row = pos[data.sid.to_numpy()]
            good = row >= 0
            index = (row[good], data.i.to_numpy()[good])
            prices = np.full((len(ids), (last-first).days), np.nan)
            codes = np.zeros(prices.shape, dtype=np.int32)
            prices[index], codes[index] = data.price.to_numpy()[good], data.code.to_numpy()[good]
            del data, row, index, good
            for origin, j in zip(group, offsets):
                slots = prices[:, j-LOOKBACK:j+1][:, ::-1]
                tags = codes[:, j-LOOKBACK:j+1]
                valid = (np.isfinite(slots[:, 0]) & np.isfinite(slots[:, 90:]).any(axis=1)
                         & (np.isfinite(slots[:, :30]).sum(axis=1) >= 2)
                         & ((tags == 0) | (tags == codes[:, [j]])).all(axis=1))
                candidates = np.flatnonzero(valid)
                # Stable before sampling regardless of file layout and future rows.
                candidates = candidates[np.argsort(meta.series_id.to_numpy()[candidates])]
                selected = sample(meta, candidates, prices[:, j], origin, cap or limit, split)
                if not len(selected):
                    continue
                frame = meta.iloc[selected].reset_index(drop=True)
                frame["Arrival_Date"] = pd.Timestamp(origin)
                frame["eligible_at_origin"] = len(candidates)
                current_code = codes[selected, j]
                x = features(slots[selected], frame.Arrival_Date, current_code)
                for h in HORIZONS:
                    goal = origin+timedelta(days=h)
                    value = np.full(len(selected), np.nan)
                    if goal < boundary:
                        value = np.where(codes[selected, j+h] == current_code, prices[selected, j+h], np.nan)
                    frame[f"target_{h}d"] = value
                    frame[f"target_date_{h}d"] = pd.to_datetime(np.where(
                        np.isfinite(value), np.datetime64(goal), np.datetime64("NaT")))
                    # Seasonal naive requires the exact same month/day in the prior year.
                    try:
                        k = (goal.replace(year=goal.year-1)-first).days
                        assert 0 <= k < j
                        frame[f"seasonal_{h}d"] = np.where(codes[selected, k] == current_code,
                                                            prices[selected, k], np.nan)
                    except ValueError:  # February 29 without a prior-year match
                        frame[f"seasonal_{h}d"] = np.nan
                    if not np.array_equal(eligible(frame, split, h), np.isfinite(value)):
                        raise ValueError("Label outside split")
                yield pd.concat([frame, x], axis=1)
            del prices, codes, slots, tags


def sample(meta, rows, prices, origin, limit, split):
    if len(rows) <= limit:
        return rows
    rng = np.random.default_rng(SEED+origin.toordinal())
    # Systematic sample after randomizing within crop, state and current-price decade.
    # The priority boost is training-only. Outcomes never determine sampling weights.
    crop = meta.crop.to_numpy()[rows]
    order = np.lexsort((rng.random(len(rows)), np.floor(np.log10(prices[rows])),
                        meta.state.to_numpy()[rows], crop))
    rows = rows[order]
    weights = np.ones(len(rows))
    if split == "train":
        weights[np.isin(crop[order], PRIORITY)] = min(1.6, len(rows)/limit)
    steps = (np.arange(limit)+rng.random())*weights.sum()/limit
    chosen = rows[np.searchsorted(weights.cumsum(), steps, side="right")]
    if len(np.unique(chosen)) != len(chosen):
        raise ValueError("Repeated sample")
    return chosen


def materialize(output, splits, *, benchmark=False):
    output.mkdir(parents=True, exist_ok=False)
    store = Archive(output / "scratch")
    try:
        for split in splits:
            group = output / split
            group.mkdir()
            start, boundary, stride, limit = PERIODS[split]
            dates = [start+timedelta(days=i*stride) for i in range(4)] if benchmark else None
            for i, frame in enumerate(store.frames(split, dates=dates, cap=1800 if benchmark else None)):
                frame.to_parquet(group / f"{i:03}.parquet", index=False)
                if i % 8 == 0:
                    print(split, i, frame.Arrival_Date.iloc[0].date(), "origins", len(frame), flush=True)
        (output / "sources.json").write_text(json.dumps(store.files, indent=2))
    finally:
        store.close()
