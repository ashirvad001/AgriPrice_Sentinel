"""Opt-in only because this compares the genuine archive and all 40 external models."""
from datetime import date
import os
from pathlib import Path
from statistics import median

import duckdb
import numpy as np
import pandas as pd
import pytest

from app.services.xgb import HORIZONS, KINDS, SCHEMA, base_row, features, ordered, registry

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = os.getenv("XGB_PARITY_BUNDLE")


@pytest.mark.skipif(not BUNDLE, reason="Set XGB_PARITY_BUNDLE to run the archive integration test")
def test_real_archive_parity():
    import xgboost as xgb
    from scripts.direction_xgboost import add_features
    from scripts.prepare_replay import MARKETS, ORIGIN, records, check_windows

    model = registry(BUNDLE)
    day = date.fromisoformat(ORIGIN)
    quotes = records()
    assert sorted(check_windows(quotes, ORIGIN, MARKETS, 'Wheat')) == ['Achalda', 'Agra']
    assert MARKETS == ('Agra', 'Achalda', 'Ajuha')
    peers = [r for r in quotes if r["fetch_date"] == day]
    groups = []
    for market in MARKETS:
        history = {r["fetch_date"]: r["modal_price"] for r in quotes
                   if r["crop"] == "wheat" and r["market"] == market.lower() and r["fetch_date"] <= day}
        groups.append(base_row(history, day, next(r["raw_data"]["commodity_code"] for r in peers
            if r["crop"] == "wheat" and r["market"] == market.lower()), "Wheat", market,
            median(r["modal_price"] for r in peers if r["crop"] == "wheat"),
            median(r["modal_price"] for r in peers if r["market"] == market.lower())))
    serving = features(pd.DataFrame(groups), model.references)
    archive = ROOT / "data/processed/forecast_dataset.parquet"
    with duckdb.connect() as con:
        frozen = con.execute("""SELECT * FROM read_parquet(?)
            WHERE Commodity='Wheat' AND Market IN ? AND Arrival_Date=? AND is_interpolated=0
        """, [str(archive), list(MARKETS), day]).df()
        assert len(frozen) == len(MARKETS)
        # Rebuild the original validation reference population independently from genuine training rows.
        for col, names in (("Commodity", ["Wheat"]), ("Market", list(MARKETS))):
            stats = con.execute(f"""SELECT {col}, median(Modal_Price::DOUBLE),
                stddev_samp(Modal_Price::DOUBLE) FROM read_parquet(?)
                WHERE Arrival_Date>='2005-01-01' AND Arrival_Date<'2020-10-20'
                  AND {col} IN ? AND is_interpolated=0 AND Modal_Price>0 GROUP BY 1
            """, [str(archive), names]).fetchall()
            assert len(stats) == len(names)
            key = "comm" if col == "Commodity" else "market"
            for idx, name in enumerate(("median", "std"), start=1):
                frozen[f"hist_{key}_{name}"] = frozen[col].map({r[0]: r[idx] for r in stats})
            frozen[f"price_vs_{key}_hist"] = frozen.Modal_Price / frozen[f"hist_{key}_median"]
    other = pd.DataFrame([dict(Commodity=r["raw_data"]["crop"], Market=r["raw_data"]["market"],
                               Arrival_Date=pd.Timestamp(day), Modal_Price=np.float32(r["modal_price"]))
                          for r in peers if not (r["crop"] == "wheat" and r["raw_data"]["market"] in MARKETS)])
    reference = add_features(pd.concat([frozen, other], ignore_index=True)).iloc[:len(MARKETS)]
    reference = reference.set_index("Market").loc[list(MARKETS)]
    matrices = {}
    for c, names in SCHEMA["features"].items():
        offline = reference[names].astype("float32")
        online = ordered(serving, c)
        assert list(online) == list(offline)
        print("feature max abs", c, np.nanmax(abs(online.to_numpy()[:2]-offline.to_numpy()[:2])))
        np.testing.assert_allclose(online.iloc[:2], offline.iloc[:2], rtol=2e-6, atol=1e-4, equal_nan=True)
        assert online.iloc[2].modal_price_lag_90 != offline.iloc[2].modal_price_lag_90
        matrices[c] = xgb.DMatrix(offline, nthread=1)
    for h in HORIZONS:
        online = model.predict(serving, h)
        again = model.predict(serving, h)
        for kind in KINDS:
            offline = sum(w * model.boosters[h, c, kind].predict(matrices[c]).astype(float)
                          for c, w in SCHEMA["weights"][str(h)].items())
            print("prediction max abs", h, kind, np.max(abs(online[kind][:2]-offline[:2])), "irregular date gap", np.max(abs(online[kind][2]-offline[2])))
            np.testing.assert_allclose(online[kind][:2], offline[:2], rtol=0,
                                       atol=1e-6 if kind == "direction" else .01)
            np.testing.assert_array_equal(again[kind], online[kind])
