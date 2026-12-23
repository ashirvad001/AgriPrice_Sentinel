"""Build a new local read-only bundle from trusted files. Never update a trust pin here."""
import argparse
import hashlib
import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "evaluation_results/final_audit/frozen_configuration_manifest.json"
ARCHIVE = ROOT / "data/processed/forecast_dataset.parquet"
SCHEMA = ROOT / "config/xgboost.json"


def references(con, archive, cutoff="2020-10-20"):
    # No labels or sample of convenient physical rows. Single thread for deterministic sums.
    con.execute("SET threads=1")
    result = {}
    for col in ("Commodity", "Market"):
        rows = con.execute(f"""
            SELECT {col}, median(Modal_Price::DOUBLE), round(stddev_samp(Modal_Price::DOUBLE), 6)
            FROM read_parquet(?) WHERE Arrival_Date >= '2005-01-01' AND Arrival_Date < ?
            AND is_interpolated=0 AND Modal_Price>0 AND isfinite(Modal_Price)
            GROUP BY 1 HAVING count(*)>=2
        """, [str(archive), cutoff]).fetchall()
        result[col] = {name: [med, std] for name, med, std in rows if name}
    return json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode()


def build(output):
    schema = json.loads(SCHEMA.read_bytes())
    frozen = json.loads(FROZEN.read_bytes())["artifacts"]
    for name, item in frozen.items():
        data = (ROOT / name).read_bytes()
        if len(data) != item["size_bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Frozen file changed: {name}")
    with duckdb.connect(config={"memory_limit": "1GB"}) as con:
        ref = references(con, ARCHIVE)
    output.mkdir(parents=True, exist_ok=False)
    for name, item in schema["files"].items():
        data = ref if name == "references.json" else (ROOT / name).read_bytes()
        if len(data) != item["size_bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Bundle integrity failure: {name}")
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as writer:
            writer.write(data)
    (output / "manifest.json").write_bytes(SCHEMA.read_bytes())
    print("Verified 46 frozen inputs. Packaged", len(schema["files"]), "files plus inventory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
