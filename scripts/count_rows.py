import duckdb
con = duckdb.connect()
r = con.query("SELECT COUNT(*) FROM 'data/processed/forecast_dataset.parquet' WHERE target_30d IS NOT NULL").fetchone()
print(f"Total rows with target_30d: {r[0]:,}")
r2 = con.query("SELECT COUNT(*) FROM 'data/processed/forecast_dataset.parquet' WHERE Arrival_Date >= '2005-01-01' AND Arrival_Date < '2020-10-20' AND target_30d IS NOT NULL").fetchone()
print(f"Train rows: {r2[0]:,}")
r3 = con.query("SELECT COUNT(*) FROM 'data/processed/forecast_dataset.parquet' WHERE Arrival_Date >= '2020-10-20' AND Arrival_Date < '2023-04-26' AND target_30d IS NOT NULL").fetchone()
print(f"Val rows: {r3[0]:,}")
# Check columns
cols = con.query("SELECT column_name FROM (DESCRIBE SELECT * FROM 'data/processed/forecast_dataset.parquet')").fetchall()
print(f"\nTotal columns: {len(cols)}")
for c in cols:
    print(f"  {c[0]}")
con.close()
