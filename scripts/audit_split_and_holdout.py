import duckdb
import pandas as pd
import json

PARQUET = "data/processed/forecast_dataset.parquet"
con = duckdb.connect()

print("--- 1. Check Date Timestamps & Distribution ---")
q_dates = f"""
SELECT 
    min(Arrival_Date) as min_date,
    max(Arrival_Date) as max_date,
    count(*) as total_rows
FROM '{PARQUET}'
"""
print(con.execute(q_dates).df())

# Check if Arrival_Date has times or only dates
q_times = f"""
SELECT Arrival_Date
FROM '{PARQUET}'
WHERE date_trunc('day', Arrival_Date) != Arrival_Date
LIMIT 5
"""
print("Non-midnight dates:", len(con.execute(q_times).df()))

print("\n--- 2. Split Partition Row Counts ---")
# Count by split partitions
q_splits = f"""
SELECT 
    CASE 
        WHEN Arrival_Date < '2020-10-20' THEN 'Train (pre 2020-10-20)'
        WHEN Arrival_Date >= '2020-10-20' AND Arrival_Date < '2023-04-26' THEN 'Val (2020-10-20 to 2023-04-26)'
        WHEN Arrival_Date >= '2023-04-26' AND Arrival_Date <= '2026-04-20' THEN 'Holdout Test (2023-04-26 to 2026-04-20)'
        ELSE 'Out of Bounds'
    END as partition_name,
    count(*) as total_rows,
    sum(CASE WHEN is_interpolated = 0 OR is_interpolated = false THEN 1 ELSE 0 END) as genuine_rows,
    sum(CASE WHEN is_interpolated = 1 OR is_interpolated = true THEN 1 ELSE 0 END) as interpolated_rows
FROM '{PARQUET}'
GROUP BY 1
ORDER BY 1
"""
print(con.execute(q_splits).df().to_string())

print("\n--- 3. Holdout Test Set Target Availability ---")
q_targets = f"""
SELECT 
    count(*) as total_holdout_genuine,
    sum(CASE WHEN Modal_Price > 0 THEN 1 ELSE 0 END) as pos_price,
    sum(CASE WHEN target_30d IS NOT NULL THEN 1 ELSE 0 END) as has_t30,
    sum(CASE WHEN target_60d IS NOT NULL THEN 1 ELSE 0 END) as has_t60,
    sum(CASE WHEN target_90d IS NOT NULL THEN 1 ELSE 0 END) as has_t90,
    sum(CASE WHEN target_30d IS NOT NULL AND target_60d IS NOT NULL AND target_90d IS NOT NULL AND Modal_Price > 0 THEN 1 ELSE 0 END) as has_all_targets
FROM '{PARQUET}'
WHERE Arrival_Date >= '2023-04-26' AND Arrival_Date <= '2026-04-20'
  AND (is_interpolated = 0 OR is_interpolated = false)
"""
print(con.execute(q_targets).df().to_string())

print("\n--- 4. Holdout Breakdowns (by Year, Commodity, Market) ---")
q_years = f"""
SELECT 
    year(Arrival_Date) as yr,
    count(*) as total_genuine_rows,
    count(DISTINCT Commodity) as num_commodities,
    count(DISTINCT Market) as num_markets,
    sum(CASE WHEN target_30d IS NOT NULL AND target_60d IS NOT NULL AND target_90d IS NOT NULL AND Modal_Price > 0 THEN 1 ELSE 0 END) as eligible_all_targets
FROM '{PARQUET}'
WHERE Arrival_Date >= '2023-04-26' AND Arrival_Date <= '2026-04-20'
  AND (is_interpolated = 0 OR is_interpolated = false)
GROUP BY 1
ORDER BY 1
"""
print(con.execute(q_years).df().to_string())

q_summary = f"""
SELECT 
    count(DISTINCT Commodity) as total_holdout_commodities,
    count(DISTINCT Market) as total_holdout_markets,
    count(DISTINCT (Market, Commodity)) as total_holdout_pairs
FROM '{PARQUET}'
WHERE Arrival_Date >= '2023-04-26' AND Arrival_Date <= '2026-04-20'
  AND (is_interpolated = 0 OR is_interpolated = false)
  AND Modal_Price > 0
  AND target_30d IS NOT NULL AND target_60d IS NOT NULL AND target_90d IS NOT NULL
"""
print(con.execute(q_summary).df().to_string())

print("\n--- 5. Audit the 20,000 Unordered Sample vs Holdout Universe ---")
q_old_20k = f"""
SELECT 
    Commodity,
    count(*) as cnt,
    round(count(*) * 100.0 / 20000, 2) as pct
FROM (
    SELECT Commodity
    FROM '{PARQUET}'
    WHERE Arrival_Date >= '2023-04-26' AND Arrival_Date <= '2026-04-20'
      AND (is_interpolated = 0 OR is_interpolated = false)
      AND Modal_Price > 0
      AND target_30d IS NOT NULL AND target_60d IS NOT NULL AND target_90d IS NOT NULL
    LIMIT 20000
)
GROUP BY Commodity
ORDER BY cnt DESC
"""
print(con.execute(q_old_20k).df().to_string())
