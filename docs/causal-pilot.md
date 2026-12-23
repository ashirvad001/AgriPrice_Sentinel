# Causal point-price pilot

Run these commands from the repository root in the existing Python environment with the pinned development dependencies. All outputs are local and ignored. Use a new run directory and version each time. Loading an existing package requires its separately recorded manifest digest. Keep the original files and membership with each run. Never set the production XGBoost bundle to a point package.

## Development and selection

The pilot reads the annual Agmarknet Parquets in `data/raw`. Raw rows are treated as reported observations. Publication timestamps and source corrections are unavailable. A valid price envelope does not establish accuracy. Strictly positive but implausible quotes are retained for audit. Scratch includes compacted annual files and may include dates outside the scoring partitions.

```powershell
$env:OMP_NUM_THREADS = '3'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$run = 'tmp/new-pilot'
$bundle = 'data/models/candidates/new-version'
python -B -m scripts.pilot_train benchmark "$run/bench"
python -B -m scripts.pilot_train prepare "$run/dev"
python -B -m scripts.pilot_train train "$run/dev" --bundle $bundle
```

Check the benchmark device and available memory before preparation. Training runs one booster at a time with three threads. DuckDB uses two threads, a 640 MB working limit and up to 2 GB of spill. These limits exclude NumPy, pandas, XGBoost and the OS. This in-memory development loader is only for the bounded sample.

Record the SHA-256 printed by training through a trusted local channel. Pass that value to evaluation. Use the validation report to freeze selection before reviewing any later outcomes.

```powershell
$pin = Read-Host 'Recorded training manifest SHA-256'
python -B -m scripts.pilot_evaluate "$run/dev" "$run/validation" $bundle $pin
python -B -m scripts.pilot_train later "$run/later"
python -B -m scripts.pilot_evaluate "$run/later" "$run/retrospective" $bundle $pin --decision "$run/validation/report.json"
```

The splits use exclusive end dates. Only exact observed targets inside the origin partition can contribute labels. Pre-origin history may cross the start boundary. The selection rule compares the point models to persistence on the same rows. The seasonal comparator requires an exact same-month/day prior-year observation for the **target** date. The `common` cohort compares all four methods there. The `all` cohort compares the remaining three methods on every eligible label. Zero persistence MAE makes percentage gain undefined.

Each membership file stores canonical identifiers, origin, price, code, target dates and observed prices. Filter by non-null `target_Hd` in file order to recover each fit. Shard fingerprints and source hashes are in the manifest. The later report pins the validation report and its own input shards and predictions. CSV tables include group sizes. Do not interpret individual sparse groups as independent performance estimates.

## Replay verification

Use isolated test settings and a fresh shell. The following fixture creates a new local SQLite file and reads seven series from the genuine archives. The replay route runs only inside an ASGI test client. It cannot serve the present day. Missing actual outcomes stay null.

```powershell
$env:SECRET_KEY = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
$env:DATABASE_URL = 'sqlite+aiosqlite:///:memory:'
$env:OMP_NUM_THREADS = '1'
python -B -c "import asyncio,sys,pathlib; from scripts.verify_candidate import prepare; asyncio.run(prepare(pathlib.Path(sys.argv[1])))" "$run/replay"
python -B -m scripts.verify_candidate $bundle $pin "$run/replay/candidate.db" "$run/replay/parity.parquet" "$run/replay/report.json"
```

The price window includes days 0 through 120. Day 0 must be observed. Require a second report within 30 calendar days and an observation 90 to 120 days back. Use one code and one canonical commodity, state, district, market, variety and grade throughout. Calendar lags stay missing across closures. Rolling statistics include the origin, use only available observations and sample standard deviation. Computation uses float64 before the ordered float32 matrix. No same-day peers, forward fill, interpolation, learned scaler or pooled historical references enter the candidate. The Phase 4 ensemble retains its own contract.

## Official manual import

In a **separate shell** set the ordinary application settings to a migrated test database. Confirm the intended database before applying an export. Check the provider, publication details and price units with the original official file. Do not include credentials in filenames or records.

```powershell
python -B -m scripts.import_official export.csv --source agmarknet.gov.in --unit INR/quintal
python -B -m scripts.import_official export.csv --source agmarknet.gov.in --unit INR/quintal --apply
python -B -m scripts.import_official export.parquet --source data.gov.in
```

Supply a UTF-8 CSV or flat Parquet file with Commodity, State, District, Market, Arrival_Date, Min_Price, Modal_Price and Max_Price. Include Variety, Grade and Commodity_Code wherever supplied. A missing variety or grade stays blank in the canonical identity. Dates support ISO and day/month/year. Declare prices by unit column or explicit file-level flag. Only INR per quintal is supported. Check units before exporting from eNAM. The declared source must be one of `data.gov.in`, `agmarknet.gov.in` or `enam.gov.in`. No network lookup authenticates a file.

Split files above 64 MiB or 100,000 rows. Dry runs perform no database writes. Apply runs are atomic per file. Use one importer per database for consistent counts. Exact price duplicates and pre-existing live quotes are skipped. Conflicting historical prices abort the file. Verified live ingestion can supersede a manual record.

The price history reports a `manual-unverified:` source. Freshness expresses age only. Manual imports remain outside live feeds, automation, model inputs and Phase 4 replay. Preserve original exports separately with their hashes. A current date or successful import cannot qualify a file for live forecasting.
