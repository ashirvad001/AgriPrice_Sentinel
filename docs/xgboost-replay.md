# XGBoost replay and evaluation

The original ensemble is restricted to historical replay. The API defaults to Keras for existing installations. Select the XGBoost provider explicitly. Readiness describes the loaded model, and the separate `live_approved` flag stays false. Prior training queries crossed target boundaries and the old test period has already been examined.

## Create a trusted bundle

Run from the repository root in the project virtual environment. Use `python -m` for the scripts. The application needs the existing FastAPI and database dependencies along with XGBoost 3.4.1, NumPy 2.4.3 and pandas 2.3.3. DuckDB 1.5.6 is used for packaging, preparation and offline evaluation. See `requirements.txt`. Model JSON was saved by XGBoost 3.1.3.

```powershell
python -m scripts.package_xgboost tmp/phase4/bundle
```

Choose a new output directory for each build. This verifies all 46 inputs in `evaluation_results/final_audit/frozen_configuration_manifest.json` against the original local files. Keep that manifest, its six configuration files, the frozen models and `data/processed/forecast_dataset.parquet` available on the packaging machine. The packager reconstructs entity statistics from genuine training-period observations before 2020-10-20, independently checks every byte count and SHA-256 against the application inventory and includes a copy of that inventory.

The serving process needs only the packaged directory and application code including `config/xgboost.json`. Keep the bundle outside Git and the image. Mount it read-only and set `XGBOOST_BUNDLE` to the absolute mount path. Trust comes from the application inventory. Never regenerate pins to bypass a failed check. Treat the path as immutable and restart the process when changing versions. Each worker loads its own 40 CPU boosters at startup. Start with one worker and allow at least 60 seconds for the startup probe. The registry caches models. XGBoost responses are never put into Redis.

## Prepare a pilot

Use a migrated, isolated Phase 3 SQLite pilot as input and a previously nonexistent SQLite destination. The script opens the source read-only, copies it, adds genuine series history, same-date peers and later observations, then records an input fingerprint for compatible windows. It checks the historical window against the saved offline base columns. Corrections, missing peers or an unmatched window can prevent replay. To avoid pre-existing duplicate rows without verification metadata, start from a pilot without the chosen origin or a newly migrated empty SQLite database.

```powershell
python -m scripts.prepare_replay tmp/phase3/pilot.db tmp/phase4/verified.db
```

The default selection checks Agra, Achalda and Ajuha wheat on 2025-04-01. Only Agra and Achalda passed. For another historical date use `--origin YYYY-MM-DD --crop Wheat --markets Agra Achalda` and a different output path. The script requires the annual archive covering 120 days before and 90 days after the origin plus the processed feature archive. Choose an observed day with sufficient history and peer data. A missing future quote stays null. The availability of future quotes never affects the prediction.

## Run locally

Supply the normal application settings including a secure secret key and isolated Redis configuration through the environment. Keep messaging, background workers and external integrations off during replay. If the pilot and bundle already exist, use them directly.

```powershell
$env:FORECAST_PROVIDER = "xgboost"
$env:XGBOOST_BUNDLE = (Resolve-Path tmp/phase4/bundle).Path
$env:DATABASE_URL = "sqlite+aiosqlite:///" + (Resolve-Path tmp/phase4/verified.db).Path.Replace("\", "/")
$env:OMP_NUM_THREADS = "1"
$env:CORS_ORIGINS = "http://127.0.0.1:3000,http://127.0.0.1:3101"
python -m uvicorn app.app:app --host 127.0.0.1 --port 8000
```

Check `GET /` and `GET /healthz/ready` separately. Use `GET /api/v1/markets?crop=Wheat&mandi=Agra` for the series identifier. Include `series_id` when selecting among locations or varieties. The request below asks for every available horizon through day 90.

```http
GET /api/v1/forecast/Wheat/Agra?mode=replay&origin=2025-04-01&horizon=90
```

A missing origin, unsupported horizon or unverified window returns 422. A missing market returns 404 and an ambiguous one returns 409. Stale live inputs, unapproved live service or a failed model return 503. Never forward replay JSON to subscription or decision services. The direction vector is ordered decrease, stable, increase with a ±5% stable band. P10, P50 and P90 use monotone rearrangement when necessary. A reordered point is flagged. The mean regression point is separate from the median. All reported prices must be finite and positive.

Use another terminal for the dashboard.

```powershell
Set-Location dashboard
$env:NEXT_PUBLIC_API_URL = "http://127.0.0.1:8000"
npm.cmd run dev -- --hostname 127.0.0.1
```

Choose Historical Replay on the market dashboard. The Prepared dates selector reads `GET /api/v1/forecast/replays`, which lists up to 100 tagged windows. Select Wheat, Agra, 2025-04-01 or enter the date directly on the Agra series. The prediction request checks the stored fingerprint again. Live mode does not reuse the result.

To run the genuine browser test from the dashboard directory set `PILOT_API_URL=http://127.0.0.1:8000` and run `npm.cmd run test:e2e -- forecast.spec.ts` with `PLAYWRIGHT_PRODUCTION=0`. Production browser tests require a build with `NEXT_PUBLIC_API_URL` set to that same pilot origin before running with `PLAYWRIGHT_PRODUCTION=1`. Use `market.spec.ts` separately against the original Phase 3 pilot catalog. Unset `PILOT_API_URL` for the standard offline suites.

## Reproduce the offline checks

```powershell
$env:XGB_PARITY_BUNDLE = (Resolve-Path tmp/phase4/bundle).Path
python -m pytest -q -s tests/test_xgb_pipeline.py tests/test_xgb_parity.py
python -m scripts.verify_validation_pipeline tmp/phase4/bundle tmp/new-validation --stride 61
python -m scripts.run_final_evaluation_and_freeze tmp/phase4/bundle tmp/new-retrospective --stride 17
```

Output directories must be new. The historical command name is retained for compatibility. It cannot freeze or overwrite the models. Each run writes metrics.json, by-commodity.csv and by-market.csv. The stride is measured in calendar days from 2005-01-01. A fixed rotating cross-section avoids physical file order bias. Every eligible series on each sampled date is scored separately per horizon. It is a pooled observation-weighted estimate and does not guarantee coverage of thinly traded series. Missing historical references are counted as unsupported. All finite predictions remain in the metrics, including nonpositive values rejected by the API. Intervals are scored after sorting and crossing counts are retained.

The retrospective run uses corrected calendar features across the wider archive. It is not a measure of the subset of origins admitted by the stricter replay fingerprint. No claim of independent test performance is supported. Exact training-time reservoir memberships and per-fit entity statistics were never saved. The parity test compares saved calendar-compatible base rows, original offline enrichment formulas and direct Booster predictions against serving under a common documented peer and reference population. It also tests an irregular window that must fail compatibility.

## Next training run

Only after a separate training decision, generate new development shards with `python -m scripts.build_targets tmp/new-development --stride 17` and set `XGB_DEVELOPMENT_DATA` to that directory. Use stride 1 for the full calendar. Fixed reference statistics from 2005 through 2009 precede every candidate training row. The development loader excludes origins before 2010 and any target at or beyond its partition end. Selection uses development dates strictly before 2023-04-26. The optimizer, ensemble selection and walk-forward modules are optional experiments. The candidate regression and direction trainer is `python -m scripts.direction_xgboost` and the quantile trainer is `python -m scripts.probabilistic_xgboost`. Candidate outputs go to new directories under `data/models/candidates`. They do not replace the serving bundle.

Before any release, capture input hashes, actual fold boundaries, training rows, peer completeness and publication cutoffs, fitted references, seeds, model files, feature order and weights in a newly reviewed inventory. Repeat parity on supported markets. Reserve a later, untouched chronological period with complete outcomes for all three horizons. Compare against persistence, inspect outliers and calibrate intervals before approving a live model.
