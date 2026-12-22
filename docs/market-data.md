# Market data operating guide

## Identity and provenance

One price series is one commodity, state, district, market, variety and grade. Add the arrival date for a unique observation. Store missing variety or grade as the empty string. A missing commodity, state, district, market, date or required price prevents admission. Collapse whitespace and case-fold identity fields. Keep punctuation, qualifiers, and APMC or Mandi suffixes distinct until a verified alias mapping exists.

The original label, source filename where available, commodity code and INR/quintal unit are retained in `raw_data`. The typed min, modal and max columns must be positive, finite and ordered. The opaque `series_id` is a digest of the six normalized fields in order. The database enforces uniqueness on the actual fields and observation date. Use one writer per import for accurate counts. Concurrent writers are protected by the unique constraint and conflict clause.

## Prepare a new isolated database

Use an empty directory, the project Python environment and a private process environment. The application needs a secret of at least 32 characters. Use an absolute SQLite path or the async PostgreSQL driver. Verify the target before starting. The API startup only checks the market schema. Do not point an upgrade command at an original populated database during this phase.

Example PowerShell commands from the project root for a **new disposable pilot** follow. They do not use the original application database.

```powershell
$pilot = Join-Path (Get-Location) 'tmp/market-rehearsal'
if (Test-Path -LiteralPath $pilot) { throw 'Choose a new rehearsal directory' }
New-Item -ItemType Directory -Path $pilot | Out-Null
$env:DATABASE_URL = 'sqlite+aiosqlite:///' + ((Join-Path $pilot 'prices.db') -replace '\\','/')
$env:SECRET_KEY = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
python -m alembic -c infra/alembic.ini upgrade head
python -m scripts.import_market_history --pilot --dry-run
python -m scripts.import_market_history --pilot --checkpoint (Join-Path $pilot 'pilot.cursor.json')
python -m scripts.market_preflight
```

The pilot selection is in `config/market_pilot.json`. Other bounded imports accept `--start YYYY-MM-DD --end YYYY-MM-DD`, repeatable `--crop`, `--state` and `--mandi`, `--folder`, `--batch-size` from 1 through 500 and an optional `--max-batches`. Only original four-digit annual Parquet files belong in this folder. Do not rename processed files to look like raw inputs. The importer filters by arrival date because adjacent years overlap. It does not infer missing days. Explicit synthetic, interpolated and imputed flags cause rejection.

A checkpoint is written after each committed batch. Reuse the same arguments and path to resume. A completed checkpoint scans nothing. Remove the checkpoint argument to replay and verify idempotence. Use a fresh path after a restore or a source, filter or destination change. Historical conflicts are rejected and live corrections take precedence. A dry run counts prospective changes without writing to the target. Rows outside requested filters are outside the reported scan counts.

## Populated databases and recovery

1. Stop ingestion and all other writers. Record `python -m alembic -c infra/alembic.ini current`, the database identity, row counts and date bounds. Keep secrets out of shell history, logs and Git. Keep backups on protected storage outside the source tree.
2. For SQLite, use `python -m scripts.market_preflight --backup <new-absolute-backup-path>`. It opens the source read-only, uses the SQLite backup API, runs `PRAGMA integrity_check` on the snapshot, and prints its SHA-256. Verify the checksum independently and open a **second copy** for rehearsal. Compare tables, row counts, date bounds and a logical dump against the quiescent source. Do not copy only the main file of an active WAL database.
3. For PostgreSQL, use protected libpq service definitions and a password file. With writers stopped, use `pg_dump --format=custom --file=market.backup --dbname=service=market_source` and record a checksum. Inspect with `pg_restore --list market.backup`. Restore to a new, empty, isolated database with `pg_restore --exit-on-error --no-owner --no-privileges --dbname=service=market_rehearsal market.backup`. Verify schema, counts and per-market totals. Preserve roles and permissions separately for a production restoration.
4. Set the application environment to the restored copy and run `python -m scripts.market_preflight`. A nonzero conflict count exits with code 2. Investigate the reported row IDs against independent observations. Incomplete locations, conflicting names, invalid dates or prices, unobserved flags and duplicate identities must be resolved explicitly. Do not discard or guess a district, variety or price. If a database has tables but no Alembic revision, compare its full schema to the revision history before any deliberate baseline decision. Never blindly stamp head.
5. On the approved rehearsal copy run the online upgrade and repeat preflight, counts and application checks. The former destructive revision `b2c3d4e5f6a7` is a no-op. Revision `c31a70b60421` checks data under a database write lock, detects the old constraint if already present, and backfills rows while retaining original IDs and payloads. It verifies the row count. SQLite uses transactional batch DDL. PostgreSQL uses transactional DDL. Offline SQL generation is deliberately refused for the data-dependent revision.
6. Obtain explicit approval before an original populated target is changed. If verification fails, leave writers stopped, preserve the failed copy and logs, restore the verified backup into a fresh location, and switch the application back to the matching code and schema. Recheck counts and representative market lookups before resuming traffic. The migration rejects a lossy downgrade. Rows overwritten before a backup require an independent source for recovery.

## Current feed

Set `DATAGOV_API_KEY` privately. The entry point is `python -m scripts.scraper --crop Wheat --state "Madhya Pradesh" --limit 4 --max-pages 1 --retries 0`. Use `--mandi` for exact market filtering, `--since YYYY-MM-DD` for an inclusive incremental window and `--offset` for the next page. An offset only applies to the current feed snapshot. Re-fetch an overlapping window to catch corrections and late arrivals. Do not assume provider ordering. A partial page budget returns `complete=false` and the next offset. Failure aborts the transaction. The result reports the most recent admitted source date, not the retrieval time. Do not enable HTTP debug logs containing query strings.

The asynchronous `run_scraper` function can be called from a future Celery job. No recurring schedule is needed to perform a bounded import. Do not launch the separate legacy scheduler for a one-shot import.

## API and verification

- `GET /api/v1/markets` returns observed series with the latest source date. Optional exact filters are `crop`, `state`, `district` and `mandi`. Use `limit` and `offset` to page.
- `GET /api/v1/prices/{crop}/{mandi}` accepts `series_id` or optional state, district, variety and grade. Use an empty variety or grade to match a missing attribute. An ambiguous series returns HTTP 409. No match returns HTTP 200 with an empty array. Date bounds are inclusive. Use `start_date`, `end_date`, `days`, `limit` and `offset`. The last observation and freshness refer to the whole selected series. Each returned point carries its own date and source. An observation more than 14 days old is stale, measured against the Indian calendar date.
- With the pilot selected, launch `python -m uvicorn app.app:app --host 127.0.0.1 --port 8010` and allow `http://127.0.0.1:3101` in `CORS_ORIGINS`. For the isolated browser case, set `PILOT_API_URL=http://127.0.0.1:8010` in the dashboard shell, leave `PLAYWRIGHT_PRODUCTION` unset and run `npm run test:e2e`. This suite reads the original pilot without request interception. Use a fresh historical pilot with no live writes. Unset `PILOT_API_URL` for the normal intercepted regression suite.
- Run `python -m pytest` in the test environment. The market tests use disposable SQLite files. Set `TEST_POSTGRES_URL` to an isolated PostgreSQL test server using asyncpg to additionally exercise PostgreSQL. The fixture creates and drops only its uniquely named test schemas. Do not use a shared application database.
