"""Preserve every unambiguous market observation, regardless of the old b2 revision."""
from alembic import op
import sqlalchemy as sa

from app.market_data import legacy_row, IDENTITY, PRICES
from app.market_preflight import batches, inspect_prices

revision = "c31a70b60421"
down_revision = "f8f11554d376"
branch_labels = None
depends_on = None


def upgrade():
    if op.get_context().as_sql:
        raise RuntimeError("Market migration requires online preflight on a verified database copy")
    conn = op.get_bind()
    if conn.dialect.name == "postgresql":
        conn.exec_driver_sql("LOCK TABLE raw_prices IN ACCESS EXCLUSIVE MODE")
    report = inspect_prices(conn)
    if report["schema"] != "legacy" or report["conflicts"]:
        raise RuntimeError(f"Market migration stopped. Resolve legacy rows first. {report}")

    old = ["crop", "state", "fetch_date"]
    inspector = sa.inspect(conn)
    constraints = inspector.get_unique_constraints("raw_prices")
    for idx in inspector.get_indexes("raw_prices"):
        if idx.get("unique") and idx["column_names"] == old and not idx.get("duplicates_constraint"):
            op.drop_index(idx["name"], table_name="raw_prices")
    types = {k: sa.String(200) for k in ("district", "market", "variety", "grade")}
    types.update(series_id=sa.String(64), source=sa.String(40))
    types.update({k: sa.Float() for k in PRICES})
    with op.batch_alter_table("raw_prices", naming_convention={"uq": "uq_%(table_name)s_%(column_0_name)s"}) as batch:
        for uq in constraints:
            if uq["column_names"] == old:
                batch.drop_constraint(uq["name"] or "uq_raw_prices_crop", type_="unique")
        for key, kind in types.items():
            batch.add_column(sa.Column(key, kind, nullable=True))
    update = sa.text("UPDATE raw_prices SET " + ", ".join(
        f"{k}=:{k}" for k in ("crop", "state", *types)
    ) + " WHERE id=:row_id")
    for rows in batches(conn):
        conn.execute(update, [dict(legacy_row(row), row_id=row["id"]) for row in rows])
    with op.batch_alter_table("raw_prices") as batch:
        for key, kind in types.items():
            opts = {"server_default": ""} if key in ("variety", "grade") else {}
            batch.alter_column(key, existing_type=kind, nullable=False, **opts)
        batch.create_unique_constraint("uq_rawprice_observation", list(IDENTITY))
        batch.create_check_constraint("ck_price_range",
                                      "min_price > 0 AND min_price <= modal_price AND modal_price <= max_price")
        batch.create_check_constraint("ck_price_location",
                                      "trim(crop) <> '' AND trim(state) <> '' AND trim(district) <> '' AND trim(market) <> ''")
        batch.create_index("ix_price_market_day", ["crop", "market", "fetch_date"])
        batch.create_index("ix_price_series_day", ["series_id", "fetch_date"])
    if conn.scalar(sa.text("SELECT count(*) FROM raw_prices")) != report["rows"]:
        raise RuntimeError("Unexpected row count after backfill")


def downgrade():
    raise RuntimeError("A downgrade would lose market identity. Restore a verified pre-upgrade backup instead.")
