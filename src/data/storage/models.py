"""Relational models describing persisted market data and trading activity."""

from __future__ import annotations

from sqlalchemy import (
    BOOLEAN,
    CHAR,
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    Numeric,
    Table,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import CITEXT, ENUM, JSONB, UUID

SCHEMA = "mm"
metadata = MetaData(schema=SCHEMA)

side_enum = ENUM("BUY", "SELL", name="side_t", schema=SCHEMA, create_type=False)
order_type_enum = ENUM(
    "MARKET",
    "LIMIT",
    "STOP",
    "STOP_LIMIT",
    "TRAILING",
    name="order_type_t",
    schema=SCHEMA,
    create_type=False,
)
tif_enum = ENUM("DAY", "IOC", "FOK", "GTC", name="tif_t", schema=SCHEMA, create_type=False)
order_status_enum = ENUM(
    "NEW",
    "WORKING",
    "PARTIALLY_FILLED",
    "FILLED",
    "CANCELED",
    "REJECTED",
    name="order_status_t",
    schema=SCHEMA,
    create_type=False,
)
liquidity_enum = ENUM("MAKER", "TAKER", name="liquidity_t", schema=SCHEMA, create_type=False)

md_bbo = Table(
    "md_bbo",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("ts", DateTime(timezone=True), primary_key=True),  # partition key
    Column("symbol", CITEXT, nullable=False),
    Column("bid", Numeric(20, 10), nullable=False),
    Column("bid_sz", Numeric(20, 10), nullable=False),
    Column("ask", Numeric(20, 10), nullable=False),
    Column("ask_sz", Numeric(20, 10), nullable=False),
    Column("source", Text, nullable=False, server_default=text("'ws'")),
    CheckConstraint("bid >= 0 AND ask >= 0", name="md_bbo_px_non_negative"),
    CheckConstraint("bid_sz >= 0 AND ask_sz >= 0", name="md_bbo_sz_non_negative"),
    CheckConstraint("bid < ask", name="md_bbo_bid_lt_ask"),
)

md_l2_diff = Table(
    "md_l2_diff",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("ts", DateTime(timezone=True), primary_key=True),  # partition key
    Column("symbol", CITEXT, nullable=False),
    Column("u_from", BigInteger, nullable=False),
    Column("u_to", BigInteger, nullable=False),
    Column("bids", JSONB, nullable=False),
    Column("asks", JSONB, nullable=False),
    Column("source", Text, nullable=False, server_default=text("'ws'")),
    CheckConstraint("u_from <= u_to", name="md_l2_diff_u_order"),
    UniqueConstraint("symbol", "u_to", "ts", name="md_l2_diff_symbol_u_to_ts_key"),
)

md_l2_snapshot = Table(
    "md_l2_snapshot",
    metadata,
    Column("snapshot_id", BigInteger, primary_key=True, autoincrement=True),
    Column("ts_snapshot", DateTime(timezone=True), nullable=False),
    Column("symbol", CITEXT, nullable=False),
    Column("last_update_id", BigInteger, nullable=False),
    Column("bids", JSONB, nullable=False),
    Column("asks", JSONB, nullable=False),
    Column("source", Text, nullable=False, server_default=text("'rest'")),
    UniqueConstraint("symbol", "last_update_id", name="md_l2_snapshot_symbol_luid_key"),
)

md_trades = Table(
    "md_trades",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("ts", DateTime(timezone=True), nullable=False),
    Column("symbol", CITEXT, nullable=False),
    Column("px", Numeric(20, 10), nullable=False),
    Column("sz", Numeric(20, 10), nullable=False),
    Column("aggressor", CHAR(1), nullable=False),
    Column("trade_id", BigInteger, nullable=False),
    UniqueConstraint("symbol", "trade_id", name="md_trades_symbol_trade_id_key"),
)

orders = Table(
    "orders",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("uuid_generate_v4()")),
    Column("client_id", Text, nullable=True),
    Column("ts_submit", DateTime(timezone=True), nullable=False),
    Column("symbol", CITEXT, nullable=False),
    Column("side", side_enum, nullable=False),
    Column("type", order_type_enum, nullable=False),
    Column("tif", tif_enum, nullable=False, server_default=text("'DAY'")),
    Column("px", Numeric(20, 10), nullable=True),
    Column("qty", Numeric(20, 10), nullable=False),
    Column("status", order_status_enum, nullable=False, server_default=text("'NEW'")),
    Column("ts_ack", DateTime(timezone=True), nullable=True),
    Column("ts_done", DateTime(timezone=True), nullable=True),
    Column("note", Text, nullable=True),
    Column("run_id", UUID(as_uuid=True), nullable=True),
)

fills = Table(
    "fills",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column(
        "order_id",
        UUID(as_uuid=True),
        ForeignKey(f"{SCHEMA}.orders.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("ts", DateTime(timezone=True), nullable=False),
    Column("symbol", CITEXT, nullable=False),
    Column("px", Numeric(20, 10), nullable=False),
    Column("qty", Numeric(20, 10), nullable=False),
    Column("liquidity", liquidity_enum, nullable=False),
    Column("fee", Numeric(20, 10), nullable=False, server_default=text("0")),
    Column("run_id", UUID(as_uuid=True), nullable=True),
)

mm_exposures = Table(
    "mm_exposures",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("symbol", CITEXT, nullable=False),
    Column("side", side_enum, nullable=False),
    Column("delta_ticks", Integer, nullable=False),
    Column("ts_start", DateTime(timezone=True), nullable=False),
    Column("ts_end", DateTime(timezone=True), nullable=False),
    Column("time_exposed", Numeric(20, 6), nullable=False),
    Column("fills_cnt", Integer, nullable=False, server_default=text("0")),
    Column("fills_qty", Numeric(20, 10), nullable=False, server_default=text("0")),
    Column("spread_avg", Numeric(20, 10), nullable=True),
    Column("ofi_avg", Numeric(20, 10), nullable=True),
    Column("imbalance_avg", Numeric(20, 10), nullable=True),
    Column("run_id", UUID(as_uuid=True), nullable=True),
)

mm_params = Table(
    "mm_params",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("ts", DateTime(timezone=True), nullable=False),
    Column("symbol", CITEXT, nullable=False),
    Column("a", Numeric(20, 10), nullable=False),
    Column("k", Numeric(20, 10), nullable=False),
    Column("sigma", Numeric(20, 10), nullable=False),
    Column("gamma", Numeric(20, 10), nullable=False),
    Column("tau", Numeric(20, 10), nullable=False),
    Column("spread_scale", Numeric(20, 10), nullable=False),
)

runs = Table(
    "runs",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("started_at", DateTime(timezone=True), nullable=False, server_default=text("now()")),
    Column("ended_at", DateTime(timezone=True), nullable=True),
    Column("symbol", CITEXT, nullable=False),
    Column("mode", Text, nullable=False),
    Column("deterministic", BOOLEAN, nullable=False),
    Column("global_seed", Text, nullable=True),
    Column("hazard_fit_id", BigInteger, nullable=True),
    Column("code_rev", Text, nullable=True),
    Column("config_hash", Text, nullable=True),
    Column("notes", Text, nullable=True),
    Column("run_uuid", UUID(as_uuid=True), nullable=False, unique=True),
)

hazard_fit = Table(
    "hazard_fit",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=text("now()")),
    Column("symbol", CITEXT, nullable=False),
    Column("dt_ms", Integer, nullable=False),
    Column("rho_min", Numeric(20, 10), nullable=False),
    Column("rho_max", Numeric(20, 10), nullable=False),
    Column("coeffs", JSONB, nullable=False),
    Column("dataset_start", DateTime(timezone=True), nullable=True),
    Column("dataset_end", DateTime(timezone=True), nullable=True),
    Column("notes", Text, nullable=True),
)

hazard_eval = Table(
    "hazard_eval",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=text("now()")),
    Column("symbol", CITEXT, nullable=False),
    Column("fit_id", BigInteger, nullable=True),
    Column("metrics", JSONB, nullable=False),
    Column("notes", Text, nullable=True),
    Column("dataset_start", DateTime(timezone=True), nullable=True),
    Column("dataset_end", DateTime(timezone=True), nullable=True),
)

__all__ = [
    "metadata",
    "md_bbo",
    "md_l2_diff",
    "md_l2_snapshot",
    "md_trades",
    "orders",
    "fills",
    "mm_exposures",
    "mm_params",
    "runs",
    "hazard_fit",
    "hazard_eval",
]
