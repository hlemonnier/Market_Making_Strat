BEGIN;

-- Keys of a partitioned table must include the partition column, hence ts in each key.

-- Drop legacy indexes before restructuring tables.
DROP INDEX IF EXISTS mm.md_bbo_symbol_ts_idx;
DROP INDEX IF EXISTS mm.md_l2diff_symbol_u_idx;
DROP INDEX IF EXISTS mm.md_l2diff_symbol_ts_idx;

-- ---------------------------------------------------------------------------
-- md_bbo → range partitioned by day
-- ---------------------------------------------------------------------------
ALTER TABLE mm.md_bbo RENAME TO md_bbo_legacy;

CREATE TABLE mm.md_bbo (
  id        BIGSERIAL    NOT NULL,
  ts        timestamptz  NOT NULL,
  symbol    citext       NOT NULL,
  bid       NUMERIC(20,10) NOT NULL,
  bid_sz    NUMERIC(20,10) NOT NULL,
  ask       NUMERIC(20,10) NOT NULL,
  ask_sz    NUMERIC(20,10) NOT NULL,
  source    TEXT         NOT NULL DEFAULT 'ws',
  CHECK (bid >= 0 AND ask >= 0 AND bid < ask),
  CHECK (bid_sz >= 0 AND ask_sz >= 0),
  PRIMARY KEY (id, ts)
) PARTITION BY RANGE (ts);

CREATE TABLE mm.md_bbo_default PARTITION OF mm.md_bbo DEFAULT;

INSERT INTO mm.md_bbo (id, ts, symbol, bid, bid_sz, ask, ask_sz, source)
SELECT id, ts, symbol, bid, bid_sz, ask, ask_sz, source
FROM mm.md_bbo_legacy;

DROP TABLE mm.md_bbo_legacy;

SELECT setval(pg_get_serial_sequence('mm.md_bbo', 'id'), COALESCE((SELECT max(id) FROM mm.md_bbo), 1));

-- ---------------------------------------------------------------------------
-- md_l2_diff → range partitioned by day
-- ---------------------------------------------------------------------------
ALTER TABLE mm.md_l2_diff RENAME TO md_l2_diff_legacy;

CREATE TABLE mm.md_l2_diff (
  id       BIGSERIAL   NOT NULL,
  ts       timestamptz NOT NULL,
  symbol   citext      NOT NULL,
  u_from   BIGINT      NOT NULL,
  u_to     BIGINT      NOT NULL,
  bids     JSONB       NOT NULL,
  asks     JSONB       NOT NULL,
  source   TEXT        NOT NULL DEFAULT 'ws',
  CHECK (u_from <= u_to),
  PRIMARY KEY (id, ts),
  UNIQUE (symbol, u_to, ts)
) PARTITION BY RANGE (ts);

CREATE TABLE mm.md_l2_diff_default PARTITION OF mm.md_l2_diff DEFAULT;

INSERT INTO mm.md_l2_diff (id, ts, symbol, u_from, u_to, bids, asks, source)
SELECT id, ts, symbol, u_from, u_to, bids, asks, source
FROM mm.md_l2_diff_legacy;

DROP TABLE mm.md_l2_diff_legacy;

SELECT setval(pg_get_serial_sequence('mm.md_l2_diff', 'id'), COALESCE((SELECT max(id) FROM mm.md_l2_diff), 1));

-- Recreate global indexes on the new partitioned parents.
CREATE INDEX IF NOT EXISTS md_bbo_symbol_ts_idx    ON mm.md_bbo(symbol, ts);
CREATE INDEX IF NOT EXISTS md_l2diff_symbol_u_idx  ON mm.md_l2_diff(symbol, u_to);
CREATE INDEX IF NOT EXISTS md_l2diff_symbol_ts_idx ON mm.md_l2_diff(symbol, ts);

-- ---------------------------------------------------------------------------
-- Materialised view for maker activity (1-minute buckets)
-- ---------------------------------------------------------------------------
DROP MATERIALIZED VIEW IF EXISTS mm.fills_maker_1m;

CREATE MATERIALIZED VIEW mm.fills_maker_1m AS
SELECT
  date_trunc('minute', f.ts) AS bucket,
  f.symbol,
  COUNT(*) AS fill_count,
  COUNT(*) FILTER (WHERE f.liquidity = 'MAKER') AS maker_count,
  SUM(f.qty) AS qty_total,
  SUM(CASE WHEN f.liquidity = 'MAKER' THEN f.qty ELSE 0 END) AS maker_qty,
  SUM(
    CASE
      WHEN f.liquidity = 'MAKER' AND o.side = 'SELL' THEN (f.px * f.qty) - f.fee
      WHEN f.liquidity = 'MAKER' AND o.side = 'BUY'  THEN -(f.px * f.qty) - f.fee
      ELSE 0
    END
  ) AS maker_pnl,
  CASE
    WHEN SUM(f.qty) > 0 THEN 100.0 * SUM(CASE WHEN f.liquidity = 'MAKER' THEN f.qty ELSE 0 END) / SUM(f.qty)
    ELSE NULL
  END AS maker_pct
FROM mm.fills AS f
JOIN mm.orders AS o ON o.id = f.order_id
GROUP BY bucket, f.symbol
WITH NO DATA;

CREATE UNIQUE INDEX fills_maker_1m_pk ON mm.fills_maker_1m(bucket, symbol);

COMMIT;
