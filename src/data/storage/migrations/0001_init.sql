-- Schéma & extensions
CREATE SCHEMA IF NOT EXISTS mm;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS citext;

-- Enums
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'side_t') THEN
    CREATE TYPE mm.side_t AS ENUM ('BUY','SELL');
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'order_type_t') THEN
    CREATE TYPE mm.order_type_t AS ENUM ('MARKET','LIMIT','STOP','STOP_LIMIT','TRAILING');
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'tif_t') THEN
    CREATE TYPE mm.tif_t AS ENUM ('DAY','IOC','FOK','GTC');
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'liquidity_t') THEN
    CREATE TYPE mm.liquidity_t AS ENUM ('MAKER','TAKER');
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_type WHERE typname = 'order_status_t') THEN
    CREATE TYPE mm.order_status_t AS ENUM ('NEW','WORKING','PARTIALLY_FILLED','FILLED','CANCELED','REJECTED');
  END IF;
END$$;

-- Métadonnées symbole (optionnel pour remplacer symbols.yml plus tard)
CREATE TABLE IF NOT EXISTS mm.symbols (
  symbol           citext        NOT NULL PRIMARY KEY,
  tick_size        NUMERIC(20,10) NOT NULL,
  lot_size         NUMERIC(20,10) NOT NULL,
  min_notional     NUMERIC(20,10) NOT NULL,
  quote_precision  INT           NOT NULL DEFAULT 2,
  base_precision   INT           NOT NULL DEFAULT 6,
  venue            TEXT          NOT NULL DEFAULT 'binance_spot',
  updated_at       timestamptz   NOT NULL DEFAULT now()
);

-- BBO temps-réel
CREATE TABLE IF NOT EXISTS mm.md_bbo (
  id        BIGSERIAL PRIMARY KEY,
  ts        timestamptz  NOT NULL,
  symbol    citext       NOT NULL,
  bid       NUMERIC(20,10) NOT NULL,
  bid_sz    NUMERIC(20,10) NOT NULL,
  ask       NUMERIC(20,10) NOT NULL,
  ask_sz    NUMERIC(20,10) NOT NULL,
  source    TEXT         NOT NULL DEFAULT 'ws',   -- ws | replay | calc
  CHECK (bid >= 0 AND ask >= 0 AND bid < ask),
  CHECK (bid_sz >= 0 AND ask_sz >= 0)
);

-- Diffs L2 (Binance depthUpdate)
-- On conserve le range U..u et les tableaux de [price,qty] en JSONB pour audit.
CREATE TABLE IF NOT EXISTS mm.md_l2_diff (
  id          BIGSERIAL PRIMARY KEY,
  ts          timestamptz NOT NULL,          -- event time (E) en UTC
  symbol      citext      NOT NULL,
  u_from      BIGINT      NOT NULL,
  u_to        BIGINT      NOT NULL,
  bids        JSONB       NOT NULL,          -- [[px, qty], ...] qty=0 => delete
  asks        JSONB       NOT NULL,
  source      TEXT        NOT NULL DEFAULT 'ws',
  CHECK (u_from <= u_to)
);

-- Snapshot L2 (REST /depth)
CREATE TABLE IF NOT EXISTS mm.md_l2_snapshot (
  snapshot_id    BIGSERIAL PRIMARY KEY,
  ts_snapshot    timestamptz NOT NULL,       -- horodatage de la prise du snapshot
  symbol         citext      NOT NULL,
  last_update_id BIGINT      NOT NULL,
  bids           JSONB       NOT NULL,       -- [[px, qty], ...] triés desc
  asks           JSONB       NOT NULL,       -- [[px, qty], ...] triés asc
  source         TEXT        NOT NULL DEFAULT 'rest',
  UNIQUE (symbol, last_update_id)
);

-- Trades (aggTrade)
CREATE TABLE IF NOT EXISTS mm.md_trades (
  id        BIGSERIAL PRIMARY KEY,
  ts        timestamptz  NOT NULL,         -- event time (E)
  symbol    citext       NOT NULL,
  px        NUMERIC(20,10) NOT NULL,
  sz        NUMERIC(20,10) NOT NULL,
  aggressor CHAR(1)      NOT NULL,         -- 'B' (buyer is taker) | 'S'
  trade_id  BIGINT       NOT NULL,
  UNIQUE (symbol, trade_id)
);

-- Ordres & Fills (OMS/Paper)
CREATE TABLE IF NOT EXISTS mm.orders (
  id             UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
  client_id      TEXT            NULL,
  ts_submit      timestamptz     NOT NULL,
  symbol         citext          NOT NULL,
  side           mm.side_t       NOT NULL,
  type           mm.order_type_t NOT NULL,
  tif            mm.tif_t        NOT NULL DEFAULT 'DAY',
  px             NUMERIC(20,10)  NULL,
  qty            NUMERIC(20,10)  NOT NULL,
  status         mm.order_status_t NOT NULL DEFAULT 'NEW',
  ts_ack         timestamptz     NULL,
  ts_done        timestamptz     NULL,
  note           TEXT            NULL
);

CREATE TABLE IF NOT EXISTS mm.fills (
  id         BIGSERIAL PRIMARY KEY,
  order_id   UUID            NOT NULL REFERENCES mm.orders(id) ON DELETE CASCADE,
  ts         timestamptz     NOT NULL,
  symbol     citext          NOT NULL,
  px         NUMERIC(20,10)  NOT NULL,
  qty        NUMERIC(20,10)  NOT NULL,
  liquidity  mm.liquidity_t  NOT NULL,
  fee        NUMERIC(20,10)  NOT NULL DEFAULT 0
);

-- Expositions MM (pour auto-calibration)
CREATE TABLE IF NOT EXISTS mm.mm_exposures (
  id            BIGSERIAL PRIMARY KEY,
  symbol        citext        NOT NULL,
  side          mm.side_t     NOT NULL,
  delta_ticks   INT           NOT NULL,
  ts_start      timestamptz   NOT NULL,
  ts_end        timestamptz   NOT NULL,
  time_exposed  NUMERIC(20,6) NOT NULL,     -- secondes
  fills_cnt     INT           NOT NULL DEFAULT 0,
  fills_qty     NUMERIC(20,10) NOT NULL DEFAULT 0,
  spread_avg    NUMERIC(20,10) NULL,
  ofi_avg       NUMERIC(20,10) NULL,
  imbalance_avg NUMERIC(20,10) NULL
);

-- Paramètres estimés (trace)
CREATE TABLE IF NOT EXISTS mm.mm_params (
  id            BIGSERIAL PRIMARY KEY,
  ts            timestamptz   NOT NULL,
  symbol        citext        NOT NULL,
  A             NUMERIC(20,10) NOT NULL,
  k             NUMERIC(20,10) NOT NULL,
  sigma         NUMERIC(20,10) NOT NULL,
  gamma         NUMERIC(20,10) NOT NULL,
  tau           NUMERIC(20,10) NOT NULL,
  spread_scale  NUMERIC(20,10) NOT NULL
);
