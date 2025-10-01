-- Index temps-séries
CREATE INDEX IF NOT EXISTS md_bbo_symbol_ts_idx    ON mm.md_bbo(symbol, ts);
CREATE INDEX IF NOT EXISTS md_l2diff_symbol_u_idx  ON mm.md_l2_diff(symbol, u_to);
CREATE INDEX IF NOT EXISTS md_l2diff_symbol_ts_idx ON mm.md_l2_diff(symbol, ts);
CREATE INDEX IF NOT EXISTS md_l2snap_symbol_luidx  ON mm.md_l2_snapshot(symbol, last_update_id);
CREATE INDEX IF NOT EXISTS md_trades_symbol_ts_idx ON mm.md_trades(symbol, ts);

-- OMS
CREATE INDEX IF NOT EXISTS orders_symbol_ts_idx    ON mm.orders(symbol, ts_submit);
CREATE INDEX IF NOT EXISTS orders_status_idx       ON mm.orders(status);
CREATE INDEX IF NOT EXISTS fills_order_ts_idx      ON mm.fills(order_id, ts);
CREATE INDEX IF NOT EXISTS fills_symbol_ts_idx     ON mm.fills(symbol, ts);

-- Exposures / params
CREATE INDEX IF NOT EXISTS mmexp_symbol_dt_idx     ON mm.mm_exposures(symbol, delta_ticks, ts_start);
CREATE INDEX IF NOT EXISTS mmparams_symbol_ts_idx  ON mm.mm_params(symbol, ts);

-- Sanity constraints en plus
ALTER TABLE mm.fills      ADD CONSTRAINT fills_qty_pos_chk     CHECK (qty >= 0);
ALTER TABLE mm.orders     ADD CONSTRAINT orders_qty_pos_chk    CHECK (qty > 0);
ALTER TABLE mm.mm_params  ADD CONSTRAINT mmparams_pos_chk      CHECK (A > 0 AND k > 0 AND sigma >= 0 AND gamma > 0 AND tau > 0 AND spread_scale > 0);
