ALTER TABLE mm.md_l2_diff
    ADD CONSTRAINT md_l2_diff_uniq_u_to UNIQUE (symbol, u_to);

CREATE TABLE IF NOT EXISTS mm.runs (
    id           BIGSERIAL PRIMARY KEY,
    started_at   timestamptz NOT NULL DEFAULT now(),
    symbol       citext       NOT NULL,
    mode         text         NOT NULL,
    deterministic boolean     NOT NULL,
    global_seed  text         NULL,
    hazard_fit_id bigint      NULL,
    code_rev     text         NULL,
    config_hash  text         NULL,
    notes        text         NULL
);
