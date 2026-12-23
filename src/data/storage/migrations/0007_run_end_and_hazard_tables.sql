-- End of a session, and results of the hazard calibration. The code already used them.
ALTER TABLE mm.runs
    ADD COLUMN IF NOT EXISTS ended_at timestamptz NULL;

CREATE TABLE IF NOT EXISTS mm.hazard_fit (
    id            BIGSERIAL      PRIMARY KEY,
    created_at    timestamptz    NOT NULL DEFAULT now(),
    symbol        citext         NOT NULL,
    dt_ms         INT            NOT NULL,
    rho_min       NUMERIC(20,10) NOT NULL,
    rho_max       NUMERIC(20,10) NOT NULL,
    coeffs        JSONB          NOT NULL,
    dataset_start timestamptz    NULL,
    dataset_end   timestamptz    NULL,
    notes         TEXT           NULL
);

CREATE TABLE IF NOT EXISTS mm.hazard_eval (
    id            BIGSERIAL   PRIMARY KEY,
    created_at    timestamptz NOT NULL DEFAULT now(),
    symbol        citext      NOT NULL,
    fit_id        BIGINT      NULL,
    metrics       JSONB       NOT NULL,
    notes         TEXT        NULL,
    dataset_start timestamptz NULL,
    dataset_end   timestamptz NULL
);

CREATE INDEX IF NOT EXISTS hazard_fit_symbol_created_idx ON mm.hazard_fit(symbol, created_at);
