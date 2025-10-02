ALTER TABLE mm.orders
    ADD COLUMN IF NOT EXISTS run_id uuid NULL;

ALTER TABLE mm.fills
    ADD COLUMN IF NOT EXISTS run_id uuid NULL;

ALTER TABLE mm.mm_exposures
    ADD COLUMN IF NOT EXISTS run_id uuid NULL;
