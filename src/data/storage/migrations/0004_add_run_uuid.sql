ALTER TABLE mm.runs
    ADD COLUMN IF NOT EXISTS run_uuid uuid NOT NULL DEFAULT uuid_generate_v4();

ALTER TABLE mm.runs
    ALTER COLUMN run_uuid DROP DEFAULT;

ALTER TABLE mm.runs
    ADD CONSTRAINT runs_run_uuid_key UNIQUE (run_uuid);
