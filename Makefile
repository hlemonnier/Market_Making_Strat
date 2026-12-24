PYTHON ?= venv/bin/python3
PIP ?= venv/bin/pip3
PYTHONPATH ?= src

FROM ?=
TO ?=
SPEED ?=
AUTOCAL_INTERVAL ?= 600

RUN_MM = PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.run_mm_as

.PHONY: venv install dev test test-ci test-slow test-db lint fmt backfill ingest replay paper autocal live live-cal cli mm-cli

venv:
	@test -d venv || python3 -m venv venv
	$(PYTHON) -m pip install --upgrade pip setuptools wheel

install: venv
	$(PIP) install -e .

dev: venv
	$(PIP) install -e .[dev]

fmt:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m black src scripts
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m isort src scripts

lint:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m ruff check src scripts
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m mypy src

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest src/tests -vv

test-ci:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest src/tests -m 'not slow' --cov=src/simulator --cov=src/strategy --cov-report=term-missing --cov-fail-under=80

# pytest exits with 5 when no test is marked slow.
test-slow:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest src/tests -m slow || [ $$? -eq 5 ]

# Needs MM_TEST_DATABASE_URL: a Postgres server on which the tests may create databases.
test-db:
	@test -n "$(MM_TEST_DATABASE_URL)" || { echo "MM_TEST_DATABASE_URL is not set"; exit 1; }
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest src/tests/postgres -vv

backfill:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.backfill_binance --symbol $(symbol) --venue $(venue)

ingest:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.run_ingest_binance_ws

replay:
	$(RUN_MM) --no-stream $(if $(FROM),--from-ts $(FROM),) $(if $(TO),--to-ts $(TO),) $(if $(SPEED),--replay-speed $(SPEED),)

paper:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.run_paper_engine

autocal:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.run_autocal

live:
	$(RUN_MM)

live-cal:
	@echo "Starting live strategy with auto-calibration every $(AUTOCAL_INTERVAL)s"
	$(RUN_MM) --autocal-interval $(AUTOCAL_INTERVAL)

cli: mm-cli

mm-cli:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.mm_cli
