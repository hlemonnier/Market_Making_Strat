PYTHON ?= venv/bin/python3
PIP ?= venv/bin/pip3
PYTHONPATH ?= src

FROM ?=
TO ?=
SPEED ?=
AUTOCAL_INTERVAL ?= 600

.PHONY: install dev test test-ci lint fmt run backfill ingest replay paper strategy autocal live live-cal

install:
	$(PIP) install -e .

dev:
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

backfill:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.backfill_binance --symbol $(symbol) --venue $(venue)

ingest:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.run_ingest_binance_ws

replay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.run_mm_as --no-stream $(if $(FROM),--from-ts $(FROM),) $(if $(TO),--to-ts $(TO),) $(if $(SPEED),--replay-speed $(SPEED),)

paper:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.run_paper_engine

strategy:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.run_mm_as

autocal:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.run_autocal

live:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.run_mm_as

live-cal:
	@echo "Starting live strategy with auto-calibration every $(AUTOCAL_INTERVAL)s"
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m scripts.run_mm_as --autocal-interval $(AUTOCAL_INTERVAL)
