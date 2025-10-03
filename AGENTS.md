# Repository Guidelines

## Project Structure & Module Organization
Runtime packages live in `src/`, split by concern: `core/` shared utilities, `simulator/` engines, `strategy/` decision logic, `oms/` order routing, and `accounting/` reporting. Support code sits in `calibration/`, `replay/`, and `data/`. Tests mirror the runtime layout under `src/tests/`. Configuration profiles are under `configs/`, while operational entry points and CLI scripts reside in `scripts/`. Long-form notes belong in `docs/`; keep generated artifacts in `logs/` and out of version control.

## Build, Test, and Development Commands
- `python -m venv venv && source venv/bin/activate`: create/activate a local environment.
- `pip install -e .[dev]`: install runtime plus developer dependencies.
- `make fmt`: format code with Black and isort.
- `make lint`: run Ruff and mypy checks wired in the Makefile.
- `make test`: execute the pytest suite with strict markers and coverage settings.
- `python -m scripts.run_mm_as --symbol BTCUSDC`: run the end-to-end Avellaneda–Stoikov loop (assumes ingest + paper engine).

## Coding Style & Naming Conventions
- Target Python 3.11; keep imports absolute from `src` to avoid path hacks.
- Use 4-space indentation, snake_case for modules/functions, PascalCase for classes, and UPPER_SNAKE_CASE for constants.
- Respect the shared 100-character line limit (`black`, `ruff`, `isort` enforce it).
- Lean on pydantic models for config validation and prefer explicit type hints for domain models.

## Testing Guidelines
- Use pytest; async cases must carry `@pytest.mark.asyncio` because `--strict-markers` is enabled.
- Mirror package boundaries (e.g., `src/tests/test_oms_orders.py` for `src/oms/orders.py`).
- Run focused suites with `pytest src/tests/<package>` before exercising the full suite.
- Cover edge scenarios around inventory caps, fee calculations, and replay buffering to satisfy branch coverage expectations.

## Commit & Pull Request Guidelines
- Write imperative, scope-prefixed commits such as `strategy: adjust inventory tilt` grouped by logical change.
- Reference tickets or issue IDs in commit bodies or PR descriptions when available.
- Run `make fmt lint test` before pushing; attach noteworthy output or screenshots when behaviour changes.
- PR descriptions should summarise intent, list user-facing toggles, and link to configs or scripts that need operator updates.

## Configuration & Secrets
Load credentials from `.env` (based on `.env.example`) and avoid checking secrets into Git. Tune strategy, paper engine, and ingest parameters via YAML files under `configs/`; document new keys inline and default them for safe paper trading. Update relevant CLI docstrings in `scripts/` when adding flags so operators can rely on `--help` output.
