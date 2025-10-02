# mm-sim

Prototype Avellaneda–Stoikov market-making simulator with modular ingestion, replay, paper-engine, and calibration components.

## Features
- Unified configuration via `.env` and YAML profiles under `configs/`.
- Live Binance Spot ingestion over multiplexed WebSockets with automatic exchange filter bootstrap.
- Lightweight OMS with tick/lot/min-notional validation, inventory caps, and DAY-only lifecycle for paper trading.
- Paper simulator supports both L1 and L2 engines: walk-the-book fills, partials, latencies, and maker/taker fee modelling.
- Avellaneda–Stoikov strategy loop that reacts to fills via the shared event bus and keeps inventory risk in check.
- Accounting pipeline that tracks cash/position/fees and reports conservative PnL using the latest BBO.

## Quick Start
1. Copy `.env.example` to `.env` and update your credentials and database connection string if required.
2. Review `configs/` (especially `paper.yml`) to tune fees, stop conventions, or ingestion toggles.
3. Install dependencies: `pip install -e .[dev]`.
4. Stream live depth+BBO/trades: `python -m scripts.run_ingest_binance_ws --symbols BTCUSDT --verbose` (add more symbols with repeated `--symbols`). The process persists snapshots, diffs, BBO, and aggTrades into Postgres (`md_*` tables).
5. Run the paper engine (no strategy): `python -m scripts.run_paper_engine --symbol BTCUSDT --attach-stream` or run it separately without `--attach-stream` if you keep the feed in another process.
6. Optional – run the AS loop on top: `python -m scripts.run_mm_as --symbol BTCUSDT`. Orders and fills produced by the paper engine are now stored in `mm.orders`/`mm.fills`, and any completed auto-calibration writes the latest parameters to `mm.mm_params`.
7. Observe periodic PnL prints and adapt the strategy parameters under `configs/strategy.yml` or the controller.

## Repository Layout
See `configs/` and `src/` sub-packages for module-level documentation. Each package is kept small and testable, and the tests under `src/tests/` illustrate expected behaviour.

## Development
- Format: `make fmt`
- Static checks: `make lint`
- Tests: `make test`
- CI smoke: `make test-ci` (marks out `slow` suites and enforces 80% cov on `strategy/`, `simulator/`)

Feel free to iterate over the scaffolding; most modules expose TODO markers highlighting natural next enhancements (replay, persistence, deeper fill models).
