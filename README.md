# mm-sim · Market making and replay

[![Checks](https://github.com/hlemonnier/Market_Making_Strat/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/hlemonnier/Market_Making_Strat/actions/workflows/ci.yml) · [MIT license](LICENSE)

Replay a recorded order book, simulate fills and measure how queue position, fees and inventory limits affect an Avellaneda–Stoikov market maker. The Python paper engines support both best quotes and full depth.

**What did the replay show?** The default strategy lost $93 over 48 held-out hours. Results depend on queue and fee assumptions. The SOLUSDC follow-up has a separate, predeclared test period.

[Archive backtest](docs/research/archive_backtest_2026-12.md) · [Fill quality study](docs/research/fill_edge_2026-12.md) · [SOLUSDC protocol](docs/research/solusdc_live_test.md)

## Start offline

Use Python 3.11 and Make. The simulator tests and coverage check work without exchange keys or PostgreSQL.

```bash
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -e ".[dev]"
make test-ci
```

For a single public-data replay, run the [one-hour example](#backtest-on-public-data). To inspect local SOLUSDC recordings without fitting a model or evaluating the test period, run the following command.

```bash
python -m scripts.solusdc_live_test --check-only --recorded logs/solusdc-quotes
```

It reports coverage for both markets and writes converted days under `logs/solusdc-live`. Missing recordings do not count as evidence. The final comparison is available only after the recording period closes and enough days pass the coverage checks.

## Simulator features

- Unified configuration via `.env` and YAML profiles under `configs/`.
- Live Binance Spot ingestion over multiplexed WebSockets with automatic exchange filter bootstrap.
- Lightweight OMS with tick/lot/min-notional validation, inventory caps, and DAY-only lifecycle for paper trading.
- Paper simulator with L1 and L2 engines that share order validation, inventory caps, time in force, stops, latency and maker/taker fees. L2 walks the book and models queue position. L1 fills up to the displayed best quantity. With `engine.queue_model: trades` in `configs/paper.yml`, both fill resting orders from the market's own trades instead.
- Event-time replay of recorded sessions: equal data, configuration and `GLOBAL_SEED` give equal trades at any speed.
- Avellaneda–Stoikov strategy loop that reacts to fills via the shared event bus and keeps inventory risk in check.
- Accounting pipeline that tracks cash/position/fees and reports conservative PnL using the latest BBO.

## Optional live data and paper trading

For the storage workflow, use a dedicated PostgreSQL database. The paper engine simulates orders.
1. Copy `.env.example` to `.env` and update your credentials and database connection string if required.
2. Review `configs/` (especially `paper.yml`) to tune fees, stop conventions, or ingestion toggles.
3. Set up storage after installing the dependencies above.
   Create the Postgres schema by applying each migration once, in order. On an existing database, apply only the files that are new to it:
   ```bash
   for f in src/data/storage/migrations/*.sql; do psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f "$f" || break; done
   ```
4. Stream live depth+BBO/trades: `python -m scripts.run_ingest_binance_ws --symbols BTCUSDC --verbose` (add more symbols with repeated `--symbols`). The process persists snapshots, diffs, BBO, and aggTrades into Postgres (`md_*` tables).
5. Run the paper engine (no strategy): `python -m scripts.run_paper_engine --symbol BTCUSDC --attach-stream`. The event bus is in-process, so without `--attach-stream` the engine receives no market data.
6. Optional – run the AS loop on top: `python -m scripts.run_mm_as --symbol BTCUSDC`. Orders and fills produced by the paper engine are now stored in `mm.orders`/`mm.fills`, and any completed auto-calibration writes the latest parameters to `mm.mm_params`.
7. Observe periodic PnL prints and adapt the strategy parameters under `configs/strategy/as.yml` or the controller.

## Replay
`make replay FROM=2025-01-01T12:00:00Z TO=2025-01-01T13:00:00Z` runs the strategy on data stored by the ingestion process. The replay uses only recorded data and never calls the exchange.

- The L2 engine needs a depth snapshot that connects to the recorded diffs. The ingestion process stores one after every connection. Sessions recorded before this was the case start with a gap, so the L2 engine has no book and logs an error: record them again.
- Compare two runs with `python -m scripts.check_replay_hash <summary.json> --fills <fills.csv>`. Create the baseline first with `--update-baseline`; the one in `configs/baselines/` is an empty placeholder.

## Backtest on public data
`python -m scripts.backtest_archive --day 2024-03-12 --start 13 --hours 1` runs the strategy on one hour of best quotes and trades from Binance's public archive. It needs no database, no account and no recorded session. Files are downloaded once to `logs/archive` and checked against their checksum.

- The archive has quotes for USD-M futures only, from 2023-05-16 to 2024-03-30. The Spot archive has trades but no quotes.
- `--set` and `--paper` change one value of the strategy or of the paper engine, for example `--set fees.min_total_bps=2`. `--base-url` selects a mirror of the archive.
- **The strategy is not profitable on this data.** On 48 held-out hours the default settings lost 93 USD, 95% interval [-180, -2]. See [the study](docs/research/archive_backtest_2026-12.md).
- **A model that predicts the value of a fill does not change that for BTC and ETH.** Quoting only when it expects a gain shows no profit from the back of the queue, even with a maker fee of 0. `python -m scripts.fill_edge_study` replays the test (`python -m pip install -e ".[research]"`), and [the study](docs/research/fill_edge_2026-12.md) has the results by fee and place in the queue.
- **SOLUSDC is the open question.** The recording window runs from 26 December 2026 through 24 January 2027 UTC. [The protocol](docs/research/solusdc_live_test.md) fixes the rule of the test before the data exists.

## Repository Layout
See `configs/` and `src/` sub-packages for module-level documentation. Each package is kept small and testable, and the tests under `src/tests/` illustrate expected behaviour.

## Contributing

For changes to fills or replay, include the smallest event sequence that reproduces the behavior. State the engine, order timing, fee and queue assumptions. See [the contributor notes](AGENTS.md) and [citation metadata](CITATION.cff).

- Format: `make fmt`
- Static checks: `make lint`
- Tests: `make test` (offline: no database or network is needed)
- Storage tests: `make test-db` with `MM_TEST_DATABASE_URL` set to a Postgres server. Each test creates its own database there and drops it. `make test` includes them when the variable is set.
- Coverage gate: `make test-ci` leaves out tests marked `slow` and requires 80% on `strategy/` and `simulator/`. `make test-slow` runs the others. CI runs both, `make lint` and `make test-db`.

## Not implemented
Historical backfill (`make backfill`) raises an error instead of pretending to work. `make autocal` is the working calibration.
