"""What the repository stores must come back unchanged, through the real queries.

Failure modes covered:
- the connection URL of .env.example is refused by the driver
- duplicates of a reconnecting feed are stored twice, or fail
- time bounds, ordering or symbol case select the wrong rows
- a run cannot be closed, or its orders, fills and exposures cannot be found again
- hazard fits cannot be stored, or the wrong one is loaded
"""

from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from calibration.hazard_eval import HazardEvalReport
from calibration.hazard_fit import HazardFitResult
from core.types import Fill, OrderSide, OrderStatus
from data.storage.repo import MarketDataRepository
from data.storage.repo_hazard import HazardPersistence
from tests.offline_market import SYMBOL, T0, VENUE, make_order

pytestmark = [pytest.mark.postgres, pytest.mark.asyncio]


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


async def test_market_data_round_trip(repo: MarketDataRepository) -> None:
    for seconds, update_id in ((0, 10), (60, 500)):
        snapshot = {
            "ts": at(seconds),
            "symbol": SYMBOL,
            "last_update_id": update_id,
            "bids": [["100.01", "1.5"]],
            "asks": [["100.02", "2"]],
        }
        await repo.insert_snapshot(snapshot)
        await repo.insert_snapshot(snapshot)
    first = await repo.get_last_snapshot_before(SYMBOL, None)
    middle = await repo.get_last_snapshot_before("btcusdc", at(59))
    last = await repo.get_last_snapshot_before(SYMBOL, at(60))
    assert first is not None and middle is not None and last is not None
    assert (first["last_update_id"], middle["last_update_id"]) == (10, 10)
    assert (last["last_update_id"], last["bids"]) == (500, [["100.01", "1.5"]])
    assert await repo.get_last_snapshot_before(SYMBOL, at(-1)) is None
    assert await repo.get_last_snapshot_before("ETHUSDC", None) is None

    diffs = [
        {
            "ts": at(i),
            "symbol": SYMBOL,
            "u_from": 10 * i + 1,
            "u_to": 10 * i + 10,
            "bids": [["100.01", str(i)]],
            "asks": [],
        }
        for i in range(5)
    ]
    assert await repo.insert_l2_diff_batch(list(reversed(diffs))) == 5
    assert await repo.insert_l2_diff_batch(diffs[2:4]) == 0
    rows = [row async for row in repo.iter_l2_diffs_from_u(SYMBOL, 20, end_ts=at(3))]
    assert [(row["u_from"], row["u_to"]) for row in rows] == [(11, 20), (21, 30), (31, 40)]
    assert rows[0]["bids"] == [["100.01", "1"]]
    rows = [row async for row in repo.iter_l2_diffs_from_u(SYMBOL, 0, start_ts=at(3))]
    assert [row["ts"] for row in rows] == [at(3), at(4)]
    count = await repo.count_l2_diff_events(SYMBOL, start_ts=at(1), end_ts=at(3))
    assert count == {"diffs": 3}

    quotes = [
        {"ts": at(i), "symbol": SYMBOL, "bid": 100 + i, "bid_sz": 1, "ask": 101 + i, "ask_sz": 2}
        for i in range(3)
    ]
    crossed = {**quotes[0], "bid": 105}
    assert await repo.insert_bbo_batch([*reversed(quotes), crossed]) == 3
    stored = await repo.fetch_bbo_rows(SYMBOL, start_ts=at(1), end_ts=at(2))
    assert [(float(row["bid"]), float(row["ask_sz"])) for row in stored] == [(101, 2), (102, 2)]
    streamed = [row["ts"] async for row in repo.iter_bbo(SYMBOL)]
    assert streamed == [at(0), at(1), at(2)]

    trade = {"ts": at(1), "symbol": SYMBOL, "px": "100.5", "sz": "0.25", "aggressor": "S"}
    assert await repo.insert_trades_batch([{**trade, "trade_id": i} for i in (1, 2)]) == 2
    assert await repo.insert_trades_batch([{**trade, "trade_id": 2}]) == 0
    trades = [row async for row in repo.iter_trades(SYMBOL, start_ts=at(0), end_ts=at(1))]
    assert [(row["trade_id"], row["aggressor"], float(row["sz"])) for row in trades] == [
        (1, "S", 0.25),
        (2, "S", 0.25),
    ]


async def test_run_with_its_trading_activity(repo: MarketDataRepository) -> None:
    run, other = uuid.uuid4(), uuid.uuid4()
    for run_uuid in (run, other):
        await repo.register_run(
            run_uuid=run_uuid,
            started_at=at(0),
            symbol=SYMBOL,
            mode="live",
            deterministic=False,
            global_seed="7",
            hazard_fit_id=None,
            code_rev="abc",
            config_hash="def",
        )
    await repo.complete_run(run, ended_at=at(60), notes="done")
    # The session identifies its run with text.
    stored = await repo.get_run(str(run))  # type: ignore[arg-type]
    assert stored is not None
    assert (stored["ended_at"], stored["notes"], stored["global_seed"]) == (at(60), "done", "7")
    still_open = await repo.get_run(other)
    assert still_open is not None and still_open["ended_at"] is None

    order = make_order(str(uuid.uuid4()), OrderSide.SELL, 0.0012, 60_000.01)
    await repo.upsert_order(order, run_id=str(run))
    order.mark_working(at(1))
    order.mark_filled(0.0012, at(2))
    await repo.upsert_order(order, run_id=str(run))
    fill = Fill(
        order_id=order.order_id,
        symbol=SYMBOL,
        venue=VENUE,
        side=order.side,
        price=60_000.01,
        quantity=0.0012,
        fee=0.0014400002,
        liquidity="maker",
        ts_event=at(2),
        ts_ingest=at(2),
    )
    await repo.insert_fill(fill, run_id=str(run))
    await repo.insert_fill(replace(fill, ts_event=at(1)), run_id=str(run))

    orders = await repo.fetch_orders_by_run(str(run))
    assert [(row["status"], row["ts_ack"], row["ts_done"]) for row in orders] == [
        (OrderStatus.FILLED.name, at(1), at(2))
    ]
    fills = await repo.fetch_fills_by_run(str(run))
    assert [(row["ts"], row["side"], row["liquidity"]) for row in fills] == [
        (at(1), "SELL", "MAKER"),
        (at(2), "SELL", "MAKER"),
    ]
    assert (float(fills[0]["px"]), float(fills[0]["fee"])) == (60_000.01, 0.0014400002)
    windowed = await repo.fetch_fills(SYMBOL, start_ts=at(2), end_ts=None, run_id=str(run))
    assert [row["ts"] for row in windowed] == [at(2)]
    assert await repo.fetch_fills_by_run(str(other)) == []

    exposure = {
        "symbol": SYMBOL,
        "side": OrderSide.SELL,
        "delta_ticks": 0,
        "ts_start": at(0),
        "ts_end": at(2),
        "time_exposed": 2.0,
        "fills_cnt": 1,
        "fills_qty": 0.0012,
        "spread_avg": 0.5,
        "run_id": str(run),
    }
    await repo.insert_exposure_batch(
        [exposure, exposure, {**exposure, "delta_ticks": 3, "run_id": str(other)}]
    )
    assert len(await repo.fetch_exposures_by_run(str(run))) == 2
    totals = await repo.aggregate_exposures(SYMBOL, start_ts=at(0), end_ts=at(5), run_id=str(run))
    assert [
        (row["delta_ticks"], float(row["time_exposed"]), int(row["fills_cnt"])) for row in totals
    ] == [(0, 4.0, 2)]
    assert await repo.aggregate_exposures(SYMBOL, start_ts=at(3), end_ts=None) == []


async def test_latest_parameters_and_hazard_fits(repo: MarketDataRepository) -> None:
    assert await repo.latest_mm_params(SYMBOL) is None
    params = {"A": 5.0, "k": 100.0, "sigma": 1e-4, "gamma": 1e-7, "tau": 1.8, "spread_scale": 1.0}
    await repo.insert_mm_params({**params, "ts": at(5), "symbol": SYMBOL, "tau": 1.5})
    await repo.insert_mm_params({**params, "ts": at(0), "symbol": SYMBOL})
    latest = await repo.latest_mm_params(SYMBOL)
    assert latest is not None
    assert (float(latest["tau"]), float(latest["gamma"]), float(latest["a"])) == (1.5, 1e-7, 5.0)
    earlier = await repo.latest_mm_params(SYMBOL, before=at(4))
    assert earlier is not None and float(earlier["tau"]) == 1.8
    assert await repo.latest_mm_params(SYMBOL, before=at(-1)) is None

    hazard = HazardPersistence(repo.engine)
    assert await hazard.latest_fit(SYMBOL) is None
    fit = HazardFitResult(
        feature_names=("bias", "sigma"),
        beta_total=(0.1, 0.2),
        beta_ratio=(0.3, 0.4),
        dt_ms=50,
        rho_min=1e-6,
        rho_max=1e3,
        metadata={"sample_count": 3.0},
    )
    newer = replace(fit, beta_total=(0.5, 0.6))
    for candidate in (fit, newer):
        fit_id = await hazard.insert_fit(
            symbol=SYMBOL, fit=candidate, dataset_start=at(0), dataset_end=at(1)
        )
    assert await hazard.latest_fit("btcusdc") == newer
    report = HazardEvalReport(
        ttf_mae_ms=1.0,
        ttf_mape=0.1,
        fill_ratio_mae={1.0: 0.2},
        fill_ratio_brier={1.0: 0.3},
        per_delta={0: {"ttf_mae_ms": 1.0}},
        monotonic_total=True,
        monotonic_fill=False,
    )
    evaluation = await hazard.insert_eval(
        symbol=SYMBOL, fit_id=fit_id, report=report, dataset_start=at(0), dataset_end=at(1)
    )
    assert evaluation > 0
