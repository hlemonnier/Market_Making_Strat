"""A recorded Binance session must be correct and replayable.

Failure modes covered:
- aggTrade aggressors are inverted relative to trade events
- the depth snapshot is taken before the socket opens, so the recording starts with a gap
- nothing is snapshotted after a reconnect, so the recording never recovers
- the minimum notional is ignored when Binance sends it in the NOTIONAL filter
- filters of a second symbol overwrite those of the traded symbol
- a server that closes every connection at once is called in a tight loop
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from core.config import Settings
from core.eventbus import EventBus
from data.binance.ws_stream import BinanceWebSocketStream
from tests.offline_market import SYMBOL, VENUE, MemoryRepository

T_MS = 1_735_732_800_000


def agg_trade(trade_id: int, *, buyer_is_maker: bool) -> dict[str, Any]:
    return {
        "e": "aggTrade",
        "E": T_MS,
        "s": SYMBOL,
        "a": trade_id,
        "p": "100.10",
        "q": "0.5",
        "f": trade_id,
        "l": trade_id,
        "T": T_MS,
        "m": buyer_is_maker,
    }


def raw_trade(trade_id: int, *, buyer_is_maker: bool) -> dict[str, Any]:
    return {
        "e": "trade",
        "E": T_MS,
        "s": SYMBOL,
        "t": trade_id,
        "p": "100.10",
        "q": "0.5",
        "b": 1,
        "a": 2,
        "T": T_MS,
        "m": buyer_is_maker,
    }


def depth_update(first: int, final: int) -> dict[str, Any]:
    return {
        "e": "depthUpdate",
        "E": T_MS,
        "s": SYMBOL,
        "U": first,
        "u": final,
        "b": [["100.00", "1.0"]],
        "a": [["100.10", "2.0"]],
    }


class FakeSocket:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self._messages = messages

    async def __aiter__(self):
        for message in self._messages:
            yield json.dumps({"stream": "test", "data": message})

    async def close(self) -> None:
        return None


class Exchange:
    """REST and WebSocket endpoints that log the order in which they are used."""

    def __init__(self, sessions: list[list[dict[str, Any]]]) -> None:
        self.sessions = sessions
        self.log: list[str] = []

    def rest(self, request: httpx.Request) -> httpx.Response:
        symbol = request.url.params["symbol"]
        if request.url.path == "/api/v3/exchangeInfo":
            own = symbol == SYMBOL
            filters = [
                {"filterType": "LOT_SIZE", "stepSize": "0.00001000" if own else "1.00000000"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.10000000" if own else "5.00000000"},
                {"filterType": "NOTIONAL", "minNotional": "5.00000000" if own else "99.00000000"},
            ]
            return httpx.Response(200, json={"symbols": [{"filters": filters}]})
        self.log.append("snapshot")
        body = {"lastUpdateId": 10, "bids": [["100.00", "1.0"]], "asks": [["100.10", "1.0"]]}
        return httpx.Response(200, json=body)

    async def connect(self, *_: Any, **__: Any) -> FakeSocket:
        if not self.sessions:
            raise asyncio.CancelledError  # The operator stops the stream.
        self.log.append("connect")
        return FakeSocket(self.sessions.pop(0))


async def record(
    monkeypatch: pytest.MonkeyPatch,
    sessions: list[list[dict[str, Any]]],
    symbols: list[str] | None = None,
    delay: float = 0.0,
) -> tuple[Exchange, MemoryRepository, Settings]:
    exchange = Exchange(sessions)
    client = httpx.AsyncClient

    def offline_client(**kwargs: Any) -> httpx.AsyncClient:
        kwargs.pop("verify", None)
        return client(transport=httpx.MockTransport(exchange.rest), **kwargs)

    monkeypatch.setattr("data.binance.ws_stream.httpx.AsyncClient", offline_client)
    monkeypatch.setattr("data.binance.ws_stream.connect", exchange.connect)
    monkeypatch.setattr("data.binance.ws_stream.RECONNECT_DELAY_SECONDS", delay, raising=False)
    settings = Settings.load(VENUE, symbol=SYMBOL)
    repo = MemoryRepository()
    stream = BinanceWebSocketStream(
        settings=settings,
        symbols=symbols or [SYMBOL],
        bus=EventBus(),
        repo=repo,  # type: ignore[arg-type]
    )
    await stream.run()
    return exchange, repo, settings


@pytest.mark.asyncio
async def test_aggressor_side_is_the_same_for_both_trade_feeds(monkeypatch) -> None:
    messages = [
        agg_trade(1, buyer_is_maker=True),
        agg_trade(2, buyer_is_maker=False),
        raw_trade(3, buyer_is_maker=True),
        raw_trade(4, buyer_is_maker=False),
    ]
    _, repo, _ = await record(monkeypatch, [messages])
    # When the buyer is the maker, the seller crossed the spread.
    assert [row["aggressor"] for row in repo.trades] == ["S", "B", "S", "B"]


@pytest.mark.asyncio
async def test_each_connection_records_a_snapshot_after_it_opens(monkeypatch) -> None:
    exchange, repo, _ = await record(monkeypatch, [[depth_update(9, 11)], [depth_update(20, 22)]])
    assert exchange.log == ["connect", "snapshot", "connect", "snapshot"]
    assert len(repo.snapshots) == 2
    assert [(row["u_from"], row["u_to"]) for row in repo.diffs] == [(9, 11), (20, 22)]


@pytest.mark.asyncio
async def test_exchange_filters_describe_the_traded_symbol(monkeypatch) -> None:
    _, _, settings = await record(monkeypatch, [[]], symbols=[SYMBOL, "ETHUSDC"])
    meta = settings.symbol_meta
    assert (meta["lot_size"], meta["tick_size"], meta["min_notional"]) == (0.00001, 0.1, 5.0)


@pytest.mark.asyncio
async def test_reconnects_after_a_clean_close_are_spaced_out(monkeypatch) -> None:
    started = asyncio.get_running_loop().time()
    exchange, _, _ = await record(monkeypatch, [[], [], []], delay=0.05)
    assert exchange.log.count("connect") == 3
    assert asyncio.get_running_loop().time() - started >= 0.1
