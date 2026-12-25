"""Replay one passive order per side against recorded quotes and trades."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from research.fill_edge.data import DAY_MS, MarketDay

OFF, QUOTE, REDUCE = 0, 1, 2
NO_PRICE = -(2**30)
TRADES_ONLY = -(2**40)
HORIZONS_MS = (100, 1_000, 5_000, 30_000, 60_000)
FILL_COLUMNS = ("ms", "side", "price", "quantity", "cause", "joined_ms", "ahead", "position")
BY_TRADE, BY_TRADE_THROUGH, BY_OPPOSITE_QUOTE = 0, 1, 2
_PENDING = 4096


@dataclass(frozen=True, slots=True)
class Quoter:
    """How the order is placed and when it fills.

    ``queue_share`` is the share of the displayed size that is ahead of us when we join a price: 1 is
    the back of the queue, 0 the front. ``even_cancels`` spreads the cancels of others evenly over
    the queue; otherwise they are behind us until the display proves the contrary.
    ``opposite_gap`` is the distance in ticks to the opposite quote below which it fills us: 1 when
    it reaches our price, 0 when it must pass it, ``TRADES_ONLY`` when only trades fill us.
    ``distance_bps`` is None to join the best price, or a distance from the mid.
    """

    lot: float
    queue_share: float = 1.0
    even_cancels: bool = False
    latency_ms: int = 12
    max_lots: float = 10.0
    opposite_gap: int = 1
    distance_bps: float | None = None
    step_ms: int = 10


@njit(cache=True)
def gate(value: np.ndarray, start: float, stop: float, reduce_above: float) -> np.ndarray:
    """Quote from ``start`` until the value falls to ``stop``. Above ``reduce_above``, reduce only."""

    state = np.zeros(len(value), np.int8)
    live = False
    for i in range(len(value)):
        live = value[i] > (stop if live else start)
        state[i] = QUOTE if live else (REDUCE if value[i] > reduce_above else OFF)
    return state


def simulate(
    day: MarketDay, bid_gate: np.ndarray, ask_gate: np.ndarray, quoter: Quoter
) -> dict[str, np.ndarray]:
    """Return the fills of a day. Prices are in ticks, quantities in lots.

    ``bid_gate`` and ``ask_gate`` hold one state per ``step_ms``, the first at ``step_ms``.
    """

    fills = _replay(
        day.quote_ms.astype(np.int64),
        day.bid.astype(np.int64),
        day.bid_size.astype(np.float64),
        day.ask.astype(np.int64),
        day.ask_size.astype(np.float64),
        day.trade_ms.astype(np.int64),
        day.price.astype(np.int64),
        day.size.astype(np.float64),
        day.side.astype(np.int64),
        bid_gate,
        ask_gate,
        -1.0 if quoter.distance_bps is None else quoter.distance_bps,
        quoter.lot,
        quoter.queue_share,
        quoter.even_cancels,
        quoter.latency_ms,
        quoter.max_lots,
        quoter.opposite_gap,
        quoter.step_ms,
    )
    return {name: fills[:, i] for i, name in enumerate(FILL_COLUMNS)}


def markouts(day: MarketDay, fills: dict[str, np.ndarray]) -> dict[int, np.ndarray]:
    """Value of each fill before fees, in bps of its price: spread captured plus later move."""

    side, price, when = fills["side"], fills["price"], fills["ms"]
    return {h: 1e4 * side * (day.mid(when + h) - price) / price for h in HORIZONS_MS}


def gross_pnl(day: MarketDay, fills: dict[str, np.ndarray], lot: float) -> tuple[float, float]:
    """PnL before fees with the last position marked at mid, and traded notional, in USD."""

    if len(fills["ms"]) == 0:
        return 0.0, 0.0
    close = float(day.mid(np.array([DAY_MS - 1]))[0])
    signed = fills["side"] * fills["quantity"]
    pnl = float(np.sum(signed * (close - fills["price"])))
    notional = float(np.sum(fills["quantity"] * fills["price"]))
    return pnl * day.tick * lot, notional * day.tick * lot


@njit(cache=True)
def _replay(  # type: ignore[no-untyped-def]
    quote_ms,
    bids,
    bid_sizes,
    asks,
    ask_sizes,
    trade_ms,
    trade_price,
    trade_size,
    trade_side,
    bid_gate,
    ask_gate,
    distance_bps,
    lot,
    queue_share,
    even_cancels,
    latency_ms,
    max_lots,
    opposite_gap,
    step_ms,
):
    """Events of one ms are handled trades first, then quotes, signals and our own messages."""

    fills = np.empty((1024, len(FILL_COLUMNS)))
    count = 0
    # State of our order on each side: 0 is the bid, 1 the ask.
    price = np.array([NO_PRICE, NO_PRICE])
    left = np.zeros(2)
    ahead = np.zeros(2)
    joined_behind = np.zeros(2)
    joined_ms = np.zeros(2)
    seen = np.zeros(2, np.bool_)  # the size displayed at our price is known
    displayed = np.zeros(2)
    traded = np.zeros(2)  # at our price since the last quote
    # Messages on their way to the exchange, and the price of the last one.
    due_ms = np.zeros((2, _PENDING), np.int64)
    due_price = np.zeros((2, _PENDING), np.int64)
    due_lots = np.zeros((2, _PENDING))
    head = np.zeros(2, np.int64)
    tail = np.zeros(2, np.int64)
    sent = np.array([NO_PRICE, NO_PRICE])

    position = 0.0
    bid = ask = NO_PRICE
    bid_size = ask_size = 0.0
    iq = it = 0
    signal = -1
    never = 1 << 60
    while True:
        t_trade = trade_ms[it] if it < len(trade_ms) else never
        t_quote = quote_ms[iq] if iq < len(quote_ms) else never
        t_signal = (signal + 2) * step_ms if signal + 1 < len(bid_gate) else never
        t_message = never
        messenger = 0
        for s in range(2):
            if head[s] < tail[s] and due_ms[s, head[s] % _PENDING] < t_message:
                t_message = due_ms[s, head[s] % _PENDING]
                messenger = s
        now = min(t_trade, t_quote, t_signal, t_message)
        if now >= DAY_MS:
            break
        if count + 2 > len(fills):
            fills = np.concatenate((fills, np.empty_like(fills)))

        decide = False
        if t_trade == now:
            s = 0 if trade_side[it] < 0 else 1
            sign = 1 - 2 * s
            if price[s] != NO_PRICE:
                beyond = sign * (trade_price[it] - price[s])
                quantity = 0.0
                cause = BY_TRADE
                if beyond < 0:
                    quantity = left[s]
                    cause = BY_TRADE_THROUGH
                elif beyond == 0 and seen[s]:
                    traded[s] += trade_size[it]
                    surplus = trade_size[it] - ahead[s]
                    ahead[s] = max(-surplus, 0.0)
                    if surplus > 1e-9:
                        quantity = min(left[s], np.round(surplus / lot, 6))
                if quantity > 0:
                    fills[count] = np.array(
                        [
                            now,
                            sign,
                            price[s],
                            quantity,
                            cause,
                            joined_ms[s],
                            joined_behind[s],
                            position,
                        ]
                    )
                    count += 1
                    position = np.round(position + sign * quantity, 6)
                    left[s] -= quantity
                    if left[s] < 1e-6:
                        price[s] = NO_PRICE
                        if head[s] == tail[s]:
                            sent[s] = NO_PRICE
            it += 1
        elif t_quote == now:
            bid, ask, bid_size, ask_size = bids[iq], asks[iq], bid_sizes[iq], ask_sizes[iq]
            iq += 1
            for s in range(2):
                if price[s] == NO_PRICE:
                    continue
                sign = 1 - 2 * s
                own, opposite, size = (bid, ask, bid_size) if s == 0 else (ask, bid, ask_size)
                if sign * (opposite - price[s]) < opposite_gap:
                    fills[count] = np.array(
                        [
                            now,
                            sign,
                            price[s],
                            left[s],
                            BY_OPPOSITE_QUOTE,
                            joined_ms[s],
                            joined_behind[s],
                            position,
                        ]
                    )
                    count += 1
                    position = np.round(position + sign * left[s], 6)
                    left[s] = 0
                    price[s] = NO_PRICE
                    if head[s] == tail[s]:
                        sent[s] = NO_PRICE
                    continue
                behind = sign * (own - price[s])
                if behind < 0:  # nobody else is left at our price
                    ahead[s] = displayed[s] = 0.0
                    seen[s] = True
                elif behind == 0:
                    if not seen[s]:
                        ahead[s] = joined_behind[s] = queue_share * size
                        seen[s] = True
                    else:
                        rest = displayed[s] - traded[s]
                        if even_cancels and displayed[s] > 0 and rest > size:
                            ahead[s] *= max(0.0, 1.0 - (rest - size) / max(rest, 1e-12))
                        ahead[s] = min(ahead[s], size)
                    displayed[s] = size
                    traded[s] = 0.0
            # At the best price we follow the market at once, after the last quote of the ms.
            decide = distance_bps < 0 and t_quote != (quote_ms[iq] if iq < len(quote_ms) else never)
        elif t_signal == now:
            signal += 1
            decide = True
        else:  # one of our messages reaches the exchange
            s = messenger
            slot = head[s] % _PENDING
            target, lots = due_price[s, slot], due_lots[s, slot]
            head[s] += 1
            sign = 1 - 2 * s
            own, opposite, size = (bid, ask, bid_size) if s == 0 else (ask, bid, ask_size)
            if target == NO_PRICE:
                price[s] = NO_PRICE
                left[s] = 0
            elif price[s] == target and 0 < left[s] <= lots + 1e-6:
                pass  # already there
            elif sign * (opposite - target) <= 0:  # post-only: it would take
                price[s] = NO_PRICE
                left[s] = 0
                if head[s] == tail[s]:
                    sent[s] = NO_PRICE
            else:
                price[s] = target
                left[s] = lots
                joined_ms[s] = now
                traded[s] = displayed[s] = ahead[s] = 0.0
                behind = sign * (own - target)
                seen[s] = behind <= 0
                joined_behind[s] = -1.0 if behind > 0 else 0.0
                if behind == 0:
                    ahead[s] = joined_behind[s] = queue_share * size
                    displayed[s] = size

        if not decide or signal < 0 or bid == NO_PRICE:
            continue
        for s in range(2):
            sign = 1 - 2 * s
            state = bid_gate[signal] if s == 0 else ask_gate[signal]
            lots = min(1.0, max_lots - sign * position if state == QUOTE else -sign * position)
            target = NO_PRICE
            if state != OFF and lots > 1e-6:
                own, opposite = (bid, ask) if s == 0 else (ask, bid)
                if distance_bps < 0:
                    target = own
                else:
                    mid = 0.5 * (bid + ask)
                    wanted = mid * (1 - sign * 1e-4 * distance_bps)
                    # Never better than the best price, and moved only by a quarter of the distance.
                    if s == 0:
                        target = min(int(np.floor(wanted + 1e-9)), own)
                    else:
                        target = max(int(np.ceil(wanted - 1e-9)), own)
                    close = abs(target - sent[s]) <= 0.25 * 1e-4 * distance_bps * mid
                    if sent[s] != NO_PRICE and close and sign * (sent[s] - opposite) < 0:
                        target = sent[s]
            resting = due_lots[s, (tail[s] - 1) % _PENDING] if head[s] < tail[s] else left[s]
            too_large = target != NO_PRICE and lots < resting - 1e-6  # replaced, and queues again
            if (target != sent[s] or too_large) and tail[s] - head[s] < _PENDING - 1:
                slot = tail[s] % _PENDING
                due_ms[s, slot], due_price[s, slot] = now + latency_ms, target
                due_lots[s, slot] = lots
                tail[s] += 1
                sent[s] = target
    return fills[:count]
