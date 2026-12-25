"""A recorded day must read like an archived one, with its holes in plain sight."""

from __future__ import annotations

import gzip
import json
from datetime import date

import numpy as np
import polars as pl
import pytest

from research.fill_edge.data import DAY_MS, load_day
from research.fill_edge.features import Features
from research.fill_edge.recorded import convert_day, holes
from research.fill_edge.simulator import OFF, QUOTE
from research.fill_edge.study import always_open
from scripts.solusdc_live_test import MODEL_2024, load_model, lower_bound, verdict

DAY = date(2026, 12, 26)
MIDNIGHT = 1_798_243_200_000


def quote(ms, update, bid=62.0, size=10.0, symbol="SOLUSDC"):
    values = {"b": f"{bid:.4f}", "B": f"{size}", "a": f"{bid + 0.01:.4f}", "A": "5"}
    return data(ms, e="bookTicker", s=symbol, u=update, E=MIDNIGHT + ms, st=1, **values)


def trade(ms, number, kind="MARKET", symbol="SOLUSDC"):
    values = {"t": number, "p": "62.0000", "q": "1.5", "X": kind, "m": True}
    return data(ms, e="trade", s=symbol, **values)


def data(ms, **values):
    update = {**values, "T": MIDNIGHT + ms}
    return {"r": MIDNIGHT + ms + 110, "m": {"stream": "any", "data": update}}


def note(ms, text):
    return {"r": MIDNIGHT + ms, "note": text}


def write(directory, name, lines, cut=0, folder=DAY):
    path = directory / "public" / folder.isoformat() / f"{name}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = gzip.compress("".join(json.dumps(line) + "\n" for line in lines).encode())
    path.write_bytes(content[: len(content) - cut])


def both(*lines):
    return [json.loads(json.dumps(x).replace("SOLUSDC", s)) for x in lines for s in SYMBOLS]


SYMBOLS = ("SOLUSDC", "SOLUSDT")


def test_overlapping_runs_give_each_update_once(tmp_path):
    first = [note(0, "open"), *both(quote(0, 1), trade(10, 7), quote(5_000, 2, bid=62.01))]
    second = [note(4_000, "open"), *both(quote(5_000, 2, bid=62.01), trade(5_500, 8))]
    write(tmp_path, "20261225T235900.000000.000000", first)
    write(tmp_path, "20261226T000004.000000.000000", second)
    report = convert_day(SYMBOLS, DAY, tmp_path, tmp_path)
    assert report["quotes"].to_list() == [2, 2]
    assert report["trades"].to_list() == [2, 2]
    assert report["missing_trades"].to_list() == [0, 0]
    day = load_day("SOLUSDC", DAY, tmp_path, thin=False)
    assert day.tick == 0.01
    assert day.quote_ms.tolist() == [0, 5_000]
    assert day.bid.tolist() == [6200, 6201]
    assert day.side.tolist() == [-1, -1]
    assert day.holes.tolist() == [[5_500, DAY_MS]]


def test_a_lost_connection_is_a_hole_unless_another_run_covers_it(tmp_path):
    lines = both(quote(0, 1), trade(1_000, 7))
    later = both(quote(9_000, 5), trade(9_500, 9))
    write(
        tmp_path, "a" * 22 + ".000000", [*lines, note(1_200, "lost"), note(8_900, "open"), *later]
    )
    report = convert_day(SYMBOLS, DAY, tmp_path, tmp_path)
    assert report["missing_trades"].to_list() == [1, 1]
    day = load_day("SOLUSDC", DAY, tmp_path, thin=False)
    assert day.holes.tolist() == [[1_000, 9_000], [9_500, DAY_MS]]
    write(tmp_path, "b" * 22 + ".000000", both(quote(900, 1), trade(5_000, 8), quote(9_100, 6)))
    convert_day(SYMBOLS, DAY, tmp_path, tmp_path)
    day = load_day("SOLUSDC", DAY, tmp_path, thin=False)
    assert day.holes.tolist() == [[9_500, DAY_MS]]


def test_a_long_silence_is_a_hole(tmp_path):
    write(tmp_path, "a" * 22 + ".000000", both(quote(0, 1), trade(1_000, 7), quote(20_000, 2)))
    convert_day(SYMBOLS, DAY, tmp_path, tmp_path)
    day = load_day("SOLUSDC", DAY, tmp_path, thin=False)
    assert day.holes.tolist() == [[1_000, 20_000], [20_000, DAY_MS]]


def test_trades_outside_the_visible_book_are_not_kept(tmp_path):
    lines = both(quote(0, 1), trade(10, 7), trade(20, 8, kind="NA"))
    write(tmp_path, "a" * 22 + ".000000", lines)
    report = convert_day(SYMBOLS, DAY, tmp_path, tmp_path)
    assert report["trades"].to_list() == [2, 2]
    assert load_day("SOLUSDC", DAY, tmp_path, thin=False).trade_ms.tolist() == [10]


def test_a_file_cut_by_a_crash_is_read_up_to_the_cut(tmp_path):
    write(tmp_path, "a" * 22 + ".000000", both(quote(0, 1), trade(10, 7), quote(20, 2)), cut=12)
    report = convert_day(SYMBOLS, DAY, tmp_path, tmp_path)
    assert report["trades"].to_list() == [1, 1]


def test_messages_on_their_way_at_midnight_belong_to_the_day_before(tmp_path):
    write(tmp_path, "20261226T225900.000000.000006", both(quote(0, 1), trade(10, 7)))
    late = both(quote(DAY_MS - 5, 9, bid=61.0), quote(DAY_MS + 5, 10))
    write(tmp_path, "20261226T235900.000000.000001", late, folder=date(2026, 12, 27))
    convert_day(SYMBOLS, DAY, tmp_path, tmp_path)
    day = load_day("SOLUSDC", DAY, tmp_path, thin=False)
    assert day.quote_ms.tolist() == [0, DAY_MS - 5]


def test_a_day_without_a_recording_is_one_hole(tmp_path):
    report = convert_day(SYMBOLS, DAY, tmp_path, tmp_path)
    assert report["hole_seconds"].to_list() == [86_400.0, 86_400.0]


@pytest.mark.parametrize(
    ("spans", "expected"),
    [
        ([(0, DAY_MS)], []),
        ([(-50, 1_000), (900, DAY_MS + 5)], []),
        ([(0, 1_000), (1_499, DAY_MS)], []),
        ([(5_000, 6_000), (0, 1_000)], [[1_000, 5_000], [6_000, DAY_MS]]),
    ],
)
def test_holes_are_what_no_run_covers(spans, expected):
    assert holes(np.array(spans)).tolist() == expected


def test_nothing_is_quoted_in_a_hole_nor_for_a_minute_after(tmp_path):
    lines = both(quote(0, 1), trade(500, 7), quote(30_000, 2), trade(30_500, 8))
    write(tmp_path, "a" * 22 + ".000000", lines)
    convert_day(SYMBOLS, DAY, tmp_path, tmp_path)
    state = always_open(load_day("SOLUSDC", DAY, tmp_path, thin=False), 100)
    assert (state[:4] == QUOTE).all()  # signals at 100 to 400 ms
    assert (state[4:] == OFF).all()


def test_the_2024_model_reads_the_features_in_their_order(tmp_path):
    write(tmp_path, "a" * 22 + ".000000", both(quote(0, 1), trade(500, 7), quote(900, 2)))
    convert_day(SYMBOLS, DAY, tmp_path, tmp_path)
    own, sister = (load_day(symbol, DAY, tmp_path, thin=False) for symbol in SYMBOLS)
    features = Features(own, sister, 5.0, 5.0)
    features.at(np.array([1_000]))
    assert list(json.loads(MODEL_2024.read_text())["weights"]) == features.names
    assert load_model(MODEL_2024).weights.shape == (len(features.names),)


@pytest.mark.parametrize(
    ("held", "pnl", "fills", "expected"),
    [
        ([9, 10, 11], [9, 10, 11], 50, "confirmed"),
        ([9, 10, 11], [-20, 10, 40], 50, "open"),
        ([9, 10, 11], [-40, 10, 20], 50, "rejected"),
        ([-20, 10, 40], [9, 10, 11], 50, "rejected"),
        ([9, 10, 11], [9, 10, 11], 3, "rejected"),
    ],
)
def test_verdict(held, pnl, fills, expected):
    rows = pl.DataFrame({"held_60000ms_usd": held, "gross_usd": pnl, "fills": [fills] * 3})
    assert verdict(rows)[0] == expected


def test_lower_bound_is_the_one_of_a_t_test():
    # Mean 10, standard error 1 / sqrt(3), and 4.303 is the 97.5% quantile with 2 degrees.
    assert lower_bound(np.array([9.0, 10.0, 11.0])) == pytest.approx(10 - 4.3027 / 3**0.5, abs=1e-4)
