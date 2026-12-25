from accounting.pnl import conservative_mark, mid_mark


def test_conservative_vs_mid_marking():
    position = 1.0
    bid = 99.5
    ask = 100.5
    assert conservative_mark(position, bid, ask) == position * bid
    assert mid_mark(position, (bid + ask) / 2) == position * 100.0

    short_pos = -2.0
    assert conservative_mark(short_pos, bid, ask) == short_pos * ask
