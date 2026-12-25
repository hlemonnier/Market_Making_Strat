# Can a prediction of fill quality make the market maker profitable?

## Question
`archive_backtest_2026-12.md` ends on a loss of 1.2 bps per fill and three things that could remove it: a maker
rebate, less latency, or a model that sees the jumps coming. This study tests the three together. The model follows
M5 of [the-cost-of-learning-to-trade](https://github.com/hlemonnier/the-cost-of-learning-to-trade/pull/16), which
predicts the value of a fill and quotes only when it is high enough.

## Answer
**No for BTC and ETH.** From the back of the queue, no fee tested makes the filtered quotes reliably profitable.

| Place in the queue | Fee +0.2 bps | Fee 0 (USDC contracts today) | Rebate 0.5 bps (highest tier) |
|---|---|---|---|
| Front, nobody ahead | BTCUSDT only | BTCUSDT only | BTCUSDT, BTCUSDC, ETHUSDC |
| 5% of the displayed size ahead | no | BTCUSDT only | BTCUSDT, BTCUSDC |
| 25% ahead | no | no | BTCUSDT, BTCUSDC, ETHUSDC |
| Back, the normal case | no | no | no |

The table names the contracts that pass, among BTCUSDT, BTCUSDC and ETHUSDC. ETHUSDC was not run at +0.2 bps.

- The filter works: it takes the value of a fill at the back from between -0.8 and -1.1 bps to between -0.2 and -0.4.
  It does so by refusing 99% of the fills, and what is left is still not positive.
- The gain at the front is real in the simulator and out of reach in practice (see below).
- In the rebate column the fills themselves are worth less than zero, except for BTCUSDT at the very front. The rebate
  pays, not the prediction.
- **SOLUSDC is the exception, and it is not proven.** In March 2024 its filtered fills were worth +1.25 bps from the
  back of the queue. It was a secondary market of the plan, its PnL misses the rule, and no quotes exist to check it later.

![Value of a fill by place in the queue](fill_edge_2026-12_queue.png)

## Method
- Binance USD-M futures, best quotes and individual trades from the public archive. Each contract is read with its
  sister (BTCUSDC with BTCUSDT, and so on), because the USDT contract moves first.
- Training 2024-01-22 to 02-11, choice of the thresholds 02-12 to 02-25 (about 550 settings), test on the 30 days
  from 02-26 to 03-30 that this repository had not used. The plan, the code and the models were frozen with their
  hashes before the test days were opened, and the test ran once.
- The quoter rests one small order per side at the best price (0.004 BTC, 0.08 ETH, 2 SOL), at most 10 of them in
  position. Latency is 12 ms. A fill needs recorded trades to use up the size ahead, a trade through the price, or
  the opposite quote reaching it.
- The model is a ridge regression of the mid move 5 s after a fill, on what was known 12 ms before it: book
  imbalance, order flow, returns, age of the price level, and the same for the sister contract.
- A setting passes when both its net PnL and the net value of its fills after 60 s are positive, each with a
  one-sided 98.75% bound above zero over resampled days. The second test removes gains that come from holding a
  position in a market that happened to rise.

Reproduce with `python -m scripts.fill_edge_study --market BTCUSDC --workers 2`. The settings are in
`configs/research/fill_edge.yml`. It needs `pip install -e .[research]`.

## The four main tests
| Test | Fills a day | Traded a day | Net PnL a day (lower bound) | Net 60 s value a day (lower bound) | Result |
|---|---|---|---|---|---|
| BTCUSDC, back, fee 0 | 424 | 0.11M USD | -2.3 USD (-20.3) | -4.5 USD (-13.4) | failed |
| BTCUSDT, back, rebate 0.5 | 1,704 | 0.44M | +23.9 (-1.5) | +13.2 (-6.3) | failed |
| BTCUSDC, front, fee 0 | 3,223 | 0.78M | +14.4 (-5.2) | +10.1 (-2.5) | failed |
| BTCUSDT, front, fee 0 | 246,362 | 54.8M | +1,566 (+1,406) | +1,526 (+1,366) | **passed** |

Without the filter, all four markets lose 0.8 to 1.3 bps per fill at the back, on every one of the 30 days.

## Why the front of the queue is out of reach
- 76% of what the winning quoter trades comes from price levels that were already there for more than 25 ms. Others
  were first. Only 22% comes from levels it could have joined within 25 ms.
- On new levels it still arrives late. On the validation days, 66% of the new BTCUSDT levels were gone after 12 ms, and
  the size ahead on the others was 1.8 times the usual size at the best price.
- Changing the price or raising the size of an order sends it to the back. The simulator puts every order, and
  every refill, at the front.

## Why the prediction is not enough
The market does give a warning before a bad fill, and it fades within milliseconds.

![Value of the prediction by latency](fill_edge_2026-12_latency.png)

- Out of sample R² is 4.7% with no latency, 3.3% at 2 ms and 1.2% at 12 ms.
- With 1 ms instead of 12, on 15 of the test days, the filtered BTCUSDC fills from the back are worth +0.38 bps
  [0.15, 0.56] before fees. That is 16 USD a day, and the PnL bound stays below zero (-23 USD).
- Wider quotes do not help. At 2 bps from the mid, an unfiltered fill costs 1.3 bps, as in the first backtest.

## Why the rebate is not enough
- Every user pays a maker fee of 0 on USDC contracts since
  [2025-03-05](https://www.binance.com/en/support/announcement/detail/3a0923904f674648b3282d00f55ba65d), now
  [until further notice](https://www.binance.com/en/support/announcement/03180947641b414ebcb9a6c407fe80e2). The middle
  column of the first table is therefore the current case.
- [Rebates](https://www.binance.com/en/fee/umMaker) go from 0.1 to 0.5 bps and ask for 0.05% to 1.5% of the weekly
  maker volume of all USD-M futures, or of a group of them. The filtered quoter at the back trades less than 0.5M USD a day
  with BTC, when BTCUSDT alone trades more than 12,000M. Raising the volume means dropping the filter that made the
  fills better.

## In the strategy of this repository
The filter was added to the real strategy and its L1 engine for 20 hours of ten test days, at a fee of 0.

| Setting | Fills | Net PnL (USD) | Per notional (bps) | Markout 1 s (bps) |
|---|---|---|---|---|
| Spread 0.45 bps | 3,040 | -26.1 | -0.54 | -0.81 |
| Spread 0.45 bps, filter | 94 | -2.1 | -1.21 | -0.87 |
| Spread 4 bps (default) | 774 | +22.3 | +1.71 | -0.90 |
| Spread 4 bps, filter | 221 | -3.7 | -0.89 | -0.82 |

It loses less because it trades less. No difference per fill is visible, but 20 hours are too few to measure one, and
the strategy decides every 120 ms while most of the good moments are shorter. The gain of the default spread comes with
a negative markout at 1, 5 and 30 s: it is the position that gained, not the quotes.

## Is it still true today?
Quotes stop on 2024-03-30, trades do not.

**All makers together**, value of a maker's fill after 30 s before fees, one day in five:

| bps | 2024 H1 | 2024 H2 | 2025 H1 | 2025 H2 | 2026 H1 | 2026 H2 |
|---|---|---|---|---|---|---|
| BTCUSDT | -0.51 | -0.70 | -0.62 | -0.61 | -0.70 | -0.79 |
| BTCUSDC | -0.95 | -1.06 | -0.82 | -0.65 | -0.66 | -0.73 |
| ETHUSDC | -1.09 | -1.16 | -0.83 | -0.73 | -0.70 | -0.71 |
| SOLUSDC | -1.24 | -1.14 | -0.97 | -0.73 | -0.69 | -0.71 |

The loss per fill is still larger than the best rebate.

**A filter that sees only trades.** Orders rest at a distance from the price of the USDT contract and count as filled only
when a trade goes through them, so the queue plays no role. Distance and filter are chosen on each half-year for the
next one. From 2025-03-06 to 2026-12-23, at a fee of 0:

| Contract | Fills a day | Value after 60 s (bps) | Result |
|---|---|---|---|
| SOLUSDC | 69 | -1.66 [-6.81, 6.42] | failed |
| ETHUSDC | 553 | -0.20 [-1.22, 0.80] | failed |
| BTCUSDC | 246 | -0.04 [-3.34, 2.61] | failed |

SOL's price step went from 0.001 to 0.01 USD on 2024-10-14. The first version of this table missed it and gave SOLUSDC
-1.97 bps [-5.16, 2.93].

This does not refute the SOLUSDC result of March 2024. The strategy differs, the filter is weaker without quotes, and
the interval still contains +1.25. It only gives no support to it.

## The SOLUSDC lead
- At a fee of 0 it passes with 0 to 25% of the size ahead. At the back, the 60 s value passes (25 USD a day, bound +13) and
  the PnL does not (46 USD a day, bound -4).
- An independent check found the same numbers. Filling only the size that really traded through gives 1.13 bps, not 1.25.
  The gain is uneven: 11 USD a day in the first half of the test, 39 in the second.
- It is one of 88 combinations of market, fee and place that were looked at.
- What would settle it is a few weeks of recorded live quotes of SOLUSDC and SOLUSDT, then the same frozen model. The
  recording started on 2026-12-25, with its rule in [solusdc_live_test.md](solusdc_live_test.md). The market has changed:
  one price step is now 1.6 bps, against less than 0.1 in March 2024.

## Limits
- The simulator flatters the quoter on three points: latency is constant, its orders move nobody, and it is filled
  in full when a smaller trade goes through. It is strict on one: it assumes that cancelled orders were behind it.
  Spreading cancels evenly changes little.
- The archive has no quotes on 2024-02-28 from 17:32 to 18:15 and on 2024-03-08 from 15:34 to 15:55 and from 16:03 to
  17:09 (UTC). Both days are kept. Dropping them would make the second main test pass, but their losses came in the
  hours before, with live quotes. Without only the fills that touch a gap, the test still fails (+14.4 USD, bound -3.9).
- Seven of the 30 test days had been seen in the table of all makers, which uses no prediction and no setting. Five were
  also test days of the M5 study, from which the idea and a part of the features come.
- `aggTrades` carry the time of their first fill, so a fifth of the volume appears about 20 ms early. This study uses
  the `trades` files.
