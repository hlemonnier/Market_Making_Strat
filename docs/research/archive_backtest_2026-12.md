# Backtest on real quotes and trades

## Question
Does the strategy make money on real BTCUSDC data, and do the corrections of December 2026 help?

## Answer
No, it does not make money. The corrections and the signals reduce the loss, mostly because the strategy trades
less. On 48 held-out hours the new default lost 93 USD, against 1,221 USD before.

## Data and method
- BTCUSDC on Binance USD-M futures, best quotes and trades, from the public archive. The archive has no Spot
  quotes, so this is the closest market that can be replayed. Its tick is 0.1, against 0.01 on Spot.
- Development: eight hours over 2024-02-06, 02-20, 03-05 (a crash) and 03-12. Every setting was chosen there.
- Held out: all 48 hours of 2024-03-19 and 2024-03-26.
- L1 engine with `queue_model: trades`: an order fills when recorded trades reach its place in the queue, or
  when the market trades through its price. Latency is 12 ms, the maker fee 0.2 bps.
- Each hour starts without a position. PnL is marked at mid. Intervals are 95% bootstraps over 10-minute blocks.
- Latency has a random part. The development table uses seed 0, the default of the script; seeds 1 and 2 move
  each PnL by about 3 USD at most. The held-out days ran without a fixed seed.
- A markout is the move of the mid after a fill, in bps of the price, minus the fee. Averages weight by notional.

Reproduce an hour with:
`python -m scripts.backtest_archive --day 2024-03-12 --start 13 --hours 1`

## Results on the development hours

| Strategy | Fills | Net PnL (USD) | Net PnL per notional (bps) | Markout 1 s (bps) |
|---|---|---|---|---|
| Before | 5,703 | -126.6 [-178.6, -79.5] | -1.68 | -1.23 |
| Corrected, same spread of 0.45 bps | 4,839 | -95.7 [-119.1, -73.6] | -1.32 | -1.20 |
| Corrected, spread of 4 bps (new default) | 291 | +34.0 [-8.3, 84.4] | +7.24 | -1.04 |

- **A fill costs about 1.1 bps after one second at every spread tested**, from 0.45 to 5 bps. The market fills a
  quote when it moves through it, and the average overshoot does not depend on the distance. A wider spread
  therefore loses less mainly because it trades less.
- The gain of the 4 bps spread comes from one hour, the crash of 2024-03-05 (+32 USD). It is not evidence of an edge.
- The signals predict the mid, but the fills that hurt happen in jumps. In a simple fill model they recover
  0.15 bps per fill at most.

Tried on development data without a gain worth keeping: quoting every 30 ms instead of 120, a wider drift gate,
a toxicity limit of -0.5 bps, signals twice as strong.

## Signals
Forward move of the mid against signals known 12 ms earlier, on the four development days, 715,000 decisions
per day. R² is out of sample: fitted on three days, scored on the fourth. 51 signals and 5 horizons were tried.

| Signals | R² at 1 s | R² at 5 s | Coefficients at 5 s (bps per unit) |
|---|---|---|---|
| Imbalance and OFI (used) | 3.8% | 2.8% | 0.74 and 0.19 |
| The same with the BTCUSDT lead (not used) | 6.8% | 4.0% | needs a second live feed |

- The previous coefficients had the right sign but were 16 to 67 times too small.
- BTCUSDT leads BTCUSDC and nearly doubles the R². In a simple fill model it did not improve the result of a
  fill (-1.58 bps for both sets), so it does not justify a second feed yet.
- Own returns older than 2 s, trade flow and longer OFI windows add nothing.

## How the held-out days are judged, written before opening them (2026-12-24)
Four strategies run once on all 48 hours: before, new default, corrected with the old spread, and the last one
without signals. Comparisons use the PnL difference in the same 10-minute blocks.
1. **Corrections and signals** are accepted if, at the old spread, they beat the previous strategy: interval above
   zero, and better PnL per notional.
2. **Signals** are accepted if removing them is worse by the same two tests.
3. **The new default** is accepted if it beats the previous strategy with an interval above zero.
4. **"Profitable"** may be written only if the PnL interval of the new default is above zero and its one-second
   markout is positive.

What fails is reverted or reported as failed.

## Results on the held-out days
Run once on 2026-12-24, with the code and the settings frozen beforehand.

| Strategy | Fills | Notional | Net PnL (USD) | Per notional (bps) | Markout 1 s (bps) | Largest position (BTC) |
|---|---|---|---|---|---|---|
| 1. Before | 55,906 | 8.71M | -1,220.6 [-1,339.1, -1,099.6] | -1.40 | -1.23 | 0.041 |
| 2. New default, 4 bps | 2,371 | 0.41M | -92.7 [-179.6, -1.6] | -2.27 | -1.20 | 0.038 |
| 3. Corrected, spread of 0.45 bps | 43,951 | 7.36M | -981.1 [-1,047.4, -915.0] | -1.33 | -1.22 | 0.013 |
| 4. Same as 3 without signals | 51,144 | 8.55M | -1,164.8 [-1,235.5, -1,096.3] | -1.36 | -1.25 | 0.014 |

| Rule | PnL difference (USD) | Per notional (bps) | Verdict |
|---|---|---|---|
| Corrections and signals (3 against 1) | +239.5 [146.0, 326.6] | -1.33 against -1.40 | accepted |
| Signals (3 against 4) | +183.7 [152.8, 214.8] | -1.33 against -1.36 | accepted |
| New default (2 against 1) | +1,127.9 [990.0, 1,269.2] | -2.27 against -1.40, not part of the rule | accepted |
| "Profitable" (2 alone) | -92.7 [-179.6, -1.6] | markout -1.20 | **failed** |

- About four fifths of the gain of 3 over 1 comes from trading 15% less. The rest is a better result per fill.
- The signals improve the result per notional on 2024-03-19 (-1.37 against -1.47) and not on 2024-03-26 (-1.25
  against -1.18). Their effect on a fill is small.
- The new default loses more per notional than before. It loses less in total because it trades 21 times less.
- The gain of the development hours did not come back: it was the crash hour.
- With the corrected inventory term the largest position is three times smaller at the same spread.

These two days are now used. A later change needs other days for its test.

## What this leaves open
The loss is the 1.2 bps that a fill costs within one second. Settings do not remove it. What could: a maker
rebate, a shorter latency than 12 ms, or a model that sees the jumps coming. None was tested here.
`fill_edge_2026-12.md` tests the three.
The result is for early-2024 futures data and an L1 fill model, not for Spot.
