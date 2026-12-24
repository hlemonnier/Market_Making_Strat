# Backtest on real quotes and trades

## Question
Does the strategy make money on real BTCUSDC data, and do the corrections of December 2026 help?

## Data and method
- BTCUSDC on Binance USD-M futures, best quotes and trades, from the public archive. The archive has no Spot
  quotes, so this is the closest market that can be replayed. Its tick is 0.1, against 0.01 on Spot.
- Development: eight hours over 2024-02-06, 02-20, 03-05 (a crash) and 03-12. Every setting was chosen there.
- Held out: all 48 hours of 2024-03-19 and 2024-03-26.
- L1 engine with `queue_model: trades`: an order fills when recorded trades reach its place in the queue, or
  when the market trades through its price. Latency is 12 ms, the maker fee 0.2 bps.
- Each hour starts without a position. PnL is marked at mid. Intervals are 95% bootstraps over 10-minute blocks.
- A markout is the move of the mid after a fill, in bps of the price, minus the fee. Averages weight by notional.

Reproduce an hour with:
`python -m scripts.backtest_archive --day 2024-03-12 --start 13 --hours 1`

## Results on the development hours

| Strategy | Fills | Net PnL (USD) | Net PnL per notional (bps) | Markout 1 s (bps) |
|---|---|---|---|---|
| Before | 5,845 | -127.5 [-178.5, -79.4] | -1.65 | -1.25 |
| Corrected, same spread of 0.45 bps | 4,950 | -98.9 [-123.3, -76.5] | -1.33 | -1.19 |
| Corrected, spread of 4 bps (new default) | 297 | +41.7 [-5.4, 102.4] | +8.65 | -1.06 |

- **A fill costs about 1.1 bps after one second at every spread tested**, from 0.45 to 5 bps. The market fills a
  quote when it moves through it, and the average overshoot does not depend on the distance. A wider spread
  therefore loses less mainly because it trades less.
- The gain of the 4 bps spread comes from one hour, the crash of 2024-03-05. It is not evidence of an edge.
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
