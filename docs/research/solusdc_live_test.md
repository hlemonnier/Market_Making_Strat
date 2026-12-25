# Is the SOLUSDC lead real? A test on quotes recorded live

Written on 2026-12-25, before the first day that counts. The quotes of 26 December to 24 January did not exist yet.

## Question
In March 2024 the filtered quoter of `fill_edge_2026-12.md` earned 1.25 bps per fill on SOLUSDC from the back of the
queue, at a maker fee of 0. That was 25 USD a day, on one of 88 combinations, with a PnL that missed the rule. Binance
has published no quotes since. Does it still work?

## What has changed since March 2024
| SOLUSDC | March 2024 | 25 December 2026, 10:00 UTC |
|---|---|---|
| Price step | 0.001 USD (0.05 to 0.1 bps) | 0.01 USD (1.6 bps) |
| Usual spread | 0.3 to 1.1 bps | 1.6 bps, one step |
| Usual size at the best price | 500 to 800 USD | 12,000 USD |

Binance [multiplied the step by ten](https://www.binance.com/en/support/announcement/8bfe2e9b86734cd08f3cbcdb82b79f51)
on 2024-10-14, and SOL is cheaper. The queue is much longer and a fill at the best price now captures more spread. The
2024 model was not trained on such a market, so a second test fits the same recipe on the new one.

## Data
- `scripts/record_quotes_modal.py` records every best quote and trade of SOLUSDC and SOLUSDT, on Modal in Europe, until
  2027-01-25 00:05 UTC. It uses the exchange's timestamps, so the distance to the exchange does not matter. It reads
  public data and sends no order.
- The 30 days from 2026-12-26 to 2027-01-24 count. 25 December served to try the recorder and the code.
- A time when no run was connected, or without any message for 10 s, is a hole. Nothing is quoted in a hole nor for a
  minute after. A day with more than 2 hours of holes is left out of both tests.
- Trades of a kind other than `MARKET` are ignored: they do not trade against the visible queue.

## The two tests
Everything else is as in the 2024 study: 2 SOL per order, at most 10 orders in position, 12 ms of latency, the back of the
queue, a maker fee of 0.

1. **2024 model.** The model and the setting of March 2024, unchanged (`configs/research/solusdc_2024_model.json`, start at
   0.3 bps, reduce only down to 0.2), on all 30 days.
2. **Refitted.** The same ridge is fitted on days 1 to 10. Days 11 to 15 choose the start among 0, 0.1, 0.2, 0.3 and 0.5 bps
   and the reduce-only margin among 0.1 and 0.4, by the largest 60 s value per day. The model is fitted again on days 1
   to 15 and runs once on days 16 to 30.

## Rule
Two daily results are judged at a fee of 0: the value of the fills after 60 s, and the PnL with the last position at mid.
Each bound is a one-sided 97.5% bound of the daily mean from a t-test, because there are two tests.

| Answer | Condition |
|---|---|
| Confirmed | Both bounds are above zero |
| Open | The bound of the 60 s value is above zero, the PnL is positive but its bound is not |
| Rejected | Anything else, or fewer than 10 fills a day |

With the results of March 2024, 30 days would pass on the 60 s value (t = 4.2) and about one time in two on the PnL
(t = 2.1). "Open" would therefore justify more weeks of recording, not money.

The tests run once, after the last day, with `python -m scripts.solusdc_live_test`. Until then the recording is checked for
holes only. The quoters that never stop, at the back and at the front, are printed for comparison and prove nothing.

## Limits known in advance
- The simulator is the one of the study. Its orders move nobody, and it fills them in full when a smaller trade goes
  through their price.
- The period holds the end-of-year holidays and one month of one market.
