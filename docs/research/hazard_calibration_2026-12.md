# Hazard calibration on recorded data

Status: written locally because Flywheel was unavailable. Pending sync.

## Question
Why does `run_hazard_offline` give an unusable model on real BTCUSDC data, and can a fit beat the
coefficients of `configs/paper.yml` on data it has not seen?

## Plan, written before any test (2026-12-24, 01:20 local time)
**Data.** BTCUSDC, Binance Spot, 500 ms steps, distances of 0 to 3 ticks.
- Recording A, 23:56:08 to 00:06:01 UTC, is for development: fit on 23:56:20 to 00:00:20, compare on
  00:01:00 to 00:05:00.
- Recording B, 30 minutes from about 00:20 UTC, is held out. It is evaluated once, after the estimator is chosen.

**Hypotheses.**
1. Steps without depletion enter the regression as `log(1e-9)` and drag the predicted rate towards zero.
2. The reported error is inflated: observed times are capped at 10 s, predicted times are not.
3. Time-of-day features are almost constant in a short window. They are collinear with the bias, so
   their coefficients explode and extrapolate badly.
4. Raw OFI is a quantity with large outliers, which dominate a least-squares fit.

**Controls.** The current least-squares fit, a constant rate, and the configured coefficients.

**Metrics.** Mean error on time to clear the queue with both sides capped at 10 s, and the Brier score of the
fill ratio at 1 s and 5 s. Lower is better.

**Decision rule.** An estimator is accepted only if it beats the constant rate and the configured coefficients
on the time error and on the 5 s Brier score, on recording B. Otherwise the calibration must refuse to store it.

## Results on recording A
Fit window: 2,098 samples. Development window: 2,226 samples.

| Hypothesis | Result |
|---|---|
| 1. Zeros in the logarithm | **Confirmed.** 66% of steps have no depletion. The mean rate is 0.083, the fit aims at 3.5e-7. |
| 2. Error not capped | **Confirmed.** 75,180 s uncapped, 6.16 s with both sides capped. The fit always predicts "longer than 10 s". |
| 3. Time-of-day features | **Partly.** Coefficients explode (bias -2,650, `tod_cos` +2,640), but removing them does not help least squares. |
| 4. OFI outliers | **Rejected.** Removing OFI changes nothing. |

Development window, lower is better:

| Model | Time error (s) | Brier 1 s | Brier 5 s |
|---|---|---|---|
| Current least squares | 6.164 | 0.0144 | 0.1913 |
| Constant rate | 2.703 | 0.0999 | 0.4663 |
| Configured coefficients | 2.927 | 0.3720 | 0.7391 |
| Poisson, ridge 0.001 | 3.843 | 0.0144 | 0.3045 |
| **Poisson, ridge 0.001, no time of day** | **2.466** | 0.0144 | 0.3161 |
| Poisson, ridge 0.01 | 2.613 | 0.0289 | 0.5171 |
| Poisson, ridge 0.01, no time of day | 2.469 | 0.0153 | 0.3845 |
| Poisson, ridge 0.1 | 2.503 | 0.0400 | 0.6224 |
| Poisson, ridge 0.1, no time of day | 2.471 | 0.0328 | 0.5040 |

**Choice, fixed before looking at recording B:** Poisson with ridge 0.001. Time-of-day features are left out
unless the window covers a full day, because a daily cycle cannot be measured on less.

**Negative finding.** Least squares has the best 5 s Brier score only because it predicts that nothing ever
fills. No model beats that constant "never" at 5 s. They treat depletion as a steady flow, while it comes in bursts.

## How recording B is judged, written before looking at it (2026-12-24, 00:24 UTC)
Both tests use 500 ms steps, distances of 0 to 3 ticks and the two default sizes. Each runs once.
1. **Decisive:** the command as shipped, on the whole of recording B. It fits on the first 70% and is judged on the
   last 30%.
2. **Transfer:** the fit of recording A, judged on the whole of recording B, with the constant rate of recording A.

## Result on recording B
Recorded from 00:16:30 to 00:46:27 UTC: 13,836 diffs without a gap. 61% of steps have no depletion.

| Test | Model | Time error (s) | Brier 5 s |
|---|---|---|---|
| 1. Decisive, last 30% of B | **Poisson fit** | **2.599** | **0.3725** |
| | Constant rate | 3.018 | 0.3897 |
| | Configured coefficients | 3.349 | 0.7198 |
| 2. Transfer from A, all of B | **Poisson fit** | **2.661** | **0.4089** |
| | Constant rate | 2.950 | 0.4926 |
| | Configured coefficients | 3.327 | 0.7236 |

**Decision:** accepted under the rule written before the test.

**Uncertainty, added after seeing the result.** Bootstrap over the nine one-minute blocks of test 1, gain over the
constant rate:
- Time error: 0.42 s, 95% interval 0.20 to 0.66, better in 8 of 9 minutes.
- Brier 5 s: 0.017, 95% interval -0.053 to 0.075, better in 7 of 9 minutes. This gain is **not** distinguishable from
  zero.

**Limits**
- Both recordings are from one night and one symbol. Treat the gain as exploratory.
- "Nothing ever fills" still has the best 5 s Brier score on all of B: 0.2042. The models treat depletion as a steady
  flow, while it comes in bursts. The next experiment should model the size of these bursts.
- No fit was stored in the main database.
