# BTC five-minute cancellation study

**Predicting the quality of a potential fill improved the replay more than predicting the next midpoint.** Every regression policy still lost money. A separate rule that only quoted inside the visible spread looked profitable with immediate fill eligibility. Its result depended heavily on the first 100 ms of order life.

![Forecast comparison](results.png)

## How the test was split

All dates are August 2026 UTC. August 12–13 supplied Chainlink data for volatility fitting. August 14–17 supplied the Polymarket training data. August 18 selected each cutoff by highest settlement P&L per filled share while retaining at least 60% of baseline volume that day. August 19–21 supplied 826 test rounds, with 38 scheduled rounds missing usable inputs on August 19. No test outcomes entered the fits or thresholds. These dates had appeared in previous research. The reduced feature sets and inside-spread diagnostics were examined after initial results, so they need a fresh forward test.

The [PMData archive](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) supplied order book, trades and Chainlink data. [Saved Polymarket outcomes](../transitions/markets.csv) supplied payouts. The main sample used [Chainlink's BTC/USD 60-second TWAP](https://polymarket.com/event/btc-updown-5m-1787258700). The additional August 12–13 order books used a 30-second TWAP. That check uses a price-only rule and is reported separately.

## 1. BTC volatility

Using one-second Chainlink log returns in basis points, compute the square root of the sum of squared changes over 30 seconds. Missing seconds carry forward the last price. The [absolute-return autocorrelation](autocorrelation.csv) was 0.203 at 30 seconds, compared with 0.006 for signed returns. Adjacent 30-second windows formed [five groups](clustering.csv) by trailing volatility with cutoffs frozen on August 12–13. Mean subsequent volatility increased from 0.69 to 4.09 bp. The quietest band has 312 observations and the busiest has 6,086. The earlier cutoffs yield uneven test counts. Some of the difference reflects [day-to-day conditions](volatility_daily.csv).

| Estimate of next 30s volatility | Test RMSE in bp |
|---|---:|
| Constant variance | 3.47 |
| Trailing 10 seconds | 2.65 |
| Trailing 60 seconds | 2.21 |
| Trailing 900 seconds | 2.31 |
| Exponential average, 30s half-life | 2.11 |
| Linear variance regression | 2.03 |

The [regression](variance_fit.csv) fits the next 30-second mean squared return to those four trailing variance estimates and an intercept. [Forecast errors](variance.csv) use 8,638 non-overlapping future windows. Volatility diagnostics use observation time. Actual decision inputs use recorded receipt time. The median spot reporting delay was 1.31 seconds, which limits the usefulness of this particular feed for a one-second forecast.

## 2. Midpoint regressions

Forecast the exchange midpoint at the horizon minus the last locally available midpoint, in cents. The response includes any existing delay in the local book. A decision grid of 250 ms creates overlapping targets. Comparisons use the same fresh, two-sided observations with a received opening reference and recent BTC data. The one-second comparison has 752,578 observations, including 440,036 non-flat moves. Flat moves are included in RMSE. Directional accuracy alone ignores move size and trading costs.

| One-second forecast | Direction correct on moves | RMSE in cents |
|---|---:|---:|
| Zero change reference | — | 3.307 |
| Raw BTC-derived probability | 55.6% | 3.307 |
| BTC probability minus midpoint | 49.6% | 3.307 |
| Book and time | 61.4% | 3.268 |
| Book, time and BTC probability gap | 61.1% | 3.268 |
| Full ordinary least squares | 60.5% | 3.274 |
| Full Ridge | 60.5% | 3.274 |

The probability feature uses a normal CDF for the log gap between the latest BTC price and the required remaining average. Within the final minute, subtract already observed prices from the required TWAP total. Scale the variance by the sum of squared weights of the remaining one-second shocks, including the pre-averaging period. This approximates an arithmetic average with a log-price model and holds forecast variance fixed over the remaining horizon. It is an approximation of the model described in conversation. The precise inputs of the external strategy are unknown.

The book features include spread, first-level and five-level size imbalance, microprice adjustment, 100-share depth adjustment, snapshot order flow imbalance, one-second signed trade imbalance, recent midpoint changes, trailing midpoint volatility, time and price state. The full model adds the BTC gap, its change, one- and five-second BTC returns, short volatility estimates, their ratio, feed age and final-minute interaction. Ridge uses standardized inputs and a 0.001 penalty on mean squared error. Missing short lags use zero. Signals are inactive with a missing reference or stale BTC feed. See [five horizons and ablations](forecast.csv), [coefficients](coefficients.csv), [daily scores](forecast_daily.csv) and [cutoff selection](validation.csv).

## 3. Simulated cancellations and blocked posts

The 2¢ target spread, depth-adjusted midpoint, inventory adjustment of 0.15¢ per share, five-share orders, 25-share position cap, 250 ms checks and settlement treatment stayed fixed. Baseline settlement P&L matches the stored prior depth2 replay in every test round under all three settings. Main results assume 50 ms per command with old orders exposed during the delay. The engine preserves unchanged orders. Current tick sizes and post-only checks apply.

For a forecast upward move of more than 0.5¢, the main one-second filter withdraws an exposed ask or avoids posting it. A downward forecast affects the bid symmetrically. The fill model instead learns the signed difference between execution price and midpoint one second **after a baseline fill**, weighted by shares. A buy benefits from a rise, a sale from a fall. Its inputs come from the last decision that could have affected that fill, including limit distance and direction. Training used 82,543 simulated prints. The full filter refuses a side below a predicted −1.5¢ markout. The threshold tolerates some unfavorable predictions because of the volume constraint. It is not a profitability threshold.

| Policy, 50 ms and displayed queue | Shares retained | P&L per share | Settlement P&L |
|---|---:|---:|---:|
| Original quoting | 100% | −1.082¢ | −$4,787 |
| Probability gap alone | 100% | −1.082¢ | −$4,787 |
| One-second book regression | 76.6% | −0.983¢ | −$3,331 |
| One-second book plus probability gap | 76.5% | −0.982¢ | −$3,321 |
| Full one-second Ridge | 74.1% | −0.968¢ | −$3,173 |
| Fill model, cancel existing orders only | 78.0% | −0.801¢ | −$2,762 |
| Fill model, block new posts only | 70.0% | −0.813¢ | −$2,518 |
| Fill model, both actions | 69.8% | −0.720¢ | −$2,223 |
| Fill model excluding BTC | 64.6% | −0.651¢ | −$1,862 |
| Six-feature fill model | 60.8% | −0.622¢ | −$1,673 |

The probability-only forecasts never crossed the minimum cutoff. Adding BTC probability to book features improved P&L per share by just 0.0012¢ with an exploratory 95% interval of −0.0135¢ to +0.0163¢. The full fill filter improved by 0.362¢ over baseline, with an interval of +0.306¢ to +0.420¢. A shuffled filter for the same model lost 1.056¢ per share. Shuffling uses a nominal 1¢ edge and randomizes the rejection mask within each round, a retrospective placebo with different resulting volume.

The full fill regression predicted −0.75¢ on average against −1.13¢ realized on eligible baseline fills. That miscalibration matters. Across test dates the full filter lost 0.63¢, 0.86¢ and 0.67¢ per share. With 250 ms delay the full forecast filter lost 1.70¢ per share, worse than the baseline loss of 1.62¢. The full fill filter lost 1.44¢ there.

The six-feature regression uses side, quote distance to midpoint and same-side best, time remaining, distance of midpoint from 50¢, and trailing five-second midpoint volatility. It outperformed the full fit here, but the full fit beat this reduced version on validation. The comparison is exploratory. [Model weights](conditional_ablations.csv) · [Test calibration](conditional_summary.csv) · [All scenarios](summary.csv) · [Daily P&L](daily.csv) · [Paired comparisons](paired.csv) · [Round results](rounds.csv)

## 4. A separate finding about quote placement

Grouped by the last decision able to affect each fill, [baseline one-second markouts](baseline_fills.csv) were +0.77¢ inside the public spread, −1.05¢ at the same-side best and −1.98¢ behind it. Queue assumptions can directly favor the first group. This prompted a **post hoc** rule. Keep the usual target prices, but only permit a side if it strictly improves the same-side public best without crossing. Recheck every 250 ms. This may leave just one side or no quote.

| Earliest eligible fill after order arrival | Aug 12–13 | Aug 14–18 | Aug 19–21 |
|---|---:|---:|---:|
| Immediate | +$147 | +$276 | +$282 |
| 50 ms | +$92 | +$78 | +$89 |
| 100 ms | +$32 | −$103 | +$5 |
| 250 ms | −$8 | −$75 | −$2 |

All rows use a separate 50 ms command delay. With immediate eligibility, August 19–21 traded 31,388 shares, just 7.1% of baseline, across 737 rounds. With a 100 ms minimum age, the one-second markout fell to −0.38¢. Requiring trades through our limit at this age produced −$35. A 250 ms command delay with 100 ms eligibility produced −$85 under displayed queue assumptions. The age test removes early prints and recomputes the inventory path. It is a sensitivity check, not a claim that a venue imposes such a wait. [Stress grid](inside_stress.csv) · [Daily results](inside_daily.csv) · [Control allowing quotes at the best](position_controls.csv)

## 5. Fill frequency across ten days

The inside-spread rule uses the public midpoint and the latest available full depth snapshot. Calculate the average bid and ask prices for 100 shares on each side, then average those two prices. Add half the difference between that average and the snapshot midpoint to the current midpoint, capped at ±0.5¢. Use zero adjustment if either side lacks depth or the snapshot is older than one second. Subtract 0.15¢ per signed share of Up inventory. Target a 2¢ spread on the market tick grid. Keep each side only if it improves the visible best price without crossing. The strategy checks every 250 ms and uses no wallet or BTC prediction in this rule.

Across August 12–21, the analysis covers 2,825 usable five-minute windows. Each fill counts one execution against a simulated order. Partial fills count separately. With a 50 ms order delay and immediate fill eligibility, 19,244 orders received at least one fill. We counted 10,931 buys and 10,939 sells in Up-equivalent terms. The busiest 283 windows accounted for 44.5% of the fills.

| Fills per window | Windows | Total fills |
|---|---:|---:|
| 0 | 392 | 0 |
| 1–4 | 1,076 | 2,635 |
| 5–9 | 703 | 4,670 |
| 10–27 | 507 | 7,807 |
| 28 or more | 147 | 6,758 |

Only 85,803 of 2,745,418 valid two-sided checks (3.13%) had room for a one-tick price improvement on at least one side. Both sides could improve while retaining a positive spread in 50,200 checks (1.83%). The median count of checks with room to improve was 11 in windows with up to four fills and 74 in those with at least 28 fills. Consecutive checks can describe the same opportunity. A wide enough public spread does not guarantee a valid order or a fill.

| Minimum time resting after arrival | Active windows | Fills | Mean per window | Median | Simulated P&L |
|---|---:|---:|---:|---:|---:|
| 0 ms | 2,433 | 21,870 | 7.74 | 4 | +$705.19 |
| 100 ms | 2,175 | 14,209 | 5.03 | 3 | −$65.07 |

[Window-level fill counts](inside_fill_counts.csv) · [Distribution and opportunity counts](fill_distribution.csv) · [Execution timing by day](inside_daily.csv)

## Limits and next decision

The queue model puts recent visible top size ahead of equal-price orders, grants zero ahead to price improvements at arrival and requires trades through deeper orders or unknown queue sizes. It ignores queue cancellations. The strict variant only credits trades through the quote. The archive records aggregate trade prints and cannot determine how a new order would change the book, which orders would actually fill, or the trader's live network delays. Fee and rebate income, financing and market impact are excluded. The replay assumes immediate knowledge of our executions and atomic replacement at arrival. Paired intervals resample 24 three-hour UTC blocks 5,000 times. They exclude model search, execution uncertainty and regime changes.

The most useful next measurement is the distribution of time from accepted order to executable contra flow, with actual receipt and cancellation timing. Evaluate inside-spread participation on fresh sessions before considering live use. Risk from early fills dominates small differences among probability models.

## Reproduction

Use a writable cache with the pinned PMData archive or internet access for large downloads. Python requires NumPy, Polars, SciPy, Numba and Matplotlib. The repository includes settlement outcomes and previous baseline rows for the independent comparison. Run these commands from the BTC research folder. The inside-spread check also reproduces the fill counts and frequency table.

```sh
python3 cancellation_features.py --cache /path/to/cache
python3 cancellation_models.py --cache /path/to/cache
python3 replay_cancellation.py --cache /path/to/cache
python3 summarize_cancellation.py
python3 diagnose_cancellation.py --cache /path/to/cache
python3 check_inside_quotes.py --cache /path/to/cache
python3 plot_cancellation.py
python3 -m unittest test_cancellation test_maker_quotes test_position_risk
```
