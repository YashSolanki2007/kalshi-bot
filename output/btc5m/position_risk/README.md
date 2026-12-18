# BTC five-minute inventory decisions

A position's entry price records the cost of the remaining shares. Its current risk depends on what those shares could be sold for now, the possible future payouts, and the size of the position. A losing mark can recover. A fill by a selected wallet can represent an exit, a hedge, or a new position.

## Results at 50 ms with displayed queue

| Inventory adjustment and pause condition | Simulated P&L | P&L per share | Average absolute shares held |
|---|---:|---:|---:|
| Every 250 ms, no extra pause | −$9,375 | −1.072¢ | 3.46 |
| Every 5 s, no extra pause | −$8,881 | −1.047¢ | 4.34 |
| Every 5 s, maker flow opposes us | −$8,843 | −1.045¢ | 4.32 |
| Every 5 s, maker VWAP worse than our basis | −$8,821 | −1.043¢ | 4.31 |
| Every 5 s, losing position | −$8,727 | −1.036¢ | 4.26 |
| Every 5 s, size alone | −$8,674 | −1.032¢ | 4.24 |
| No adjustment, size alone | −$7,085 | −1.080¢ | 9.09 |

All pauses require at least ten shares. The five-second size rule reduced losses by $701 versus the original baseline (paired 95% interval $418 to $984). This improvement persisted at 250 ms latency ($662) and under trade-through fills ($577). It also increased average inventory, and its worst 5% of rounds averaged −$16.28 versus −$16.01. Removing the adjustment altogether with the same size rule traded just 656,254 shares versus 840,484 with the five-second rule. Total losses were smaller, but average exposure more than doubled and each share lost more.

The added value of conditioning a pause on maker flow versus no pause was $38 with a paired interval from −$14 to +$89. Pausing by size alone beat waiting for flow disagreement by $169. None of these strategies was profitable.

## Design

This extends the [previous replay](../maker_quotes/README.md) using the same 2,115 BTC rounds from August 14–21, 2026 UTC, [PMData archive](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) and [frozen wallet selections](../maker_quotes/selection.csv). It is exploratory research on reused data. All 6,345 baseline round results were checked against the prior replay.

- Keep the 2¢ target width, depth-adjusted fair value, 5-share order size, 25-share maximum net position and 250 ms quote updates. Use Up-equivalent prices for both directions. The main replay assumes 50 ms latency and displayed queue ahead. Sensitivities use 250 ms or require a trade through the order. Settle at the actual outcome. No rebates, fees, market impact or live orders.
- The baseline moves the quote center 0.15¢ against each net share every 250 ms. Periodic variants resample the inventory adjustment every five seconds, dropping it immediately at the next quote decision on flattening or reversal. The market price input still updates every 250 ms. No-skew variants remove the inventory adjustment entirely.
- Track average entry by weighting additions by shares, retaining basis on partial reductions, resetting on exit and assigning the new execution price to any reversed remainder.
- At five-second checks with at least ten net shares, a pause cancels the side that adds risk, subject to latency. It ends on the next check unless renewed, or earlier if exposure falls below ten. Long Up pauses the bid. Short Up pauses the ask. The size rule always pauses in this situation. Underwater requires the midpoint to be worse than our basis. The volatile rule requires at least 5¢ realized movement, the square root of summed squared midpoint changes in ten seconds, with 36 of 40 changes observed.
- Against requires at least 70% of selected makers' observed passive share volume opposite our exposure over 30 seconds, with at least 10 shares in total. Aligned uses 70% in our direction. Both requires against and underwater. Recent uses ten seconds. Exit also improves our reducing quote by one tick where possible. Price compares their pooled 30-second execution VWAP to our basis and pauses on an adverse gap of at least 1¢. These are fills visible at block time plus one second. Total holdings, quotes and hedge trades remain unknown. A large wallet can dominate this calculation.
- The [paired comparisons](paired.csv) use 5,000 resamples of 30 paired UTC six-hour blocks. Positive differences mean higher P&L. Intervals exclude fill-model uncertainty and multiple-testing corrections. The [summary](summary.csv) includes average absolute inventory, average peak, absolute position left to settle and the mean P&L of the worst 5% of rounds. P&L is in simulated dollars.

## What happened to losing positions?

[First losing observations](first_loss.csv) use the baseline and one observation per qualifying round with a fresh book and at least ten shares. Hold the observed position fixed for this diagnostic. Compare the midpoint five seconds later or the resolution payout with the original average cost, regardless of subsequent simulated orders. These are hypothetical marks, not executable exit prices.

Of 1,600 qualifying rounds, 1,595 had a valid subsequent five-second midpoint. In 290 cases (18.2%) the mark crossed back into profit. At resolution, 620 of the 1,600 positions (38.8%) would have been profitable. On average the five-second move helped by 0.18¢ per share, while the move to settlement hurt by 0.80¢ relative to the current midpoint.

The five-second recovery rate was 24.4% in quieter conditions (201 observations) and 16.8% in faster conditions (1,199). Some early observations lack volatility history. The initial gap to cost, time left and market state differ between these groups. This comparison cannot establish a causal effect of volatility. The [full breakdown](outlook.csv) includes repeated checks and should not be treated as independent trades.

## Reproduction

Use the prior replay's prepared cache and its saved rankings and round results. From the project root, run the following with NumPy, Polars, Numba and SciPy available.

```sh
python3 study_position_risk.py --cache /path/to/pmdata-cache
python3 summarize_position_risk.py
python3 -m unittest test_position_risk test_maker_quotes
```
