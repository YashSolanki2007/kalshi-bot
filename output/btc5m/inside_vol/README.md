# When did improving the BTC five-minute book work best?

**The quietest BTC rounds offered fewer openings and worse fill quality.** Moderate volatility had the highest estimated profit per share across ten days. The most volatile group had the most fills and the most room to improve. Neither group's advantage was reliably positive when a fill required 100 ms of resting time. Matching the best quote in quiet markets increased turnover and made results worse.

![BTC volatility, opportunities and fill quality](results.png)

## What happened during each market?

We used the [existing price improvement strategy](../cancellation/README.md) on 2,825 five-minute Polymarket markets from August 12–21, 2026 UTC, including windows with no trades. Each group has 565 windows. Realized volatility is the square root of summed squared one-second BTC/USD log returns in basis points. One basis point is 0.01%. The statistic measures how much the price moved along the way, independent of net direction. These groups use the completed round and are only available in hindsight.

| Five-minute BTC volatility | Room for ≥1 side | Fills, mean / median | No fills | P&L per share | With 100 ms minimum | Total with 100 ms minimum |
|---|---:|---:|---:|---:|---:|---:|
| ≤1.82 bp | 2.52% | 7.49 / 3 | 17.7% | −0.14¢ | −1.12¢ | −$128.88 |
| 1.82–3.06 bp | 2.76% | 6.48 / 4 | 14.0% | +0.59¢ | −0.05¢ | −$5.58 |
| 3.06–4.62 bp | 2.97% | 6.90 / 5 | 12.9% | +1.38¢ | +0.35¢ | +$38.85 |
| 4.62–8.82 bp | 3.27% | 8.62 / 5 | 12.7% | +0.77¢ | +0.01¢ | +$1.14 |
| >8.82 bp | 4.24% | 9.22 / 5 | 12.0% | +1.17¢ | +0.20¢ | +$29.39 |

All columns use a 50 ms command delay. Fills, no-fill rates and the first P&L column allow immediate execution after arrival. The last two columns rerun the entire order and inventory path with an extra 100 ms eligibility restriction. The room percentage uses valid two-sided checks with a public spread greater than one tick. Adjacent checks can capture the same opening. The quote must also satisfy our price and inventory rules.

With 100 ms minimum age the middle group's estimated 95% interval was −0.53¢ to +1.30¢ per share and the busiest group's was −0.46¢ to +1.09¢. The quietest group's interval was −2.11¢ to −0.43¢. Regrouping within each UTC day preserved the poor performance of the quietest group. The highest group then had the best average, +0.29¢, compared with +0.09¢ for the middle group. Restricting the period to August 14–21 also put the highest group ahead. Only six of the 826 final three-day rounds were in the quietest full-sample group. Market conditions and calendar dates overlap heavily.

[Full window statistics](round_summary.csv) · [Per-round data](windows.csv) · [Intervals and execution sensitivities](realized_intervals.csv) · [Daily breakdown](daily.csv)

## What could we have known while quoting?

Every 250 ms, calculate BTC volatility over the trailing 60 seconds ending at the latest received Chainlink observation. A missing second carries the last price. Use the original strategy if the last observation is more than four seconds old or history is insufficient. Thresholds came from the 20th, 40th, 60th and 80th percentiles of trailing 60-second volatility at round opens from August 12–18. The quiet cutoff was 0.810 bp. The highest band began at 1.877 bp. These thresholds use a different horizon from the five-minute table.

When the Up midpoint was 20–80¢, the lowest and highest trailing bands had room to improve one side on 1.92% and 3.66% of valid checks respectively. Across all prices the corresponding figures were 2.56% and 3.73%. The [book diagnostics](trailing_spread.csv) use band zero for missing signals.

| Quoting policy | Fills per round at 100 ms | Ten days, immediate | Ten days, 100 ms | Aug 19–21, 100 ms |
|---|---:|---:|---:|---:|
| Original, improve only | 5.03 | +$705.19 | −$65.07 | +$5.27 |
| Skip quiet checks | 3.66 | +$696.10 | +$106.93 | +$3.30 |
| Allow matching the best price at quiet checks | 13.43 | −$537.45 | −$1,569.46 | −$53.95 |
| Only quote in the highest band | 2.32 | +$269.67 | −$5.05 | +$32.20 |
| Skip the quietest 40% relative to recent activity | 3.19 | +$463.41 | −$19.55 | −$19.71 |

Skipping cancels both sides subject to latency and leaves any open inventory in place. Joining permits the unchanged target quote to equal the best price during quiet periods. It never steps behind the best. The relative filter re-estimates the 40th percentile at each market open using up to six hours of preceding one-minute samples, after at least one hour of history.

The fixed cutoff improved the ten-day 100 ms estimate by $172.00. On August 19–21 it affected only about 3% of valid checks and changed P&L by −$1.98, with a paired interval of −$4.99 to +$0.45. Under trade-through fills the ten-day difference was +$181.14 but the final three days gained only $1.07. The evidence favors retaining the price-improvement requirement. A fresh sample with quiet periods is needed to decide whether pausing both sides adds value.

[All policy comparisons](policy_summary.csv) · [Daily P&L](policy_daily.csv) · [Individual simulations](policy_rounds.csv) · [Spread checks by round](spread_checks.csv)

## Limits and reproduction

The [PMData archive](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) supplies the BTC feed, aggregate trades and order book. The first two dates used 30-second TWAP settlement, the remaining dates used 60 seconds. P&L includes actual settlement payouts on residual simulated inventory. Queue priority, market reaction and real latency remain uncertain. The displayed-queue model places existing visible size ahead on an equal quote and the strict model requires a trade beyond our price. Results exclude fees, rebates and market impact. The extra 100 ms restriction is a sensitivity test. The intervals resample UTC six-hour blocks 5,000 times. They omit model-selection uncertainty. The final three days were previously studied, so this is exploratory.

From the project folder, use the [prior replay files](../cancellation/README.md) and the same prepared data cache.

```sh
python3 analyze_inside_vol.py --cache /path/to/cache
python3 replay_inside_vol.py --cache /path/to/cache
python3 summarize_inside_vol.py
python3 plot_inside_vol.py
python3 -m unittest test_inside_vol test_cancellation test_maker_quotes test_position_risk
```
