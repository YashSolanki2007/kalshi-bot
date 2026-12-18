# Does a volatile BTC round predict the next one?

**Yes. On Binance, 4,959 of 7,620 high-volatility rounds were followed by another high round.** That is 65.1%, versus 21.7% overall and 9.7% after other rounds. The next five minutes were quieter than the previous five in 72.6% of the high cases. These statements are compatible because a large shock can fade while volatility stays high.

![Probability of high volatility by minute](persistence.png)

## Prediction test

The [Binance public BTC/USDT archive](https://github.com/binance/binance-public-data) covers August 14 through December 14, 2026 UTC. Each daily file was verified against its SHA-256 checksum, with checks for missing one-second candles. We aligned non-overlapping windows on the five-minute clock. For each pair, the high threshold is the 80th percentile of volatility in the 288 five-minute windows **before the pair**. Both members use the same threshold. For the minute-level comparison, define high using the corresponding minute of the prior 288 rounds. The baseline can exceed 20% as the threshold adapts. After warm-up and the unavailable first return, 35,134 pairs qualify. A 95% interval from resampling UTC days 4,000 times is 62.9% to 67.1% for the 65.1% rate. Using a two-second-lagged signal gave 65.0%.

Volatility is the square root of summed squared one-second log returns in basis points. No directional forecast is implied. A separate [PMData](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) Chainlink BTC/USD study used August 12–21 and carried forward missing spot seconds. Its opening signal uses the most recent 300 seconds ending at a received observation no more than four seconds old. This yielded 407 subsequent high windows out of 613 signals (66.4%, versus 23.6% overall) on the underlying clock. Individual Polymarket books can be unavailable. The forecast comparison requires complete future prices. The trade replay requires a valid opening signal and recorded market settlement, independently of future spot availability.

[Transition rates and sensitivity to the high cutoff](persistence.csv) · [Binance pairs](binance_signals.csv) · [Chainlink pairs](chainlink_signals.csv). Minute 0 denotes the full next five-minute window. Other minute numbers are one-based. The exact signal uses completed clock windows, the observable series uses the delay described above.

## Damping

On high Binance rounds in the first 60 calendar days we estimated the median ratio between future realized volatility and prior five-minute volatility, dividing the latter by √5 for a one-minute forecast. The one-minute factors were 0.812, 0.757, 0.729, 0.700 and 0.673 in sequence. The separate factor for the whole next round was 0.807. This estimates a conditional median, not a price direction or expected variance. In the 3,910 subsequent high cases, mean absolute first-minute error fell from 3.02 to 2.81 bp. Full-round error fell from 6.62 to 5.64 bp. [Calibration and later errors](damping.csv)

## Strategy test

The price-improvement strategy uses the existing book, inventory and order rules. A high signal permits quoting only in the selected round. The stricter illustrative rule requires 0.8 times previous available volatility to exceed the same cutoff. The 0.8 value is exploratory and was not estimated prospectively on these Polymarket days. No regression or later Binance data enters the replay. Each schedule starts flat, updates quotes every 250 ms, applies a 50 ms command delay and settles any remaining inventory at the actual payout. August 13–21 contributed 2,535 eligible markets after warm-up, data gaps and feed freshness checks. The first eligible day used 30-second TWAP settlement and the rest used 60 seconds.

| Schedule | Selected rounds | Immediate eligibility | 100 ms minimum age | Strict trade-through, 100 ms |
|---|---:|---:|---:|---:|
| All, five minutes | 2,535 | +$639.69 | −$57.93 | −$100.02 |
| High, five minutes | 610 | +$243.77 | +$35.77 | +$49.43 |
| Stricter high, five minutes | 378 | +$174.75 | +$39.05 | +$51.11 |
| High, first minute | 610 | +$109.57 | +$41.55 | +$29.22 |
| High, last four minutes | 610 | +$189.19 | +$46.33 | +$58.64 |

Displayed queue estimates apply to the first two P&L columns. The stress case excludes prints during the first 100 ms after each order arrives. The strict model only counts prints through the quote. The different schedules have different inventory paths and cannot be summed. The earlier full simulation of $705.19 used 2,825 windows, including the warm-up period.

**Attribution matters.** With the 100 ms rule, 285 of 610 first-minute high rounds traded and 211 finished quoting with inventory. At cancellation arrival 60.05 seconds into each market, marking inventory to the midpoint gave −$14.24. Valuing longs at the bid and shorts at the ask gave −$19.25 before fees or slippage. Only holding the residual position to settlement yielded +$41.55. Those marks do not simulate an actual forced exit. The full-round high-only result was +0.24¢ per share, with a day-bootstrap interval of −0.31¢ to +0.80¢. On the final three days the full high-only result was −$2.52. These results do not establish reliable trading profitability.

The archive cannot recover hypothetical priority or market response. All P&L excludes fees, rebates and market impact. The 5,000 day resamples have only nine dates and do not correct for strategy selection or the prior use of this sample. The longer Binance study supplies evidence on volatility only.

[Strategy results](summary.csv) · [Daily results](daily.csv) · [Minute-one inventory marks](exit_summary.csv) · [All replays](replay.csv)

## Reproduce

From the research folder use the previous PMData cache and [inside-spread results](../cancellation/README.md), plus the daily Binance archives. The scripts can download missing feed files.

```sh
python3 study_vol_carry.py --cache /path/to/cache
python3 replay_vol_carry.py --cache /path/to/cache
python3 summarize_vol_carry.py
python3 plot_vol_carry.py
```
