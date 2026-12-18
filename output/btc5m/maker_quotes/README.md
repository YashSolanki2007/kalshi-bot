# Can selected BTC five-minute makers improve our quotes?

**Use the makers as execution benchmarks.** The five selected wallets averaged +1.36¢ per share from execution price to the midpoint five seconds later. The other eligible makers averaged −0.09¢ in those same rounds. The selected makers' delayed fill prices slightly worsened our five-second forecasts. Tightening quotes attracted enough additional losing volume to outweigh the improvement per share.

![Spread measurements and queue sensitivity](maker_quotes.png)

This is a historical replay of 2,115 Polymarket BTC Up/Down rounds from August 14–21, 2026 UTC, using [PMData](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) and [resolved outcomes](../transitions/markets.csv). The first 151 scheduled rounds supplied history and a one-round gap. Another 38 lacked complete inputs on August 19. The sample overlaps earlier research in this workspace. Each test decision uses prior data, but a fresh period is needed to confirm the design.

## What we could observe

The [public market feed](https://docs.polymarket.com/market-data/realtime-data) shows aggregate price levels. A passive fill identifies one executed price once the wallet becomes observable. The maker's other quotes, cancellations, inventory, hedges and motive remain unknown.

| Elapsed time | Usable two-sided book | Public spread | With mid 20–80¢ | Public spread at selected fills | Opposite-fill pairs |
|---|---:|---:|---:|---:|---:|
| 0–30 s | 99.7% | 1.07¢ | 1.07¢ | 1.10¢ | 39 |
| 120–150 s | 97.8% | 1.04¢ | 1.06¢ | 1.18¢ | 37 |
| 240–270 s | 42.5% | 1.18¢ | 1.66¢ | 1.74¢ | 46 |
| 270–300 s | 11.6% | 1.53¢ | 3.09¢ | 2.55¢ | 5 |

The last row describes the minority of times when both sides still had fresh, valid quotes. The mean rose, although 85.7% of those observations were still at most 1¢ wide. Missing or one-sided markets never count as zero spread. A few unusually wide books move the mean.

The most frequent leader was `0x0ca4e9d27ff826a109ecbf74754fb66b93f277a6`, first in 12 of 44 selections and in the top five 28 times. Across its selected windows the public spread averaged 1.25¢ at 465 early fills and 2.31¢ at 26 final-bin fills. Just six pairs met the same-wallet test across those windows. Across all top-five wallets we saw 68,841 grouped executions and 334 pairs. Treat the maker spread curve as an estimate driven mostly by the public market.

[Wallets and selection windows](selection.csv) · [All 53 wallet profiles](per_wallet.csv) · [Group curves](wallet_curves.csv) · [Book by time and state](spread_profile.csv) · [Subsequent wallet performance](wallet_performance.csv)

## How each test worked

- **Identification.** The [matching code](../../../analyze_btc5m_wallets.py) reconciles passive legs to on-chain exchange summaries. The archive lacks a transaction hash on the public tape. Market, token, side, rounded price and quantity had to match uniquely in both directions within a 0–5 second block lag. This covered 2,469,711 of 3,755,707 prints. The [daily medians](coverage.csv) were 2.28–2.39 seconds. Matched trades may be unrepresentative.
- **Ranking.** Every 50 rounds, use the previous 150 scheduled rounds with one full round skipped. Require usable passive fills in 40 rounds and both directions in at least 30% of active rounds. For the 50-round variant require 14 rounds. In each round, compute the share-weighted signed difference between fill price and the midpoint five seconds later, positive for a favorable move. Rank by the sum of round scores divided by active rounds plus 20. Eleven addresses held first place. Later performance averages wallets equally within each matched round, then rounds equally. The top five and eligible peers both had observations in 2,080 rounds. This measures execution quality, not net wallet profit or institutional identity.
- **Spread.** Normalize Up and Down executions to Up prices. Group same-time same-direction executions per wallet. Pair adjacent opposite fills in the same 30-second bin within one second if the pre-trade midpoint moved at most 0.5¢. Sale minus purchase can be negative and need not represent simultaneous quotes. For each bin, blend public pre-fill widths with 25 observations at the group's overall average. Blend paired widths with 20 observations at that public estimate, then bound the result to 0.5–6¢. The [selection file](selection.csv) gives each frozen profile.
- **Depth.** Average the bid and ask VWAPs for sweeping 100 shares on each side of a recent full snapshot. Add half the difference between that average and the snapshot midpoint, capped at ±0.5¢, to the latest public midpoint. Missing depth leaves the midpoint unchanged. Use receipt times for decisions, 10 ms book buckets rounded forward and one-second freshness limits.
- **Wallet skew.** Only on-chain passive legs are used for this signal. Assume availability at block time plus one second, also test three seconds. Infer a center by adding half the historical width to buys or subtracting it from sells. Average by size over the last five seconds of available observations with at least one share. Move 25% toward this estimate, at most 0.5¢. The lag is an assumption, not a measured live feed.
- **Forecast.** On identical usable observations within each comparison, five-second midpoint RMSE fell from 7.023¢ to 7.012¢ with depth. The five-wallet adjustment was available on 37.0% of usable decisions and raised error from 7.711¢ to 7.723¢ there. A single leader, shorter history and slower arrivals also raised error. Coverage differs by signal. The [diagnostic scale](forecast_summary.csv) minimizes squared error retrospectively and was never used to trade.
- **Tick constraints.** We applied the [price grid](https://docs.polymarket.com/trading/place-orders) from archived tick changes. A 1¢ tick applied during 98.9% of usable decisions. Rounding full width to the nearest tick makes 1.8¢ identical to 2¢ then. A 10% haircut changed the fitted width in 7.4% of usable decisions before inventory and order checks. Only 3.38% had room to improve one side and 1.95% had room to improve both while retaining a positive spread. See [rounding](tick_summary.csv).

## Settlement results

Five shares per order, maximum net position of 25 shares, 0.15¢ of skew per share against inventory. Reconsider prices every 250 ms. Unchanged orders keep priority and old orders can fill during cancellation. Reject crossing orders on arrival. The improvement variant steps one tick inside the public best where it stays on the favorable side of inventory-adjusted fair value. Unfilled orders expire at the end. Settle residual inventory at the actual winner. Negative Up inventory represents complementary Down exposure. The simulation assumes enough collateral and immediately observed own executions. It excludes rebates, fees, financing, impact and changes in other traders' behavior.

| Strategy at 50 ms with displayed queue | Shares | P&L per share | Total P&L |
|---|---:|---:|---:|
| Midpoint, fixed 2¢ | 914,568 | −1.073¢ | −$9,814 |
| Depth, fixed 2¢ | 874,284 | −1.072¢ | −$9,375 |
| Depth, fixed 1.8¢ | 874,858 | −1.072¢ | −$9,378 |
| Depth and wallet skew, fixed 2¢ | 878,721 | −1.058¢ | −$9,293 |
| Depth, constant average of learned widths | 994,583 | −1.015¢ | −$10,099 |
| Depth, learned width by time | 1,024,675 | −1.001¢ | −$10,259 |
| Depth, learned width reduced 10% | 1,040,184 | −0.994¢ | −$10,342 |
| Also apply wallet skew | 1,042,984 | −0.989¢ | −$10,319 |
| Also improve the public best where possible | 1,052,090 | −0.981¢ | −$10,319 |

Relative to fixed 2¢ with depth, the complete rule traded 20.3% more shares and lost $945 more. A paired bootstrap of 30 UTC six-hour blocks, 5,000 draws, gave a 95% interval of −$1,189 to −$699 for the difference. At 250 ms the difference was −$1,062. At 50 ms adding wallet skew alone to fixed 2¢ gained $82 with an interval of −$61 to +$218. These are exploratory intervals for a short period, without correction for multiple comparisons or uncertainty about how trades would fill.

**Queue sensitivity dominates.** A strict replay requires a trade through our price. The displayed-queue model also allows exact-price executions after consuming the displayed top size observed at entry. A better price starts with zero ahead. Unknown depth, snapshots older than 250 ms and orders behind the best receive no exact-price fills. Cancellations ahead are ignored. The optimistic touch model gives us first priority on every matching print. All three cap fills by printed volume. Aggregate prints cannot reconstruct exact order priority or responses to hypothetical quotes. At 50 ms the full rule produced −$10,816, −$10,319 and +$9,653 respectively. All eight dates lost money in the displayed-queue case.

[All strategies](summary.csv) · [Paired differences](paired.csv) · [By date](daily.csv) · [Individual rounds](rounds.csv)

**Next test.** Measure actual order acknowledgement delays, queue depletion, fill probability and subsequent markouts by price level in a separate observation period. Benchmark against the selected makers in comparable price, time and volatility states. Test withholding one side when estimated adverse movement after a fill exceeds expected spread capture. Paper replay alone cannot establish live queue priority.

## Reproduce from the project root

Use Python with NumPy, SciPy, Polars, Numba and Matplotlib. The replay uses the existing outcome CSV and can download the large pinned archive on a cache miss. The preparation stage runs automatically. No credentials or exchange orders are involved.

```sh
python3 replay_maker_quotes.py --cache /path/to/pmdata-cache
python3 summarize_maker_quotes.py
python3 plot_maker_quotes.py
python3 -m unittest -v test_maker_quotes
```
