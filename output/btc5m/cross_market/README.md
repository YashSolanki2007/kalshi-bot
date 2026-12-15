# Cross-market maker rankings | December 8–13, 2026 UTC

[Open the interactive leaderboard](leaderboard.html) to compare addresses, sort by size or results, and inspect each market. All amounts are estimates from observed trades. The rankings do not establish who controls a wallet.

## Who to study first

The broadest large-scale benchmark is **0x54ec564821596d90b06fa9996666721ce1f873e4**. It qualified in all eight series, turned over $1.107 million in maker fills, and earned an estimated $13,547 across the eight series. Its $5,216 BTC 5m gain and $808 BTC 15m loss show why a separate score per duration matters. It had fills in 1,708 of 1,728 BTC 5m markets and 575 of 576 BTC 15m markets.

For a BTC-specific benchmark, two of the 24 larger multi-asset wallets had positive maker-only settlement P&L in both BTC durations in each half of the sample.

| Address | BTC 5m Dec 8–10 | BTC 5m Dec 11–13 | BTC 15m Dec 8–10 | BTC 15m Dec 11–13 |
|---|---:|---:|---:|---:|
| 0x86b9a88a75194d15bb36c092ea85202da5596d67 | +$1,211 | +$121 | +$13 | +$426 |
| 0x036306a3618aa3f75de968b0a2e946865e45cac1 | +$617 | +$950 | +$1,141 | +$459 |

The first appeared in 1,257 BTC 5m and 425 BTC 15m contracts, the second in 279 and 179. The second had higher variability and less simultaneous BTC activity. Both were selected with hindsight. Neither has a fresh validation period after selection.

## Coverage and selection

The [5m archive](https://huggingface.co/datasets/estradax/polymarket-5m-updown) and [15m archive](https://huggingface.co/datasets/estradax/polymarket-15m-updown) supplied Polygon fills across BTC, ETH, SOL and XRP. I matched [Gamma outcomes](https://docs.polymarket.com/api-reference/events/list-events) for 9,216 markets by exact slug and checked end times. The analysis uses every recorded fill for these rounds, including pre-open trades. I separated the exchange-side taker summary from resting maker legs and verified sizes reconcile per transaction. The 9,899,052 rows represent 6,178,816 maker fills in 3,720,236 transactions. Gross signed settlement values across both sides reconcile to within one cent in each contract. [Coverage by day](coverage.csv)

- [962 addresses](btc_overlap.csv) had a maker fill on both BTC durations, of 5,677 BTC 5m and 2,032 BTC 15m makers. Of the 962, 97 appeared in all eight series. Of the prior August 99, 23 appeared on both BTC durations and 15 qualified as repeat makers on both.
- [161 repeat makers](ranking.csv) qualified in both BTC series. Each qualifying series required passive fills in at least 30 distinct markets over two or more days, at least 50% of share turnover passive, and at least 10% of passive shares in each economic direction. Buying Up and selling Down both count as positive. These are transparent screening choices. They do not demonstrate continuous quoting.
- [24 larger multi-asset makers](major.csv) also qualified in a non-BTC series, traded at least 100,000 maker shares overall, and filled both directions in at least ten individual markets of each BTC duration. Both directions need not have been posted simultaneously. Maker notional is the sum of price times shares on passive legs, not capital under management. Share counts can be high on cheap tokens. Sort by notional to compare turnover in dollars.
- [Per-series results](by_series.csv) and [daily results](by_day.csv) include all observed series for these 161 addresses, including ones below the activity screen. The qualifying series count in the leaderboard measures breadth only.

## Ranking and the later-date test

Per fill, settlement P&L is signed shares times the difference between the token payout and execution price, less any fee recorded in the archive. Buys have positive sign. The ranking includes maker and taker trades to reflect inventory adjustments. Separate maker results isolate passive fills. Costs outside the archive, rebates, token transfers, outside hedges and any other accounts are unknown. Maker-only P&L can reflect a directional bet.

I pooled all eight series by traded shares. Score equals settlement cents per share minus one standard error, using residuals clustered by UTC opening hour across assets and durations. For hour h the residual is that hour's P&L less its traded shares times the overall profit per share. The standard error uses the root sum of squared hourly residuals divided by total shares, with a finite-cluster correction. This penalizes uncertain estimates and does not guarantee future profits. A negative score can coexist with positive P&L. The leaderboard also provides maker-only score and size sorts.

[First-half ranks](frozen.csv) use only December 8–10 rounds. Among 126 eligible addresses, the Spearman correlation with December 11–13 all-fill cents per share was **0.304**. In the top 32, 17 finished the later period positive, versus 7 of the bottom 31. The top 32 collectively lost about $853 in the later period. This is weak evidence for picking future winners. It is a retrospective check on disjoint contract cohorts, not a live trading simulation. Some contracts can trade before their opening day. The multi-asset group and full-period order are descriptive. A longer walk-forward test should freeze selection before any evaluated fills and include weekends, multiple volatility regimes and actual rebates.

## Overlapping BTC exposure and quote behavior

I reconstructed net Up-equivalent share changes separately per contract using all observed buys and sells, including taker fills. Each minute at second 30 I counted overlapping exposure if both contracts had at least five net shares in absolute value. Of the 962 addresses, 592 met this condition at least once. All 24 shortlisted addresses did so, 18 on every day. The leading address showed concurrent exposure in 1,651 five-minute intervals, with opposite signs in 50.4% of its 7,101 simultaneous minute samples. Opposite signs alone do not prove hedging. The two strikes, remaining times, hedge ratios and outside positions can differ. These are reconstructed exposures, not account snapshots.

The [pairwise comparison](similarity.csv) flags potentially redundant signals. For example, 0x32ed2e…8ec3 and 0x3725d5…ad88 agreed on BTC 15m direction in 95.9% of 3,803 jointly exposed minutes. Similar trading can follow from common public signals or counterparties. It cannot identify shared ownership. The table retains pairs with at least 100 observations and the dashboard highlights those with at least 500.

For a [quote check](book_moves.csv) I sampled six staggered UTC hours, one per day starting at 00, 04, 08, 12, 16 and 20 respectively. I used the last Up-side book change per second with valid bid and ask no more than two seconds old. Nonoverlapping five-second changes stay inside a single BTC 5m round. Across 3,032 valid comparisons the bid correlation was 0.664 and the ask correlation 0.671. When the five-minute bid rose, the fifteen-minute bid rose 69.6% of the time, stayed unchanged 22.9% and fell 7.6%. This is contemporaneous association. It does not establish a lead or a tradable lag.

## Reproduction

From the project root, use Python 3.9+ with NumPy, Polars and curl. Pass the same local directory to all three data commands. The project’s earlier August screen is read from `output/btc5m/wallets/screen.csv`.

```sh
python3 fetch_cross_market.py --cache /path/to/cache
python3 analyze_cross_market.py --cache /path/to/cache
python3 compare_btc_books.py --cache /path/to/cache
python3 build_cross_market_report.py
```
