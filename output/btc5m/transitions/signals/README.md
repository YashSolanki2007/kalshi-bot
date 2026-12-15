# What predicts the next five-minute BTC market?

**BTC’s position relative to its last minute of trading was the strongest predictor tested.** On November 1–December 14, the next market settled Up 57.48% of the time when Binance BTC/USDT finished above its trailing 60-second average and 40.47% when it finished below. The difference was 17.01 percentage points (95% interval 14.85 to 19.17). The effect was already visible in opening quotes during the four days with order books.

The sample includes 35,397 adjacent pairs under [Polymarket’s 60-second Chainlink rule](https://docs.polymarket.com/changelog/predictions), August 14–December 14, 2026 UTC. The overall rate of Up was 49.52%. I used August 14–October 31 to estimate probabilities and November 1–December 14 to check them on later markets. All periods refer to the start of the market being predicted. No pairs span missing markets.

![Difference in next-market Up rates by signal](signals.png)

## 1. Size of the preceding five-minute move

I measured the percentage change from the previous market’s opening reference to its final settlement price. The 46 pairs without both prices are omitted. Each row compares moves of similar absolute size. The upper endpoint belongs to the next row.

| Absolute move | P(Up after Up) | P(Up after Down) | Pairs |
|---|---:|---:|---:|
| Under 0.02% | 49.51% | 50.36% | 7,845 |
| 0.02–0.05% | 48.44% | 48.69% | 8,638 |
| 0.05–0.10% | 50.37% | 50.43% | 8,468 |
| 0.10–0.20% | 48.80% | 49.68% | 6,605 |
| At least 0.20% | 47.83% | 50.83% | 3,795 |

The largest moves showed modest reversal. The full set of size buckets gave weak evidence of variation within direction (joint p = 0.29). The largest bucket’s individual p = 0.040 would miss a five-comparison threshold of 0.01. Adding size to direction worsened forecast accuracy on the later dates.

## 2. Streaks

These are rolling conditions. A fourth consecutive Up qualifies for both the three-or-more and four-or-more rows. The calculation resets at a time gap. The separate exact-length results exclude the initial run after each break until its start is known.

| Minimum streak | P(Up after Ups) | P(Up after Downs) | Pairs | Probability of reversal |
|---|---:|---:|---:|---:|
| 2 | 48.47% | 51.41% | 17,566 | 51.47% |
| 3 | 47.82% | 51.71% | 8,525 | 51.94% |
| 4 | 48.95% | 51.69% | 4,097 | 51.38% |
| 5 | 48.21% | 51.13% | 1,992 | 51.46% |

After **exactly three** Ups, the next Up rate was 46.79% (1,019 of 2,178), compared with 51.76% after exactly three Downs. This varied substantially over time. After exactly three Ups, the rate went from 50.11% in the early period to 40.70% in the later one. Exact length was associated with outcomes in the full data (joint p = 0.0011), but forecasts based on early exact-length frequencies performed slightly worse than previous direction alone on later dates. Adding a two-or-more streak flag to previous direction and 30-second momentum gave no clear improvement (p = 0.84).

## 3. The final seconds before the boundary

I calculated pre-close returns from [Binance spot one-second BTC/USDT bars](https://github.com/binance/binance-public-data). The target is the [Polymarket outcome](https://docs.polymarket.com/api-reference/events/list-events). For the last row, positive means the final price exceeded the mean of the last 60 one-second closes on Binance. That mean approximates the averaging mechanism using a different feed.

| Signal | Full sample, positive | Full sample, negative | Later, positive | Later, negative | Later nonflat pairs |
|---|---:|---:|---:|---:|---:|
| 10-second return | 54.95% | 43.40% | 53.91% | 43.74% | 11,534 |
| 20-second return | 56.52% | 42.44% | 54.94% | 42.58% | 12,050 |
| 30-second return | 57.32% | 41.99% | 56.32% | 41.76% | 12,276 |
| Spot vs. trailing minute | 57.56% | 41.60% | 57.48% | 40.47% | 12,646 |

Each percentage is the probability of Up in the next market. Rates use unrounded counts. Unchanged prices are separate. For the 30-second comparison, 2,664 full-sample observations were flat and 1,320 of those settled Up. The 30-second difference was positive in each of the five calendar months. On later dates, a rise of at least 0.03% in those 30 seconds preceded an Up result 59.75% of the time, versus 37.10% after a fall of at least 0.03%.

- **Timing.** The last bar ends one microsecond before the next market begins. Binance bar timestamps cannot establish when data reached a trader. Moving the entire 30-second window two seconds earlier still gave 56.39% versus 41.47% in the later sample.
- **Feed check.** The [PMData archive](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) supplied Chainlink BTC/USD ticks for August 14–21. I used only observations received before each cutoff and at most four seconds old. Across 2,301 eligible pairs, the 30-second comparison gave 57.21% versus 43.68%.
- **Why it matters.** In the later sample, after a positive or negative 30-second return, Binance spot itself rose over the next five minutes 48.25% versus 48.68% of the time. This is consistent with a settlement effect. A rapid rise can leave spot above the opening average, so the market can resolve Up even if spot subsequently falls. This comparison cannot isolate every difference between feeds.
- **Pricing.** In August 18–21 receipt-time books, after positive 30-second returns the mean Up bid and ask were 54.48¢ and 58.58¢, with 57.29% resolving Up (494 cases). After negative returns they were 42.32¢ and 46.30¢, with 43.25% resolving Up (548 cases). Both realized rates fell inside the corresponding average spread. These are descriptive averages. Passive fills, inventory, queue position, fees and adverse selection were not simulated here.

## Forecast checks and reproducibility

The forecast for each group is its early-sample Up frequency. The Brier score is mean squared probability error, with lower values better. On all 12,646 later markets including flat signals, the early unconditional rate scored 0.25000, previous result 0.24998, final 30-second direction 0.24484, and position relative to the trailing minute 0.24277. The latter improved on 30-second direction by 0.00207 (95% interval 0.00104 to 0.00311). The additional combined models and alternative targets are exploratory. The later sample has now been inspected and should not be reused as untouched validation for further tuning.

Intervals use daily clustered scores and a t critical value, allowing dependence within each UTC day. Joint tests are asymptotic Wald tests across bins within each previous direction. Individual intervals and p-values are unadjusted. Thresholds overlap, and some longer streaks are rare. Published results and prices are retrospective. A live strategy would need to account for their publication delay.

Run `python3 analyze_btc5m_signals.py` and `python3 plot_btc5m_signals.py` from the project root with NumPy, SciPy and Matplotlib. These use [the frozen market data](../markets.csv) and the included derived CSVs. To rebuild the price data, run `python3 prepare_btc5m_momentum.py` with Polars, NumPy and curl. The optional `--cache` accepts the previous replay cache with its four 250 ms Up books to rebuild [opening quotes](opening_books.csv). The final receipt at or before the boundary must be at most three seconds old with a valid bid and ask.

[Conditional rates and sample counts](conditional.csv) · [Joint tests](joint_tests.csv) · [Forecast comparisons](forecast.csv) · [Spot vs. settlement](targets.csv) · [Quote comparisons](quotes.csv)
