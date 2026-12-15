# Does Up predict the next five-minute Bitcoin result?

Under the 60-second Chainlink settlement rule, **8,612 of 17,527 Up markets with a valid successor were followed by another Up (49.14%)**. Among all eligible successors, 49.52% were Up. Conditioning on a previous Up lowered the observed rate by 0.38 percentage points.

| Previous result | Next Up | Next Down | Probability of next Up |
|---|---:|---:|---:|
| Up | 8,612 | 8,915 | 49.14% |
| Down | 8,916 | 8,954 | 49.89% |
| Either | 17,528 | 17,869 | 49.52% |

If the two directions are independent, the probability of Up should be the same after either result. The estimated difference (after Up minus after Down) was −0.76 percentage points. The 95% confidence interval runs from −1.85 to +0.33 percentage points. The two-sided test gives p = 0.17. This leaves both mild reversal and no effect plausible. Comparing 49.14% with a fixed 50% would answer a different question.

## Why the historical period matters

Polymarket [changed its settlement method twice in August](https://docs.polymarket.com/changelog/predictions). The [current contract](https://polymarket.com/event/btc-updown-5m-1797146700) compares 60-second time-weighted average prices at the two boundaries. Equal prices resolve Up.

| Market starts, UTC | Adjacent pairs | Up after Up | Up after Down | Difference in percentage points |
|---|---:|---:|---:|---:|
| Snapshot, Dec 18, 2025 – Aug 6, 2026 | 62,100 | 49.36% | 51.06% | −1.71 |
| 30-second average, Aug 7–13, 2026 | 2,015 | 52.65% | 48.35% | +4.31 |
| 60-second average, Aug 14 – Dec 14, 2026 | 35,397 | 49.14% | 49.89% | −0.76 |
| All available dates | 99,514 | 49.35% | 50.59% | −1.24 |

Differences use unrounded rates. The full sample includes the two pairs that cross rule changes. The pooled difference has a 95% confidence interval of −1.88 to −0.60 percentage points. Evidence for reversal is stronger in the older snapshot data. The 30-second period covers only seven days, so its estimates are particularly uncertain. These comparisons do not establish what caused the differences.

## Data and verification

- [Polymarket Gamma events](https://docs.polymarket.com/api-reference/events/list-events) supplied the closed markets for series 10684. The script reads the winning label from the final 1/0 outcome prices, checks the timestamp in each slug against the end time, and uses the market's resolution source to separate rules.
- The sample contains 99,526 distinct market starts. The largest break spans January 26 to February 12. Under the current rule, the only missing starts were November 1 from 04:55 through 06:55 UTC. Only starts exactly 300 seconds apart count as neighbors. No prices or outcomes were imputed.
- All 3,990 nonmissing winners in the overlapping [PMData archive](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) matched Gamma. All 35,353 current-rule markets with both reference prices available also matched the stated price comparison.
- Confidence intervals use daily clusters, grouping overlapping transitions by the UTC day of the second market. This allows dependence within days and assumes approximately independent days. As a sensitivity check, resampling consecutive seven-day blocks gave a similar current-rule difference interval of −1.84 to +0.29 percentage points.
- This measures retrospective outcomes. A live test should use only information received by the quote timestamp and compare forecasts against available bid and ask prices. The result alone does not estimate trading profit.

From the project root, run `python3 analyze_btc5m_transitions.py` to recalculate [summary.csv](summary.csv) from [markets.csv](markets.csv) using NumPy and SciPy. Add `--fetch` to retrieve the fixed historical period with curl. Monthly rows include only pairs within the given month and settlement rule.
