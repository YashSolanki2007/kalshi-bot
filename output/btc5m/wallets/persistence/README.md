# Do BTC five-minute makers keep using the same addresses?

Of the 99 maker addresses ranked on August 14–17, 2026, **94 returned** in the next four UTC days and **79 appeared on all four days**. The median across all 99 was 755 of 1,122 covered contracts. Twenty addresses appeared in at least 90% of those contracts and 56 appeared in at least half. Five had no further observed maker fill during those four days.

![One row per maker address and one column per market](activity.png)

## How often did a maker return in the very next market?

Each address with a passive fill gets one observation per market if the immediately following contract has data. A wallet with thousands of executions in one market counts once there. A wallet active in many markets contributes more observations than an occasional participant. Only consecutive starts exactly 300 seconds apart are paired.

| Group | Next market also had a fill at the same address, August 18–21 |
|---|---:|
| Any maker | 66.3% |
| The 495 makers eligible for the original ranking | 81.0% |
| The 99 makers selected on August 14–17 | 87.9% |
| Top 100 by maker share volume on August 14–17 | 89.5% |

The selected group returned in 54,647 of 62,191 opportunities. The high-volume group's result illustrates why repeat activity alone is insufficient to establish superior execution. The earlier 52-maker research shortlist used both periods, so it is unsuitable for an independent check. For reference, 47 of those 52 appeared on all eight days.

Across August 14–21, 772 of 8,086 addresses appeared on all eight days and accounted for 63.65% of maker shares. Meanwhile 2,784 appeared on only one day and accounted for 0.98% of shares. The fraction of shares counts the maker side once, with both Up and Down included.

## Four months later

I checked the 99 addresses for evidence of at least one maker trade in BTC five-minute markets on December 8–14, 2026 UTC. **At least 46 of 99 addresses appeared again**, including 25 of the 52 shortlisted makers. Forty-two of the 99 had a confirmed match on December 14 itself. This establishes recurrence on later dates. The intervening months and the performance of these trades were not measured.

The [December check](december_check.csv) uses [Polymarket's Data API v2](https://data-api.polymarket.com/v2/openapi.json). I matched the exact proxy wallet and BTC five-minute slug in the all-trades feed and checked that the transaction hash was absent from that address's taker-only feed over the same seconds. A positive result ends the search. The API's size threshold, any self-matches, and the search cap can cause omissions. For 50 addresses the feed ended without a qualifying example. Three more had inconclusive searches after 20,000 rows each. The saved row counts indicate search depth, not total activity.

## Coverage

The August study uses all passive fill records for each contract from the [PMData archive](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data). It excludes exchange summary rows and same-address self-fills. It does not require a match to a timestamped order book. This covers more trades than the prior markout analysis. Contract dates follow the scheduled UTC opening time and include pre-open fills and late confirmations. The archive lacks 30 contracts on August 19. Excluding the entire day gave an 88.0% next-market return rate for selected makers. Limiting observed block timestamps to the individual five-minute windows gave 87.5%.

An address can quote without receiving a fill. One operator can use multiple addresses. These data cannot distinguish wallet rotation from inactivity or link different addresses to the same operator.

[Daily counts for each of the 99](screen_activity.csv) · [All maker addresses](by_address.csv) · [Cohort metrics](summary.csv) · [Daily totals](daily.csv) · [Distribution by active days](day_counts.csv)

From the project root run `python3 analyze_btc5m_persistence.py --cache /path/to/pmdata` with the previous replay dependencies, then `python3 plot_btc5m_persistence.py` with Matplotlib. The optional `python3 check_btc5m_maker_return.py` refreshes the December check.
