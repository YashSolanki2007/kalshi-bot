# Which BTC five-minute wallets are useful benchmarks?

The better historical fills persisted over four later days. Wallets that got good fills gave little warning of the next move once time had passed to identify them. For a market maker, those are different questions with different benchmarks.

## First test, frozen August 17

I ranked maker and taker activity separately on August 14–17, 2026 UTC. A wallet had to appear in at least 80 distinct usable markets on at least three days in that role. I compared the top fifth of each ranking with the remaining eligible wallets on August 18–21. The underlying source is the [PMData research archive](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) and [Polymarket market outcomes](../transitions/markets.csv).

| Role | Selected / eligible | Selected active later | Selected 5s markout | Others | Difference after peer adjustment |
|---|---:|---:|---:|---:|---:|
| Passive maker | 99 / 495 | 94 | +0.54¢ | −0.33¢ | +0.73¢ |
| Aggressive taker | 256 / 1,276 | 243 | +0.76¢ | −0.33¢ | +0.80¢ |

Values are per share before fees, rebates, or hedges. These are execution comparisons, and they cannot establish net profitability or access to private information. The selected groups had better raw five-second results on each of the four later days. When weighted by shares across the entire later period, maker results were +0.23¢ versus −0.15¢ and taker results were +1.05¢ versus −0.33¢.

Of the selected wallets active in at least 80 later markets, 72 of 84 makers and 114 of 173 takers showed positive peer-adjusted results. This is a select subgroup of returning wallets. The main table retains all eligible returning wallets.

### What the score measures

Convert each trade to an equivalent position in Up. Buying Down at 40¢ is economically equivalent to selling Up at 60¢ before fees. For a buy use +1, for a sale use −1. A five-second markout is this sign times the difference between the Up midpoint five seconds later and the Up-equivalent execution price. A buy at 51¢ with a later midpoint of 54¢ earns a +3¢ markout. The passive seller has −3¢. A maker earning the spread can have a positive markout without forecasting the next move.

For each fill I subtracted the mean markout of other wallets in the same role, UTC day, trade direction, minute of the contract, 10¢ midpoint band, public spread bucket (1¢ or less, 2¢, 3¢ or more after rounding), share-size band (under 10, 10–49.99, 50+) and rounded one-second midpoint movement (negative, flat or positive). Sparse cells borrow 25 observations from the broader same-day, same-role, same-direction, minute and midpoint group. The peer mean excludes the wallet. These controls are approximate and do not capture all differences in risk, speed or trading style.

Within a wallet and market, I averaged by shares. Each wallet-market then counts once. The ranking score is the wallet's mean excess markout times N/(N+50), where N is its market count. That discount is a heuristic to reduce noisy rankings. In group comparisons, wallets active in more markets have greater weight. A wallet may qualify in both roles.

## What is left after identifying an address?

The trade-to-block median varied from 2.28 to 2.39 seconds across days. I assumed an address became usable one second after the block timestamp and measured the signed midpoint change over the following five seconds. This is a scenario. Actual node, API, processing and cancellation times were unavailable.

- For takers selected for strong fills, the difference in subsequent price movement was +0.002¢ versus others (rough 95% interval −0.071¢ to +0.075¢). The same comparison for makers was +0.004¢.
- In an exploratory second pass I ranked wallets on this delayed measure itself, again using only August 14–17 for ranking. Selected takers averaged +0.181¢ versus −0.019¢ for the other takers on August 18–21. The difference of +0.200¢ had a rough interval of +0.096¢ to +0.303¢. The gap was positive on all four days, but share-weighted daily differences were negative on two days. Selected makers had a +0.091¢ difference (−0.007¢ to +0.188¢).
- The second test was motivated by results on the same later dates. It needs an independent period. These intervals use UTC-hour clusters and ignore some cross-hour dependence, ranking uncertainty and multiple testing. Trade observations also overlap. No delayed result demonstrates achievable returns.

## Data quality and limitations

The [CTF V2 exchange](https://github.com/Polymarket/ctf-exchange-v2) appears in a transaction summary alongside the individual maker fills. The script reconciles the aggressor and total shares against the maker legs, excludes self-matches, and counts each role separately. The archive's trade tape lacks transaction hashes. I required a unique match in both directions by market, outcome, side, price rounded to four decimals, size to six decimals, and block time between zero and five seconds after the trade. This yielded 2,469,711 candidate matches from 3,755,707 in-window prints. Approximate matching can miss common sizes, sweeps and delayed transactions, or assign the wrong address.

After quote quality checks, 2,260,801 aggressor trades across 2,265 markets remained (60.2% of prints). The study uses the Up book at 10 ms resolution on exchange time, requiring fresh, uncrossed, non-extreme quotes at every measurement. The final seconds are necessarily excluded. The quote immediately before a print can reflect an earlier book update for the same match. The public spread is the market spread near these executions. It cannot reconstruct each wallet's own posted spread, canceled orders, fill probability, queue position or inventory elsewhere. The data are an August sample and say nothing about which addresses remain active today.

## How to use this in the bot

1. Maintain separate rolling maker benchmarks, taker risk labels, and delayed predictors. Keep an address's role on each fill. Record the first actual local time that an address becomes known. Prefer transaction hashes where available in the [public feed](https://docs.polymarket.com/market-data/realtime-data). Use the bot's own [order updates](https://docs.polymarket.com/trading/realtime-order-updates) for posted quotes, remaining size, cancellations and actual fills.
2. Recompute candidate lists daily using only prior complete days. Validate on unseen weeks with a rolling split. Flag single-market concentration, tiny samples, correlated addresses and wallets that stop trading. Keep scores for all selected wallets, including those that disappear.
3. Compare the bot's buy and sell markouts separately against makers trading in similar states. Add BTC volatility, order age, inventory and distance from the settlement reference to the controls. Track one-, five- and 30-second changes, settlement, participation, and realized net P&L. A wallet’s buy VWAP and sell VWAP can come from different price regimes and do not measure its quoted spread.
4. If the bot's offers have persistently worse markouts, replay smaller or more distant offers in those conditions. Test bids independently. To predict harmful takers before a fill, train on public features available then, such as BTC price changes and book imbalance, using the taker list only as a retrospective label. To act after identification, require evidence of a remaining price change at measured latency.
5. Compare the modified and original quoting rules in a shadow replay including queue position assumptions, missed fills, cancellation delays, inventory, fees and rebates. Only a fresh test can establish whether the change improves outcomes.

## Files

- [Initial screen](screen.csv) and [eligible wallets](wallets.csv) include early scores, frozen ranks and later measurements. Prices and changes ending in `_c` are cents per share. `spread_c` is the public spread. `immediate_c`, `m1_c`, `m5_c` and `settle_c` are signed changes from execution. `delayed_c` starts at block time plus one second. `excess_c` is the peer-adjusted five-second markout.
- [Research shortlist](research_only.csv) contains 52 maker and 68 taker entries across 105 addresses. It additionally requires at least 80 later markets, positive excess on at least three later days, and positive later excess and raw markouts, including volume-weighted raw results. This uses **both periods**. No unbiased test of this shortlist has been run.
- [Delayed ranking](delayed_ranking.csv), [delayed daily results](delayed_daily.csv), [holdout](holdout.csv), [daily results](daily.csv), [contrasts](contrasts.csv) and [coverage](coverage.csv) provide the comparisons.

Reproduce with `python3 analyze_btc5m_wallets.py --cache /path/to/pmdata` from the project root using the dependencies in `backtest_btc5m.py`. Missing PMData files are downloaded. Pass `--rebuild` to recompute the daily wallet aggregates.
