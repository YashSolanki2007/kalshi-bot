# BTC five-minute Up/Down market-making results

Historical replays of 1,110 Polymarket BTC Up/Down contracts from August 18–21, 2026 UTC. The study starts with Gaussian pricing from Chainlink BTC reports and tests midpoint and VWAP pricing, quote refresh rules, spread width, latency, and signals based on recent price changes. The P&L figures come from simulated fills and are sensitive to the order timing and fill rules.

- [Full report and reproduction commands](output/btc5m/report.md)
- [Initial pricing and quoting results](output/btc5m/summary.csv)
- [Midpoint and VWAP latency sweep](output/btc5m/vwap-mid-latency-sweep.csv)
- [Pricing versus data timing](output/btc5m/price-vs-latency.csv)
- [Price-change forecasts](output/btc5m/price-change-forecast.csv) and [quoting results](output/btc5m/price-change-quoting.csv)

Run the report's commands from this folder. The scripts use a pinned revision of the public historical archive and write their results to `output/btc5m`. [PMData archive and schema](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data)

## Polymarket outcomes and maker research

- [Cross-market maker rankings](output/btc5m/cross_market/README.md) cover BTC, ETH, SOL and XRP at five and fifteen minutes. Browse the [24 multi-asset makers](output/btc5m/cross_market/major.csv) or [all 161 repeat makers](output/btc5m/cross_market/ranking.csv). Download the [standalone leaderboard](output/btc5m/cross_market/leaderboard.html) and open it locally to sort, filter and inspect individual wallets.
- [BTC outcome transitions](output/btc5m/transitions/README.md) compare consecutive settlements under three pricing rules.
- [Move size, streaks and momentum](output/btc5m/transitions/signals/README.md) covers the early and later samples, with a [chart of effects](output/btc5m/transitions/signals/signals.png).
- [Maker and taker execution quality](output/btc5m/wallets/README.md) compares short-term markouts and delayed price changes.
- [Wallet persistence](output/btc5m/wallets/persistence/README.md) tracks repeat addresses across five-minute markets and includes a [session activity chart](output/btc5m/wallets/persistence/activity.png).

Run the linked reports' reproduction commands from this folder, which serves as the research project root. The reports describe the source data, sampling choices and limitations. The rankings describe observed addresses and historical results. They cannot establish wallet ownership or future profitability.

## Quoting, inventory and cancellations

- [Maker spread profiles](output/btc5m/maker_quotes/README.md) compare selected wallets, depth pricing and queue assumptions.
- [Inventory decisions](output/btc5m/position_risk/README.md) test adjusting inventory less frequently and pausing the side that adds exposure.
- [Volatility, price prediction and cancellations](output/btc5m/cancellation/README.md) compare one-second forecasts with estimates of execution quality. Every regression policy lost money in the test replay.
- [Fill frequency and execution timing](output/btc5m/cancellation/README.md#5-fill-frequency-across-ten-days) explain why the inside-spread rule averaged 7.74 fills per round with a median of four. Over 2,825 rounds the simulated result fell from +$705.19 to −$65.07 when fills needed 100 ms of resting time after arrival. This rule was selected after reviewing the data.

The three studies share the saved settlement outcomes. Reproduce them in the order listed above, running commands from this folder.

## BTC volatility and quote selection

- [Volatility and price improvement](output/btc5m/inside_vol/README.md) compares fill rates and simulated returns across 2,825 five-minute markets. It separates volatility measured after each round from filters using information available when quoting.
- [Volatility persistence and damping](output/btc5m/vol_carry/README.md) tracks 35,134 adjacent BTC windows over 123 days and tests a high-volatility filter on 2,535 eligible Polymarket markets. The [first-minute inventory analysis](output/btc5m/vol_carry/exit_summary.csv) distinguishes the value at the end of quoting from the eventual settlement payout.

Both reports include reproduction commands. They use the earlier cancellation study's replay settings and archived results. The profitability estimates are sensitive to fill timing and inventory held through settlement.
