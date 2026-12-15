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
