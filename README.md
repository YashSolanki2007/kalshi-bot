# BTC five-minute Up/Down market-making results

Historical replays of 1,110 Polymarket BTC Up/Down contracts from August 18–21, 2026 UTC. The study starts with Gaussian pricing from Chainlink BTC reports and tests midpoint and VWAP pricing, quote refresh rules, spread width, latency, and signals based on recent price changes. The P&L figures come from simulated fills and are sensitive to the order timing and fill rules.

- [Full report and reproduction commands](output/btc5m/report.md)
- [Initial pricing and quoting results](output/btc5m/summary.csv)
- [Midpoint and VWAP latency sweep](output/btc5m/vwap-mid-latency-sweep.csv)
- [Pricing versus data timing](output/btc5m/price-vs-latency.csv)
- [Price-change forecasts](output/btc5m/price-change-forecast.csv) and [quoting results](output/btc5m/price-change-quoting.csv)

Run the report's commands from this folder. The scripts use a pinned revision of the public historical archive and write their results to `output/btc5m`. [PMData archive and schema](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data)
