"""Vary BTC feed age, book feed age, and quote cadence independently in the passive replay."""

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from backtest_btc5m import (
    BOOK_STEP,
    SECOND,
    STOP_SECOND,
    WINDOW,
    FairValue,
    data_file,
    load_books,
    load_chainlink,
    load_trades,
    midpoint,
    partition,
    replay,
    sample_book,
    write_csv,
)


SPOT_DELAYS = (None, SECOND, 500_000, 0)
CADENCES = (SECOND, BOOK_STEP)
ORDER_LAG = BOOK_STEP
BOOK_DELAYS = (None, 500_000)
SCENARIOS = [
    (cadence, spot_delay, book_delay, ORDER_LAG)
    for cadence in CADENCES for spot_delay in SPOT_DELAYS for book_delay in BOOK_DELAYS
] + [(BOOK_STEP, spot_delay, None, 0) for spot_delay in (None, 500_000)]


def settings_row(scenario):
    cadence, spot, book, lag = scenario
    return {
        'quote_interval_ms': cadence // 1000,
        'btc_delay_ms': 'recorded' if spot is None else spot // 1000,
        'book_delay_ms': 'recorded' if book is None else book // 1000,
        'order_delay_ms': lag // 1000,
    }


def summarize(totals):
    for (scenario, touch), (markets, active, pnl, shares, marks, marked_shares, drift, drift_shares) in totals.items():
        yield {**settings_row(scenario), 'fill_rule': 'touch' if touch else 'trade_through',
               'markets': int(markets), 'markets_with_fills': int(active), 'filled_shares': shares, 'pnl': pnl,
               'pnl_c_per_share': 100 * pnl / shares if shares else '',
               'five_sec_markout_c_per_share': 100 * marks / marked_shares if marked_shares else '',
               'five_sec_midpoint_drift_c_per_share': 100 * drift / drift_shares if drift_shares else ''}


def book_capture_sample(cache, days):
    # A deterministic sample avoids materializing every tick merely to estimate two percentiles.
    paths = [partition(cache, 'l2', day) for day in days]
    return (
        pl.scan_parquet(paths, row_index_name='source_row')
        .filter((pl.col('source_row') % 64 == 0) & (pl.col('event_type') == 'price_change'))
        .select(((pl.col('local_timestamp') - pl.col('timestamp')).dt.total_microseconds() / 1000).alias('delay_ms'))
        .collect(engine='streaming')['delay_ms'].to_numpy()
    )


def run_day(cache, day, models, markets):
    books = load_books(cache, day).partition_by(['clock', 'start'], as_dict=True)
    trades = load_trades(cache, day).partition_by('start', as_dict=True)
    totals = {(scenario, touch): np.zeros(8) for scenario in SCENARIOS for touch in (False, True)}
    neutral = {cadence: (np.zeros(WINDOW * SECOND // cadence),) * 3 for cadence in CADENCES}
    covered_starts = []
    for market in markets.iter_rows(named=True):
        start = int(market['start_time'].timestamp())
        if (start,) not in trades or ('receipt', start) not in books or ('exchange', start) not in books:
            continue
        fair = {(cadence, spot): model.probabilities(start, cadence)[0]
                for cadence in CADENCES for spot, model in models.items()}
        if not np.isfinite(fair[SECOND, None]).any():
            continue
        covered_starts.append(start)
        outcome = int(market['winning_outcome'] == 'yes')
        order_book = books['exchange', start]
        receipt_book = books['receipt', start]
        decisions = {cadence: start * SECOND + np.arange(0, WINDOW * SECOND, cadence) for cadence in CADENCES}
        observed = {(cadence, None): sample_book(receipt_book, times) for cadence, times in decisions.items()}
        observed.update({(cadence, 500_000): sample_book(order_book, times - 500_000)
                         for cadence, times in decisions.items()})
        arrivals = {(cadence, lag): sample_book(order_book, decisions[cadence] + lag)
                    for cadence, lag in {(setting[0], setting[3]) for setting in SCENARIOS}}
        prints = trades[start,].sort('exchange', 'receipt')
        times = prints['exchange'].to_numpy()
        tape = (times - start * SECOND, 100 * prints['price'].to_numpy(), prints['size'].to_numpy(),
                prints['direction'].to_numpy(), midpoint(*sample_book(order_book, times - 1)),
                midpoint(*sample_book(order_book, times + 5 * SECOND)))
        for scenario in SCENARIOS:
            cadence, spot, book, lag = scenario
            for touch in (False, True):
                metrics, _ = replay(fair[cadence, spot], neutral[cadence], observed[cadence, book],
                                    arrivals[cadence, lag], tape, outcome, 4, lag, touch, decision_step=cadence)
                pnl, bought, sold, _, _, marked, marks, drift_shares, drift = metrics
                shares = bought + sold
                totals[scenario, touch] += (1, shares > 0, pnl, shares, marks, marked, drift, drift_shares)
    return totals, covered_starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    args = parser.parse_args()
    days = [date(2026, 8, 18) + timedelta(days=n) for n in range(4)]
    reference_days = [days[0] - timedelta(days=1)] + days
    observations, receipts, prices = load_chainlink(args.cache, 'chainlink_streams', reference_days)
    twap = load_chainlink(args.cache, 'chainlink_streams_twap60s', reference_days)
    models = {spot_delay: FairValue((observations, receipts if spot_delay is None else
                                    observations * SECOND + spot_delay, prices), twap)
              for spot_delay in SPOT_DELAYS}
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    all_totals = {(scenario, touch): np.zeros(8) for scenario in SCENARIOS for touch in (False, True)}
    daily, starts = [], []
    for day in days:
        totals, covered = run_day(args.cache, day, models, markets.filter(pl.col('start_time').dt.date() == day))
        starts.extend(covered)
        for key, values in totals.items():
            all_totals[key] += values
        daily.extend({'day_utc': str(day), **row} for row in summarize(totals))
        print(f'{day}: replayed {len(covered)} markets with counterfactual feed timing', flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'latency-counterfactual.csv', list(summarize(all_totals)))
    write_csv(args.output / 'latency-counterfactual-daily.csv', daily)

    subset = np.isin((observations // WINDOW) * WINDOW, starts) & (observations % WINDOW < STOP_SECOND)
    obs_us = observations[subset] * SECOND
    clocks = []
    for scenario in SCENARIOS:
        cadence, spot, _, lag = scenario
        arrived = receipts[subset] if spot is None else obs_us + spot
        first_order_arrival = ((arrived + cadence - 1) // cadence) * cadence + lag
        elapsed = (first_order_arrival - obs_us) / 1000
        clocks.append({**settings_row(scenario), 'observations': len(elapsed),
                       'observation_to_order_p50_ms': np.median(elapsed),
                       'observation_to_order_p90_ms': np.quantile(elapsed, 0.9)})
    write_csv(args.output / 'latency-counterfactual-clocks.csv', clocks)
    capture = book_capture_sample(args.cache, days)
    write_csv(args.output / 'latency-book-capture.csv', [{'sampled_updates': len(capture),
                                                        'book_capture_p50_ms': np.median(capture),
                                                        'book_capture_p90_ms': np.quantile(capture, 0.9)}])


if __name__ == '__main__':
    main()
