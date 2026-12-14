"""Replay simple trade-VWAP and book-midpoint quotes with a low command delay."""

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from backtest_btc5m import SECOND, WINDOW, FairValue, data_file, load_books, load_chainlink, load_trades, midpoint, sample_book, write_csv
from backtest_btc5m_protective_quotes import (
    AT_BEST_TICKS,
    COMPARABLE_TICKS,
    FILLED,
    MARKED,
    MARKOUT,
    METRICS,
    OUTSIDE_THEO_TICKS,
    PNL,
    POSTS,
    RESTING_TICKS,
    protective_replay,
)
from backtest_btc5m_refresh import rolling_vwap


STEP = 10_000
GRID = np.arange(0, WINDOW * SECOND, STEP)
COMMAND_DELAY_MS = 10
PRICERS = ('Chainlink', 'book midpoint', '50% VWAP + 50% midpoint')
WIDTHS = (2, 4, 8)
CADENCES = ((50, 250), (10, 50))  # Protective checks and scheduled requotes, in milliseconds.
SETTINGS = [(name, width, protective, routine, COMMAND_DELAY_MS, 0, touch)
            for name in PRICERS for width in WIDTHS for protective, routine in CADENCES for touch in (False, True)]
SETTINGS += [(name, 4, 10, 50, delay, rest, touch) for name in PRICERS[1:]
             for delay, rest in ((30, 0), (50, 0), (10, 50), (10, 100)) for touch in (False, True)]
SWEEP_DELAYS_MS = (*range(10, 101, 10), 120, 150, 180, 200, 250)
SWEEP_SETTINGS = [(name, 4, 10, 50, delay, 0, touch) for name in PRICERS[1:]
                  for delay in SWEEP_DELAYS_MS for touch in (False, True)]
BLOCK_SECONDS = 6 * 60 * 60


def quote_centers(chainlink, mid, trade_vwap):
    shared = np.isfinite(chainlink) & np.isfinite(mid)
    usable_vwap = np.isfinite(trade_vwap)
    effective_vwap = np.where(usable_vwap, trade_vwap, mid)
    return dict(zip(PRICERS, (np.where(shared, chainlink, np.nan), np.where(shared, mid, np.nan),
                              np.where(shared, (mid + effective_vwap) / 2, np.nan))))


def results(totals, spreads, markets, vwap_coverage):
    for key, metrics in totals.items():
        name, width, protective, routine, delay, rest, touch = key
        histogram = spreads[key]
        both_live = int(histogram.sum())
        median_width = int(np.searchsorted(histogram.cumsum(), (both_live + 1) // 2)) if both_live else ''
        shares = metrics[FILLED]
        yield {'pricing': name, 'target_spread_c': width, 'protective_interval_ms': protective,
               'scheduled_interval_ms': routine, 'command_delay_ms': delay, 'minimum_rest_ms': rest,
               'fill_rule': 'touch' if touch else 'trade_through', 'markets': markets,
               'vwap_available_pct_of_shared_checks': vwap_coverage,
               'median_live_two_sided_spread_c': median_width, 'filled_shares': shares, 'pnl': metrics[PNL],
               'pnl_c_per_share': 100 * metrics[PNL] / shares if shares else '',
               'markout_5s_c_per_share': 100 * metrics[MARKOUT] / metrics[MARKED] if metrics[MARKED] else '',
               'outside_theo_quote_pct': 100 * metrics[OUTSIDE_THEO_TICKS] / metrics[RESTING_TICKS] if metrics[RESTING_TICKS] else '',
               'at_or_ahead_of_best_quote_pct': 100 * metrics[AT_BEST_TICKS] / metrics[COMPARABLE_TICKS] if metrics[COMPARABLE_TICKS] else '',
               'post_attempts': int(metrics[POSTS])}


def add_block_intervals(rows, blocks, daily):
    blocks_by_time = [blocks[block] for block in sorted(blocks)]
    rng = np.random.default_rng(710)
    indices = rng.integers(len(blocks_by_time), size=(5000, len(blocks_by_time)))
    days_positive = {}
    for row in daily:
        key = (row['pricing'], row['command_delay_ms'], row['fill_rule'])
        days_positive[key] = days_positive.get(key, 0) + (row['pnl'] > 0)
    for row in rows:
        name, delay, rule = row['pricing'], row['command_delay_ms'], row['fill_rule']
        touch = rule == 'touch'
        scenario = (name, 4, 10, 50, delay, 0, touch)
        baseline = (name, 4, 10, 50, COMMAND_DELAY_MS, 0, touch)
        fields = (PNL, FILLED, MARKOUT, MARKED)
        raw = np.stack([v[scenario][list(fields)] for v in blocks_by_time])
        reference = np.stack([v[baseline][list(fields)] for v in blocks_by_time])
        resampled = raw[indices].sum(axis=1)
        paired_pnl = (raw[:, 0] - reference[:, 0])[indices].sum(axis=1)
        pnl_low, pnl_high = np.quantile(resampled[:, 0], [.05, .95])
        markout_low, markout_high = np.quantile(100 * resampled[:, 2] / resampled[:, 3], [.05, .95])
        delta_low, delta_high = np.quantile(paired_pnl, [.05, .95])
        row.update({'profitable_days': days_positive[name, delay, rule], 'six_hour_blocks': len(blocks_by_time),
                    'pnl_p05': pnl_low, 'pnl_p95': pnl_high,
                    'markout_5s_c_per_share_p05': markout_low, 'markout_5s_c_per_share_p95': markout_high,
                    'pnl_change_from_10ms': float((raw[:, 0] - reference[:, 0]).sum()),
                    'pnl_change_from_10ms_p05': delta_low, 'pnl_change_from_10ms_p95': delta_high})


def run_day(cache, day, markets, model, settings, collect_blocks=False):
    books = load_books(cache, day, STEP).partition_by(['clock', 'start'], as_dict=True)
    trades = load_trades(cache, day).partition_by('start', as_dict=True)
    totals = {key: np.zeros(len(METRICS)) for key in settings}
    spreads = {key: np.zeros(100, dtype=np.int64) for key in settings}
    blocks = {}
    seen = shared_checks = vwap_checks = 0
    for row in markets.iter_rows(named=True):
        start = int(row['start_time'].timestamp())
        if ('receipt', start) not in books or ('exchange', start) not in books or (start,) not in trades:
            continue
        chainlink, _ = model.probabilities(start, STEP)
        times = start * SECOND + GRID
        observed = sample_book(books['receipt', start], times, STEP)
        mid = midpoint(*observed)
        shared = np.isfinite(chainlink) & np.isfinite(mid)
        if not shared.any():
            continue
        seen += 1
        outcome = int(row['winning_outcome'] == 'yes')
        exchange_frame = books['exchange', start]
        exchange = sample_book(exchange_frame, times, STEP)
        trade_rows = trades[start,]
        vwap, _ = rolling_vwap(trade_rows, times)
        shared_checks += np.count_nonzero(shared)
        vwap_checks += np.count_nonzero(shared & np.isfinite(vwap))
        centers = quote_centers(chainlink, mid, vwap)
        prints = trade_rows.sort('exchange', 'receipt')
        ts = prints['exchange'].to_numpy()
        tape = (ts - start * SECOND, 100 * prints['price'].to_numpy(), prints['size'].to_numpy(),
                prints['direction'].to_numpy(), midpoint(*sample_book(exchange_frame, ts + 5 * SECOND, STEP)))
        if collect_blocks:
            block_time = start // BLOCK_SECONDS
            if block_time not in blocks:
                blocks[block_time] = {key: np.zeros(len(METRICS)) for key in settings}
            block = blocks[block_time]
        for key in settings:
            name, width, protective, routine, delay, rest, touch = key
            metrics = protective_replay(centers[name], observed, exchange, tape, outcome,
                                        protective * 1000 // STEP, True, delay * 1000 // STEP,
                                        touch, half_width=width / 2, step=STEP, spread_histogram=spreads[key],
                                        routine_interval=routine * 1000, minimum_rest=rest * 1000)
            totals[key] += metrics
            if collect_blocks:
                block[key] += metrics
    return totals, spreads, seen, shared_checks, vwap_checks, blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    parser.add_argument('--latency-sweep', action='store_true',
                        help='Compare 4¢ VWAP and midpoint quotes with longer command delays')
    args = parser.parse_args()
    settings = SWEEP_SETTINGS if args.latency_sweep else SETTINGS
    days = [date(2026, 8, 18) + timedelta(days=n) for n in range(4)]
    refs = [days[0] - timedelta(days=1)] + days
    model = FairValue(load_chainlink(args.cache, 'chainlink_streams', refs),
                      load_chainlink(args.cache, 'chainlink_streams_twap60s', refs))
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    all_totals = {key: np.zeros(len(METRICS)) for key in settings}
    all_spreads = {key: np.zeros(100, dtype=np.int64) for key in settings}
    all_blocks = {}
    daily = []
    markets_seen = all_shared = all_vwap = 0
    for day in days:
        totals, spreads, seen, shared, vwap, blocks = run_day(
            args.cache, day, markets.filter(pl.col('start_time').dt.date() == day), model, settings, args.latency_sweep)
        markets_seen += seen
        all_shared += shared
        all_vwap += vwap
        all_blocks.update(blocks)
        for key, values in totals.items():
            all_totals[key] += values
            all_spreads[key] += spreads[key]
        daily.extend({'day_utc': str(day), **row} for row in results(totals, spreads, seen, 100 * vwap / shared))
        print(f'{day}: compared low-latency VWAP-midpoint quotes on {seen} markets', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = list(results(all_totals, all_spreads, markets_seen, 100 * all_vwap / all_shared))
    filename = 'vwap-mid-latency-sweep' if args.latency_sweep else 'vwap-mid-quoting'
    if args.latency_sweep:
        add_block_intervals(summary, all_blocks, daily)
    write_csv(args.output / f'{filename}.csv', summary)
    write_csv(args.output / f'{filename}-daily.csv', daily)


if __name__ == '__main__':
    main()
