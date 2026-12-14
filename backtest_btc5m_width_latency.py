"""Replay the same protective hybrid across three target widths and several command delays."""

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
    SELF_CROSS_REJECTIONS,
    protective_replay,
)


STEP = 10_000
PROTECTION_TICKS = 50_000 // STEP
GRID = np.arange(0, WINDOW * SECOND, STEP)
WIDTHS = (('tighter', 2), ('normal', 4), ('wider', 8))
DELAYS_MS = (250, 100, 50, 10)
SETTINGS = [(name, width, delay, touch) for name, width in WIDTHS for delay in DELAYS_MS for touch in (False, True)]


def results(totals, spreads, markets):
    for key, metrics in totals.items():
        name, width, delay, touch = key
        histogram = spreads[key]
        both_live = int(histogram.sum())
        median_width = int(np.searchsorted(histogram.cumsum(), (both_live + 1) // 2)) if both_live else ''
        shares = metrics[FILLED]
        yield {'variant': name, 'target_spread_c': width, 'command_delay_ms': delay,
               'fill_rule': 'touch' if touch else 'trade_through', 'markets': markets,
               'median_live_two_sided_spread_c': median_width, 'filled_shares': shares, 'pnl': metrics[PNL],
               'pnl_c_per_share': 100 * metrics[PNL] / shares if shares else '',
               'markout_5s_c_per_share': 100 * metrics[MARKOUT] / metrics[MARKED] if metrics[MARKED] else '',
               'outside_theo_quote_pct': 100 * metrics[OUTSIDE_THEO_TICKS] / metrics[RESTING_TICKS] if metrics[RESTING_TICKS] else '',
               'at_or_ahead_of_best_quote_pct': 100 * metrics[AT_BEST_TICKS] / metrics[COMPARABLE_TICKS] if metrics[COMPARABLE_TICKS] else '',
               'post_attempts': int(metrics[POSTS]), 'self_cross_rejections': int(metrics[SELF_CROSS_REJECTIONS])}


def run_day(cache, day, markets, model):
    books = load_books(cache, day, STEP).partition_by(['clock', 'start'], as_dict=True)
    trades = load_trades(cache, day).partition_by('start', as_dict=True)
    totals = {key: np.zeros(len(METRICS)) for key in SETTINGS}
    spreads = {key: np.zeros(100, dtype=np.int64) for key in SETTINGS}
    seen = 0
    for row in markets.iter_rows(named=True):
        start = int(row['start_time'].timestamp())
        if ('receipt', start) not in books or ('exchange', start) not in books or (start,) not in trades:
            continue
        fair, _ = model.probabilities(start, STEP)
        if not np.isfinite(fair[::SECOND // STEP]).any():
            continue
        seen += 1
        outcome = int(row['winning_outcome'] == 'yes')
        times = start * SECOND + GRID
        observed = sample_book(books['receipt', start], times, STEP)
        exchange_frame = books['exchange', start]
        exchange = sample_book(exchange_frame, times, STEP)
        prints = trades[start,].sort('exchange', 'receipt')
        ts = prints['exchange'].to_numpy()
        tape = (ts - start * SECOND, 100 * prints['price'].to_numpy(), prints['size'].to_numpy(),
                prints['direction'].to_numpy(), midpoint(*sample_book(exchange_frame, ts + 5 * SECOND, STEP)))
        for key in SETTINGS:
            _, width, delay, touch = key
            totals[key] += protective_replay(fair, observed, exchange, tape, outcome, PROTECTION_TICKS,
                                             True, delay * 1000 // STEP, touch,
                                             half_width=width / 2, step=STEP, spread_histogram=spreads[key])
    return totals, spreads, seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    args = parser.parse_args()
    days = [date(2026, 8, 18) + timedelta(days=n) for n in range(4)]
    refs = [days[0] - timedelta(days=1)] + days
    model = FairValue(load_chainlink(args.cache, 'chainlink_streams', refs),
                      load_chainlink(args.cache, 'chainlink_streams_twap60s', refs))
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    all_totals = {key: np.zeros(len(METRICS)) for key in SETTINGS}
    all_spreads = {key: np.zeros(100, dtype=np.int64) for key in SETTINGS}
    daily = []
    seen = 0
    for day in days:
        totals, spreads, markets_seen = run_day(cache=args.cache, day=day,
                                               markets=markets.filter(pl.col('start_time').dt.date() == day), model=model)
        seen += markets_seen
        for key, values in totals.items():
            all_totals[key] += values
            all_spreads[key] += spreads[key]
        daily.extend({'day_utc': str(day), **row} for row in results(totals, spreads, markets_seen))
        print(f'{day}: width and delay sweep finished on {markets_seen} markets', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'width-latency-sweep.csv', list(results(all_totals, all_spreads, seen)))
    write_csv(args.output / 'width-latency-daily.csv', daily)


if __name__ == '__main__':
    main()
