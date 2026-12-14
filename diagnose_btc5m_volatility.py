"""Isolate volatility, pricing center, and which fills lose on the faster BTC replay."""

import argparse
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from backtest_btc5m import (
    BOOK_STEP,
    CALIBRATION_TIMES,
    SECOND,
    WINDOW,
    FairValue,
    data_file,
    load_books,
    load_chainlink,
    load_trades,
    midpoint,
    replay,
    sample_book,
    write_csv,
)
from diagnose_btc5m import ATTRIBUTION

STEP = BOOK_STEP
ORDER_LAG = BOOK_STEP
SPOT_DELAY = 500_000
BASELINE = '15 min'
VOLATILITY = {
    BASELINE: ((900,), 1.0),
    '3 min': ((180,), 1.0),
    '1 min': ((60,), 1.0),
    '1 and 15 min variance blend': ((60, 900), 1.0),
    '15 min × 0.5': ((900,), 0.5),
    '15 min × 0.75': ((900,), 0.75),
    '15 min × 1.25': ((900,), 1.25),
    '15 min × 1.5': ((900,), 1.5),
    '15 min × 2': ((900,), 2.0),
}
CENTERS = ('15 min (shared book support)', 'Book midpoint (shared book support)')
GRID = np.arange(0, WINDOW * SECOND, STEP)


def diagnose_fills(tape, fill_log, start, exchange, outcome, side_groups, execution_groups):
    relative, trade_price, _, _, _, after = tape
    selected = fill_log[:, 0] != 0
    signed = fill_log[selected, 0]
    limit = fill_log[selected, 1]
    placement = relative[selected] - fill_log[selected, 3].astype(np.int64)
    bid, ask = sample_book(exchange, start * SECOND + placement)
    same_side_best = np.where(signed > 0, bid, ask)
    gap = (limit - same_side_best) * np.sign(signed)
    valid = np.isfinite(midpoint(bid, ask))
    crossed_quote = (limit - trade_price[selected] / 100) * np.sign(signed) > 1e-9
    share_pnl = signed * (outcome - limit)
    mid_after = after[selected]
    marked = np.isfinite(mid_after)
    markout = signed * (mid_after - limit)
    for groups, masks in (
        (side_groups, {'inside at placement': valid & (gap > 1e-9),
                       'at best at placement': valid & (np.abs(gap) <= 1e-9),
                       'behind best at placement': valid & (gap < -1e-9),
                       'no two-sided book at placement': ~valid}),
        (execution_groups, {'trade beyond quote': crossed_quote, 'trade at quote': ~crossed_quote}),
    ):
        for group, mask in masks.items():
            groups[group] += (np.count_nonzero(mask), np.abs(signed[mask]).sum(), share_pnl[mask].sum(),
                              np.abs(signed[mask & marked]).sum(), markout[mask & marked].sum())


def run_day(cache, day, markets, model):
    books = load_books(cache, day).partition_by(['clock', 'start'], as_dict=True)
    trades = load_trades(cache, day).partition_by('start', as_dict=True)
    quote_models = (*VOLATILITY, *CENTERS)
    totals = {(name, touch): np.zeros(6) for name in quote_models for touch in (False, True)}
    scores = defaultdict(lambda: np.zeros(3))
    side_groups = {touch: defaultdict(lambda: np.zeros(5)) for touch in (False, True)}
    execution_groups = {touch: defaultdict(lambda: np.zeros(5)) for touch in (False, True)}
    attribution = np.zeros(len(ATTRIBUTION) + 1)
    neutral = (np.zeros(len(GRID)),) * 3
    seen = 0
    for market in markets.iter_rows(named=True):
        start = int(market['start_time'].timestamp())
        if ('receipt', start) not in books or ('exchange', start) not in books or (start,) not in trades:
            continue
        fair = {name: model.probabilities(start, STEP, windows, scale)[0]
                for name, (windows, scale) in VOLATILITY.items()}
        if not np.isfinite(fair[BASELINE][::SECOND // STEP]).any():
            continue
        seen += 1
        outcome = int(market['winning_outcome'] == 'yes')
        exchange = books['exchange', start]
        times = start * SECOND + GRID
        observed = sample_book(books['receipt', start], times)
        arrivals = sample_book(exchange, times + ORDER_LAG)
        book_mid = midpoint(*observed)
        shared = np.isfinite(book_mid) & np.isfinite(fair[BASELINE])
        fair[CENTERS[0]] = np.where(shared, fair[BASELINE], np.nan)
        fair[CENTERS[1]] = np.where(shared, book_mid, np.nan)
        for second in CALIBRATION_TIMES:
            i = second * SECOND // STEP
            if shared[i]:
                for label in (*VOLATILITY, CENTERS[1]):
                    estimate = fair[label][i]
                    scores[label, second] += (1, (estimate - outcome) ** 2, int(estimate >= .5) == outcome)

        prints = trades[start,].sort('exchange', 'receipt')
        print_times = prints['exchange'].to_numpy()
        tape = (print_times - start * SECOND, 100 * prints['price'].to_numpy(), prints['size'].to_numpy(),
                prints['direction'].to_numpy(), midpoint(*sample_book(exchange, print_times - 1)),
                midpoint(*sample_book(exchange, print_times + 5 * SECOND)))
        for name, center in fair.items():
            for touch in (False, True):
                fill_log = np.zeros((len(print_times), 4)) if name == BASELINE else None
                record_attribution = attribution if name == BASELINE and not touch else None
                metrics, _ = replay(center, neutral, observed, arrivals, tape, outcome, 4, ORDER_LAG, touch,
                                    attribution=record_attribution, fill_log=fill_log, decision_step=STEP)
                pnl, bought, sold, _, _, marked, markout, _, _ = metrics
                if fill_log is not None:
                    diagnose_fills(tape, fill_log, start, exchange, outcome, side_groups[touch], execution_groups[touch])
                totals[name, touch] += (1, bought + sold > 0, bought + sold, pnl, marked, markout)
    return seen, totals, scores, side_groups, execution_groups, attribution


def summarize(totals):
    for (name, touch), (n, active, shares, pnl, mark_shares, markout) in totals.items():
        yield {'model': name, 'fill_rule': 'touch' if touch else 'trade_through', 'markets': int(n),
               'active_markets': int(active), 'filled_shares': shares, 'pnl': pnl, 'pnl_c_per_share': 100 * pnl / shares,
               'markout_5s_c_per_share': 100 * markout / mark_shares}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    args = parser.parse_args()
    days = [date(2026, 8, 18) + timedelta(days=n) for n in range(4)]
    refs = [days[0] - timedelta(days=1)] + days
    observation, _, price = load_chainlink(args.cache, 'chainlink_streams', refs)
    twap = load_chainlink(args.cache, 'chainlink_streams_twap60s', refs)
    model = FairValue((observation, observation * SECOND + SPOT_DELAY, price), twap)
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    totals = defaultdict(lambda: np.zeros(6))
    scores = defaultdict(lambda: np.zeros(3))
    groups = defaultdict(lambda: np.zeros(5))
    attribution = np.zeros(len(ATTRIBUTION) + 1)
    daily = []
    for day in days:
        seen, day_totals, day_scores, sides, executions, day_attribution = run_day(
            args.cache, day, markets.filter(pl.col('start_time').dt.date() == day), model)
        for name, values in day_totals.items():
            totals[name] += values
        for key, values in day_scores.items():
            scores[key] += values
        for classification, categories in [('position at placement', sides), ('print relative to limit', executions)]:
            for touch, buckets in categories.items():
                for bucket, values in buckets.items():
                    groups[classification, touch, bucket] += values
        attribution += day_attribution
        daily.extend({'day_utc': str(day), **row} for row in summarize(day_totals))
        print(f'{day}: volatility and fill cohorts replayed on {seen} markets', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'volatility-sensitivity.csv', list(summarize(totals)))
    write_csv(args.output / 'volatility-sensitivity-daily.csv', daily)
    write_csv(args.output / 'volatility-calibration.csv', [
        {'model': name, 'elapsed_s': elapsed, 'markets': int(n), 'accuracy': right / n, 'brier': brier / n}
        for (name, elapsed), (n, brier, right) in scores.items()
    ])
    write_csv(args.output / 'fast-replay-fill-cohorts.csv', [
        {'classification': classification, 'fill_rule': 'touch' if touch else 'trade_through', 'cohort': cohort,
         'fill_events': int(fills), 'filled_shares': shares, 'settlement_pnl': pnl,
         'pnl_c_per_share': 100 * pnl / shares if shares else '',
         'markout_5s_c_per_share': 100 * markout / marked if marked else ''}
        for (classification, touch, cohort), (fills, shares, pnl, marked, markout) in groups.items()
    ])
    assert np.isclose(attribution[1:-1].sum(), attribution[-1])
    write_csv(args.output / 'fast-replay-attribution.csv', [
        {'component': name, 'covered_shares': attribution[0], 'dollars': value,
         'cents_per_share': 100 * value / attribution[0]}
        for name, value in zip(ATTRIBUTION, attribution[1:])
    ])


if __name__ == '__main__':
    main()
