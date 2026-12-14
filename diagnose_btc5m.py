"""Measure directional accuracy and attribute the BTC five-minute maker replay loss."""

import argparse
from collections import deque
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from backtest_btc5m import (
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


CHECKPOINTS = (5, 30, 120, 240, 285)
ATTRIBUTION = (
    'edge_at_quote',
    'fair_value_change_until_fill',
    'book_mid_minus_fair_at_fill',
    'book_mid_move_next_5s',
    'settlement_minus_5s_mid',
    'settlement_pnl',
)


def split_inventory_pnl(fill_log, outcome):
    open_lots = deque()
    matched_shares = matched_pnl = 0.0
    for signed_fill, price in fill_log[fill_log[:, 0] != 0]:
        fill_side = 1 if signed_fill > 0 else -1
        remaining = abs(signed_fill)
        while open_lots and open_lots[0][0] != fill_side and remaining > 1e-8:
            side, quantity, entry = open_lots.popleft()
            paired = min(quantity, remaining)
            matched_shares += paired
            matched_pnl += side * paired * (price - entry)
            remaining -= paired
            if quantity - paired > 1e-8:
                open_lots.appendleft((side, quantity - paired, entry))
        if remaining > 1e-8:
            open_lots.append((fill_side, remaining, price))
    held_shares = sum(quantity for _, quantity, _ in open_lots)
    held_pnl = sum(side * quantity * (outcome - entry) for side, quantity, entry in open_lots)
    return matched_shares, matched_pnl, held_shares, held_pnl


def score_forecasts(forecasts):
    result = []
    for second in CHECKPOINTS:
        for label, shared in [('fair: all model forecasts', False), ('fair: shared sample', True),
                              ('book midpoint: shared sample', True)]:
            timestamp_rows = [row for row in forecasts if row[0] == second]
            eligible = [row for row in timestamp_rows if np.isfinite(row[2]) and (not shared or np.isfinite(row[3]))]
            if not eligible:
                continue
            outcome = np.array([row[1] for row in eligible])
            prediction = np.array([row[3 if label.startswith('book') else 2] for row in eligible])
            correct = (prediction >= 0.5) == outcome
            result.append({'elapsed_s': second, 'forecast': label, 'markets': len(eligible),
                           'correct': int(correct.sum()), 'ties': int((prediction == 0.5).sum()),
                           'accuracy': correct.mean(), 'brier': ((prediction - outcome)**2).mean()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    args = parser.parse_args()
    days = [date(2026, 8, 18) + timedelta(days=n) for n in range(4)]
    reference_days = [days[0] - timedelta(days=1)] + days
    model = FairValue(load_chainlink(args.cache, 'chainlink_streams', reference_days),
                      load_chainlink(args.cache, 'chainlink_streams_twap60s', reference_days))
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    zero = np.zeros(WINDOW)
    neutral = (zero, zero, zero)
    settings = [(label, width, lag) for label in ('Chainlink (shared)', 'Book midpoint (shared)')
                for width in (2, 4, 6, 10, 16) for lag in (0, 250_000, SECOND)]
    settings.append(('Original Chainlink', 4, 250_000))
    totals = {setting: np.zeros(4) for setting in settings}
    forecast_rows = []
    attribution = np.zeros(len(ATTRIBUTION) + 1)
    inventory_rows = []

    for day in days:
        books = load_books(args.cache, day).partition_by(['clock', 'start'], as_dict=True)
        trades = load_trades(args.cache, day).partition_by('start', as_dict=True)
        for market in markets.filter(pl.col('start_time').dt.date() == day).iter_rows(named=True):
            start = int(market['start_time'].timestamp())
            if (start,) not in trades or ('receipt', start) not in books or ('exchange', start) not in books:
                continue
            fair, _ = model.probabilities(start)
            if not np.isfinite(fair).any():
                continue
            outcome = int(market['winning_outcome'] == 'yes')
            decision_times = start * SECOND + np.arange(WINDOW) * SECOND
            observed = sample_book(books['receipt', start], decision_times)
            book_mid = midpoint(*observed)
            for second in CHECKPOINTS:
                forecast_rows.append((second, outcome, fair[second], book_mid[second]))

            exchange = books['exchange', start]
            arrivals = {lag: sample_book(exchange, decision_times + lag) for lag in (0, 250_000, SECOND)}
            prints = trades[start,].sort('exchange', 'receipt')
            print_times = prints['exchange'].to_numpy()
            tape = (print_times - start * SECOND, 100 * prints['price'].to_numpy(), prints['size'].to_numpy(),
                    prints['direction'].to_numpy(), midpoint(*sample_book(exchange, print_times - 1)),
                    midpoint(*sample_book(exchange, print_times + 5 * SECOND)))
            shared = np.isfinite(book_mid) & np.isfinite(fair)
            centers = {'Chainlink (shared)': np.where(shared, fair, np.nan),
                       'Book midpoint (shared)': np.where(shared, book_mid, np.nan),
                       'Original Chainlink': fair}
            for setting in settings:
                label, width, lag = setting
                if label == 'Original Chainlink':
                    fill_log = np.zeros((len(print_times), 2))
                    metrics, _ = replay(centers[label], neutral, observed, arrivals[lag], tape, outcome,
                                        width, lag, False, attribution, fill_log)
                    matched_shares, matched_pnl, held_shares, held_pnl = split_inventory_pnl(fill_log, outcome)
                    if not (np.isclose(matched_pnl + held_pnl, metrics[0])
                            and np.isclose(2 * matched_shares + held_shares, metrics[1] + metrics[2])):
                        raise ValueError(f'Inventory attribution failed for {market["market_slug"]}')
                    inventory_rows.append({'day_utc': str(day), 'market': market['market_slug'],
                                           'matched_shares': matched_shares, 'matched_pnl': matched_pnl,
                                           'held_shares': held_shares, 'held_pnl': held_pnl})
                else:
                    metrics, _ = replay(centers[label], neutral, observed, arrivals[lag], tape, outcome,
                                        width, lag, False)
                pnl, bought, sold, _, _, markout_shares, markout, _, _ = metrics
                totals[setting] += (pnl, bought + sold, markout, markout_shares)
        print(f'{day}: forecast and execution diagnostics complete', flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'diagnosis-accuracy.csv', score_forecasts(forecast_rows))
    write_csv(args.output / 'diagnosis-inventory.csv', inventory_rows)
    write_csv(args.output / 'diagnosis-pricing.csv', [
        {'center': label, 'target_width_c': width, 'latency_ms': lag // 1000,
         'shares': shares, 'pnl': pnl, 'pnl_c_per_share': 100 * pnl / shares,
         'markout_5s_c_per_share': 100 * markout / markout_shares}
        for (label, width, lag), (pnl, shares, markout, markout_shares) in totals.items()
    ])
    shares = attribution[0]
    if not np.isclose(attribution[1:-1].sum(), attribution[-1]):
        raise ValueError('The attribution components do not add up to realized P&L')
    write_csv(args.output / 'diagnosis-attribution.csv', [
        {'component': component, 'shares': shares, 'dollars': dollars, 'cents_per_share': 100 * dollars / shares}
        for component, dollars in zip(ATTRIBUTION, attribution[1:])
    ])


if __name__ == '__main__':
    main()
