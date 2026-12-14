"""Compare one-cent quote improvement with the BTC five-minute replay baseline."""

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from backtest_btc5m import (
    SECOND,
    STOP_SECOND,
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


SETTINGS = (
    ('baseline', -1.0, False),
    ('improve when feasible', 0.0, False),
    ('improve with 1 cent cushion', 1.0, False),
    ('quote only when improving with 1 cent cushion', 1.0, True),
)


def inside_grid(bid, ask):
    two_sided = np.isfinite(midpoint(bid, ask))
    bid_cents, ask_cents = 100 * bid, 100 * ask
    inside_bid = np.floor(bid_cents + 1e-7) + 1
    inside_ask = np.ceil(ask_cents - 1e-7) - 1
    return (
        np.where(two_sided & (inside_bid < ask_cents - 1e-7) & (inside_bid <= 99), inside_bid, -1).astype(int),
        np.where(two_sided & (inside_ask > bid_cents + 1e-7) & (inside_ask >= 1), inside_ask, -1).astype(int),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    args = parser.parse_args()
    days = [date(2026, 8, 18) + timedelta(days=n) for n in range(4)]
    reference_days = [days[0] - timedelta(days=1)] + days
    raw = load_chainlink(args.cache, 'chainlink_streams', reference_days)
    model = FairValue(raw, load_chainlink(args.cache, 'chainlink_streams_twap60s', reference_days))
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    zero = np.zeros(WINDOW)
    variants = [(label, edge, gated, touch) for label, edge, gated in SETTINGS for touch in (False, True)]
    totals = {variant: np.zeros(6) for variant in variants}
    clock = {'two_sided_seconds': 0, 'inside_grid_seconds': 0, 'inside_order_candidates': 0,
             'inside_order_candidates_still_ahead_at_250ms': 0}
    inter_trade = []
    distinct_inter_trade = []
    trade_receive = []
    baseline_fill_waits = []
    covered_starts = []
    lag = 250_000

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
            exchange = books['exchange', start]
            decisions = start * SECOND + np.arange(WINDOW) * SECOND
            observed = sample_book(books['receipt', start], decisions)
            arrivals = sample_book(exchange, decisions + lag)
            buy, sell = inside_grid(*observed)
            active = np.isfinite(fair) & (np.arange(WINDOW) < STOP_SECOND)
            clock['two_sided_seconds'] += np.count_nonzero(active & np.isfinite(midpoint(*observed)))
            clock['inside_grid_seconds'] += np.count_nonzero(active & ((buy > 0) | (sell > 0)))
            for candidates in (buy, sell):
                clock['inside_order_candidates'] += np.count_nonzero(active & (candidates > 0))
                still_inside = (candidates > 100 * arrivals[0] + 1e-7) & (candidates < 100 * arrivals[1] - 1e-7)
                clock['inside_order_candidates_still_ahead_at_250ms'] += np.count_nonzero(active & still_inside)

            prints = trades[start,].sort('exchange', 'receipt')
            timestamps = prints['exchange'].to_numpy()
            relative = timestamps - start * SECOND
            examined = relative < STOP_SECOND * SECOND
            inter_trade.append(np.diff(timestamps[examined]) / 1000)
            distinct_inter_trade.append(np.diff(np.unique(timestamps[examined])) / 1000)
            trade_receive.append((prints['receipt'].to_numpy()[examined] - timestamps[examined]) / 1000)
            covered_starts.append(start)
            tape = (relative, 100 * prints['price'].to_numpy(), prints['size'].to_numpy(),
                    prints['direction'].to_numpy(), midpoint(*sample_book(exchange, timestamps - 1)),
                    midpoint(*sample_book(exchange, timestamps + 5 * SECOND)))
            for variant in variants:
                label, edge, gated, touch = variant
                policy = None if edge < 0 else (buy, sell, edge, gated)
                fills = np.zeros((len(timestamps), 4))
                metrics, _ = replay(fair, (zero, zero, zero), observed, arrivals, tape, outcome, 4, lag, touch,
                                    fill_log=fills, improvement=policy)
                pnl, bought, sold, _, _, marked, markout, _, _ = metrics
                if label == 'baseline' and not touch:
                    baseline_fill_waits.append(fills[fills[:, 0] != 0, 3] / 1000)
                signed = fills[fills[:, 2] == 1, 0]
                limits = fills[fills[:, 2] == 1, 1]
                totals[variant] += (pnl, bought + sold, markout, marked, np.abs(signed).sum(),
                                    np.sum(signed * (outcome - limits)))
        print(f'{day}: price improvement replay complete', flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'price-improvement.csv', [
        {'policy': label, 'fill_rule': 'touch' if touch else 'trade_through', 'shares': shares,
         'pnl': pnl, 'pnl_c_per_share': 100 * pnl / shares, 'markout_c_per_share': 100 * markout / marked,
         'improved_at_arrival_shares': improved, 'improved_at_arrival_pnl': improved_pnl,
         'improved_at_arrival_pnl_c_per_share': 100 * improved_pnl / improved if improved else ''}
        for (label, _, _, touch), (pnl, shares, markout, marked, improved, improved_pnl) in totals.items()
    ])

    obs, receipts, _ = raw
    starts = np.asarray(covered_starts)
    referenced = np.isin((obs // WINDOW) * WINDOW, starts) & (obs % WINDOW < STOP_SECOND)
    next_decision = ((receipts[referenced] + SECOND - 1) // SECOND) * SECOND
    metrics = {
        'trade event to PMData capture': np.concatenate(trade_receive),
        'gap between executed Up trades': np.concatenate(inter_trade),
        'gap between distinct Up trade timestamps': np.concatenate(distinct_inter_trade),
        'Chainlink observation to PMData capture': (receipts[referenced] - obs[referenced] * SECOND) / 1000,
        'Chainlink observation to first possible simulated order arrival':
            (next_decision + lag - obs[referenced] * SECOND) / 1000,
        'baseline simulated order arrival to fill print': np.concatenate(baseline_fill_waits),
    }
    write_csv(args.output / 'replay-latency.csv', [
        {'sample': label, 'count': len(values), 'p50_ms': np.median(values), 'p90_ms': np.quantile(values, 0.9)}
        for label, values in metrics.items()
    ])
    write_csv(args.output / 'price-improvement-opportunities.csv', [clock])


if __name__ == '__main__':
    main()
