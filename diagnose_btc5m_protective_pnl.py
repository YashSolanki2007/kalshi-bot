"""Reconcile protective quote P&L by closed trades, held inventory, and fill markouts."""

import argparse
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from backtest_btc5m import SECOND, FairValue, data_file, load_books, load_chainlink, load_trades, midpoint, sample_book, write_csv
from backtest_btc5m_protective_quotes import (
    COMMAND_DELAYS_MS,
    END_INVENTORY,
    FILLED,
    GRID,
    PNL,
    POLICIES,
    STEP,
    STOP_TICK,
    protective_replay,
)
from diagnose_btc5m import ATTRIBUTION, split_inventory_pnl


INVENTORY_STATS = (
    'matched_shares', 'matched_pnl', 'held_shares', 'held_pnl', 'losing_held_shares',
    'filled_shares', 'pnl', 'exit_quote_available_shares', 'held_pnl_with_exit_quote', 'held_pnl_at_exit_quote',
)
RESIDUAL_STATS = (
    'marked_held_shares', 'entry_edge_at_order_request', 'held_pnl_before_fill_mid',
    'held_pnl_at_5s_mid', 'held_pnl_at_settlement_same_shares',
)


def fill_attribution(fill_trace, fair, times, before, after, outcome):
    available = (fill_trace[:, 0] != 0) & np.isfinite(before) & np.isfinite(after)
    fill_fair = fair[times[available] // STEP]
    indices = np.flatnonzero(available)[np.isfinite(fill_fair)]
    fill_fair = fill_fair[np.isfinite(fill_fair)]
    signed, paid, posted_fair = fill_trace[indices].T
    mid_before = before[indices]
    mid_after = after[indices]
    components = (posted_fair - paid, fill_fair - posted_fair, mid_before - fill_fair,
                  mid_after - mid_before, outcome - mid_after, outcome - paid)
    return np.array([np.abs(signed).sum(), *(np.dot(signed, x) for x in components)])


def inventory_attribution(fill_trace, metrics, outcome, exit_bid, exit_ask):
    matched, matched_pnl, held, held_pnl = split_inventory_pnl(fill_trace[:, :2], outcome)
    if not (np.isclose(matched_pnl + held_pnl, metrics[PNL]) and np.isclose(2 * matched + held, metrics[FILLED])):
        raise ValueError('Matched trades and residual inventory do not reconcile with the replay')
    position = metrics[END_INVENTORY]
    lost = held if (position > 0 and outcome == 0) or (position < 0 and outcome == 1) else 0.0
    exit_price = exit_bid if position > 0 else exit_ask
    has_quote = (position > 0 and 0 < exit_price <= 1) or (position < 0 and 0 <= exit_price < 1)
    return (matched, matched_pnl, held, held_pnl, lost, metrics[FILLED], metrics[PNL],
            held if has_quote else 0.0, held_pnl if has_quote else 0.0,
            held_pnl + position * (exit_price - outcome) if has_quote else 0.0)


def residual_fill_marks(fill_trace, position, outcome, held_pnl, before, after):
    if abs(position) < 1e-8:
        return np.zeros(len(RESIDUAL_STATS))
    side = np.sign(position)
    # FIFO leaves the most recent fills on the side of the terminal net position.
    newest = np.flatnonzero(side * fill_trace[:, 0] > 0)[::-1]
    amounts = np.abs(fill_trace[newest, 0])
    newer_shares = np.r_[0, np.cumsum(amounts[:-1])]
    residual = np.minimum(amounts, np.maximum(0, abs(position) - newer_shares))
    np.testing.assert_allclose(np.dot(side * residual, outcome - fill_trace[newest, 1]), held_pnl, atol=1e-8)
    marked = np.isfinite(before[newest]) & np.isfinite(after[newest]) & (residual > 0)
    indices = newest[marked]
    signed = side * residual[marked]
    cost, posted_fair = fill_trace[indices, 1:].T
    return np.array([np.abs(signed).sum(), *(np.dot(signed, value - cost)
                                            for value in (posted_fair, before[indices], after[indices], outcome))])


def run_day(cache, day, markets, model):
    books = load_books(cache, day, STEP).partition_by(['clock', 'start'], as_dict=True)
    trades = load_trades(cache, day).partition_by('start', as_dict=True)
    inventory_totals = defaultdict(lambda: np.zeros(len(INVENTORY_STATS)))
    fill_totals = defaultdict(lambda: np.zeros(len(ATTRIBUTION) + 1))
    residual_totals = defaultdict(lambda: np.zeros(len(RESIDUAL_STATS)))
    count = 0
    for market in markets.iter_rows(named=True):
        start = int(market['start_time'].timestamp())
        if ('receipt', start) not in books or ('exchange', start) not in books or (start,) not in trades:
            continue
        fair, _ = model.probabilities(start, STEP)
        if not np.isfinite(fair[::SECOND // STEP]).any():
            continue
        count += 1
        outcome = int(market['winning_outcome'] == 'yes')
        grid = start * SECOND + GRID
        observed = sample_book(books['receipt', start], grid, STEP)
        exchange_frame = books['exchange', start]
        exchange = sample_book(exchange_frame, grid, STEP)
        prints = trades[start,].sort('exchange', 'receipt')
        timestamps = prints['exchange'].to_numpy()
        times = timestamps - start * SECOND
        before = midpoint(*sample_book(exchange_frame, timestamps - 1, STEP))
        after = midpoint(*sample_book(exchange_frame, timestamps + 5 * SECOND, STEP))
        tape = (times, 100 * prints['price'].to_numpy(), prints['size'].to_numpy(),
                prints['direction'].to_numpy(), after)
        trace = np.zeros((len(times), 3))
        for delay in COMMAND_DELAYS_MS:
            lag = delay * 1000 // STEP
            exit_bid, exit_ask = (side[STOP_TICK + lag] for side in exchange)
            for policy, (check_ticks, routine) in POLICIES.items():
                for touch in (False, True):
                    key = (delay, policy, touch)
                    trace.fill(0)
                    metrics = protective_replay(fair, observed, exchange, tape, outcome, check_ticks, routine,
                                                lag, touch, trace)
                    inventory = inventory_attribution(trace, metrics, outcome, exit_bid, exit_ask)
                    inventory_totals[key] += inventory
                    fill_totals[key] += fill_attribution(trace, fair, times, before, after, outcome)
                    residual_totals[key] += residual_fill_marks(trace, metrics[END_INVENTORY], outcome,
                                                               inventory[3], before, after)
    return count, inventory_totals, fill_totals, residual_totals


def configuration(key):
    delay, policy, touch = key
    return {'command_delay_ms': delay, 'policy': policy, 'fill_rule': 'touch' if touch else 'trade_through'}


def inventory_rows(totals):
    for key, record in totals.items():
        yield {**configuration(key), **dict(zip(INVENTORY_STATS, record))}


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
    all_inventory = defaultdict(lambda: np.zeros(len(INVENTORY_STATS)))
    all_fills = defaultdict(lambda: np.zeros(len(ATTRIBUTION) + 1))
    all_residual = defaultdict(lambda: np.zeros(len(RESIDUAL_STATS)))
    daily = []
    for day in days:
        count, inventory, fills, residual = run_day(
            args.cache, day, markets.filter(pl.col('start_time').dt.date() == day), model)
        for key, v in inventory.items():
            all_inventory[key] += v
        for key, v in fills.items():
            all_fills[key] += v
        for key, v in residual.items():
            all_residual[key] += v
        daily.extend({'day_utc': str(day), **row} for row in inventory_rows(inventory))
        print(f'{day}: reconciled the protective quote P&L on {count} markets', flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'protective-quote-inventory.csv', list(inventory_rows(all_inventory)))
    write_csv(args.output / 'protective-quote-inventory-daily.csv', daily)
    components = []
    for key, v in all_fills.items():
        np.testing.assert_allclose(v[1:-1].sum(), v[-1], atol=1e-8)
        for label, value in zip(ATTRIBUTION, v[1:]):
            components.append({**configuration(key), 'component': label, 'covered_shares': v[0], 'dollars': value,
                               'cents_per_share': 100 * value / v[0]})
    write_csv(args.output / 'protective-quote-fill-attribution.csv', components)
    write_csv(args.output / 'protective-quote-residual-markout.csv', [
        {**configuration(key), **dict(zip(RESIDUAL_STATS, v))} for key, v in all_residual.items()
    ])


if __name__ == '__main__':
    main()
