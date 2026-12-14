"""Test whether trade VWAP changes are useful as triggers to reevaluate resting quotes."""

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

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


STEP = 50_000
ORDER_LAG = 250_000
MIN_STEPS = ORDER_LAG // STEP
STOP = STOP_SECOND * SECOND // STEP
GRID = np.arange(0, WINDOW * SECOND, STEP)
SETTINGS = (
    ('fixed', 250, 0.0), ('fixed', 850, 0.0), ('fixed', 1_000, 0.0),
    ('fixed', 1_200, 0.0), ('fixed', 2_000, 0.0),
    ('vwap', 1_000, 0.5), ('vwap', 1_000, 1.0), ('vwap', 1_000, 2.0),
    ('vwap', 2_000, 0.5), ('vwap', 2_000, 1.0), ('vwap', 2_000, 2.0),
    ('vwap', 0, 1.0), ('vwap_or_fair', 2_000, 1.0), ('fair_only', 2_000, 0.0),
)


def rolling_vwap(trades, decision_times):
    received = trades.sort('receipt')
    receipts = received['receipt'].to_numpy()
    sizes = received['size'].to_numpy()
    prices = received['price'].to_numpy()
    left = np.searchsorted(receipts, decision_times - 5 * SECOND, side='right')
    right = np.searchsorted(receipts, decision_times, side='right')
    volume_sum = np.r_[0.0, np.cumsum(sizes)]
    value_sum = np.r_[0.0, np.cumsum(sizes * prices)]
    volume = volume_sum[right] - volume_sum[left]
    value = value_sum[right] - value_sum[left]
    return np.where(volume >= 50, value / np.maximum(1e-9, volume), np.nan), right


@njit
def triggered_schedule(vwap, trades_received, fair, heartbeat, threshold, use_vwap, use_fair):
    decisions = np.zeros(STOP // MIN_STEPS + 2, dtype=np.int64)
    count = 1
    signal_checks = 0
    last = 0
    for tick in range(MIN_STEPS, STOP - MIN_STEPS + 1):
        if tick - last < MIN_STEPS:
            continue
        validity_change = np.isfinite(fair[tick]) != np.isfinite(fair[last])
        deadline = heartbeat > 0 and tick - last >= heartbeat
        vwap_move = (use_vwap and trades_received[tick] > trades_received[last] and np.isfinite(vwap[tick])
                     and (not np.isfinite(vwap[last]) or abs(vwap[tick] - vwap[last]) >= threshold - 1e-9))
        fair_move = (use_fair and np.isfinite(fair[tick]) and np.isfinite(fair[last])
                     and abs(fair[tick] - fair[last]) >= .01 - 1e-9)
        if validity_change or deadline or vwap_move or fair_move:
            decisions[count] = tick
            count += 1
            signal_checks += (vwap_move or fair_move) and not deadline and not validity_change
            last = tick
    decisions[count] = STOP
    return decisions[:count + 1], signal_checks


def result_rows(totals):
    for (spot, setting, touch), totals_row in totals.items():
        (markets, checks, signal_checks, submits, cancels, fills, shares, pnl, marked, markout,
         spacing, intervals) = totals_row
        rule, heartbeat, threshold = setting
        yield {'btc_delay_ms': spot, 'policy': rule, 'heartbeat_ms': heartbeat, 'vwap_threshold_c': threshold,
               'fill_rule': 'touch' if touch else 'trade_through', 'markets': int(markets),
               'checks_per_market': checks / markets, 'signal_checks_per_market': signal_checks / markets,
               'mean_interval_ms': spacing / intervals / 1000,
               'submissions_per_market': submits / markets, 'resting_orders_canceled_per_market': cancels / markets,
               'fill_events': int(fills), 'filled_shares': shares, 'pnl': pnl,
               'pnl_c_per_share': 100 * pnl / shares if shares else '',
               'markout_5s_c_per_share': 100 * markout / marked if marked else ''}


def run_day(cache, day, markets, models):
    books = load_books(cache, day, STEP).partition_by(['clock', 'start'], as_dict=True)
    trades = load_trades(cache, day).partition_by('start', as_dict=True)
    totals = {(spot, setting, touch): np.zeros(12) for spot in models for setting in SETTINGS for touch in (False, True)}
    neutral = (np.zeros(len(GRID)),) * 3
    covered = 0
    for market in markets.iter_rows(named=True):
        start = int(market['start_time'].timestamp())
        if ('receipt', start) not in books or ('exchange', start) not in books or (start,) not in trades:
            continue
        fair_values = {spot: model.probabilities(start, STEP)[0] for spot, model in models.items()}
        if not np.isfinite(fair_values['recorded'][::SECOND // STEP]).any():
            continue
        covered += 1
        outcome = int(market['winning_outcome'] == 'yes')
        decisions_at = start * SECOND + GRID
        exchange = books['exchange', start]
        observed = sample_book(books['receipt', start], decisions_at, STEP)
        arrivals = sample_book(exchange, decisions_at + ORDER_LAG, STEP)
        trade_rows = trades[start,]
        vwap, received = rolling_vwap(trade_rows, decisions_at)
        ordered = trade_rows.sort('exchange', 'receipt')
        timestamps = ordered['exchange'].to_numpy()
        tape = (timestamps - start * SECOND, 100 * ordered['price'].to_numpy(), ordered['size'].to_numpy(),
                ordered['direction'].to_numpy(), midpoint(*sample_book(exchange, timestamps - 1, STEP)),
                midpoint(*sample_book(exchange, timestamps + 5 * SECOND, STEP)))
        for setting in SETTINGS:
            rule, heartbeat, threshold = setting
            for spot, fair in fair_values.items():
                steps = heartbeat * 1000 // STEP
                if rule == 'fixed':
                    schedule = np.r_[np.arange(0, STOP - MIN_STEPS + 1, steps), STOP]
                    signal_checks = 0
                else:
                    schedule, signal_checks = triggered_schedule(vwap, received, fair, steps, threshold / 100,
                                                                  rule != 'fair_only', rule != 'vwap')
                checks = len(schedule) - 1  # Exclude the mandatory final cancellation.
                for touch in (False, True):
                    orders = np.zeros(2, dtype=np.int64)
                    metrics, _ = replay(fair, neutral, observed, arrivals, tape, outcome, 4, ORDER_LAG, touch,
                                        decision_step=STEP, decision_indices=schedule, order_stats=orders)
                    pnl, bought, sold, fills, _, marked, markout, _, _ = metrics
                    totals[spot, setting, touch] += (1, checks, signal_checks, orders[1], orders[0], fills,
                                                     bought + sold, pnl, marked, markout, schedule[-1] * STEP, checks)
    return totals, covered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    args = parser.parse_args()
    days = [date(2026, 8, 18) + timedelta(days=n) for n in range(4)]
    reference_days = [days[0] - timedelta(days=1)] + days
    observation, receipt, price = load_chainlink(args.cache, 'chainlink_streams', reference_days)
    twap = load_chainlink(args.cache, 'chainlink_streams_twap60s', reference_days)
    models = {'recorded': FairValue((observation, receipt, price), twap),
              '500': FairValue((observation, observation * SECOND + 500_000, price), twap)}
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    totals = {(spot, setting, touch): np.zeros(12) for spot in models for setting in SETTINGS for touch in (False, True)}
    daily = []
    for day in days:
        subtotal, covered = run_day(args.cache, day, markets.filter(pl.col('start_time').dt.date() == day), models)
        for key, values in subtotal.items():
            totals[key] += values
        daily.extend({'day_utc': str(day), **row} for row in result_rows(subtotal))
        print(f'{day}: tested VWAP triggers on {covered} markets', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'vwap-refresh.csv', list(result_rows(totals)))
    write_csv(args.output / 'vwap-refresh-daily.csv', daily)


if __name__ == '__main__':
    main()
