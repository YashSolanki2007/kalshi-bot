"""Compare scheduled requotes with fast, per-side cancellation on a stale theoretical price."""

import argparse
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from scipy.special import expit

from backtest_btc5m import (
    ORDER_SIZE,
    POSITION_LIMIT,
    SECOND,
    SKEW_CENTS_PER_SHARE,
    STOP_SECOND,
    WINDOW,
    FairValue,
    data_file,
    load_books,
    load_chainlink,
    load_trades,
    midpoint,
    sample_book,
    write_csv,
)
from backtest_btc5m_online_pricing import log_odds


STEP = 50_000
TIMER_TICKS = 250_000 // STEP
STOP_TICK = STOP_SECOND * SECOND // STEP
HALF_WIDTH = 2.0
GRID = np.arange(0, WINDOW * SECOND, STEP)
POLICIES = {
    'scheduled 250 ms': (TIMER_TICKS, True),
    'protective 250 ms': (TIMER_TICKS, False),
    'protective 50 ms': (1, False),
    'protective 50 ms + scheduled 250 ms': (1, True),
}
COMMAND_DELAYS_MS = (250, 100)
METRICS = (
    'pnl', 'filled_shares', 'fill_events', 'markout_shares', 'markout_dollars',
    'fills_outside_theo_shares', 'fills_with_cancel_pending_shares', 'fills_with_risk_cancel_pending_shares',
    'quote_checks', 'risk_cancels_sent', 'routine_cancels_sent', 'post_commands', 'post_rejections',
    'resting_quote_ticks', 'outside_theo_quote_ticks', 'final_inventory',
    'two_sided_book_quote_ticks', 'at_or_ahead_of_best_quote_ticks', 'outside_theo_with_risk_cancel_pending_shares',
    'self_cross_post_rejections',
)
(
    PNL, FILLED, FILL_EVENTS, MARKED, MARKOUT, OUTSIDE_THEO_FILLS, CANCEL_PENDING_FILLS, RISK_CANCEL_PENDING_FILLS,
    CHECKS, RISK_CANCELS, ROUTINE_CANCELS, POSTS, REJECTED_POSTS, RESTING_TICKS, OUTSIDE_THEO_TICKS, END_INVENTORY,
    COMPARABLE_TICKS, AT_BEST_TICKS, OUTSIDE_THEO_RISK_PENDING_FILLS, SELF_CROSS_REJECTIONS,
) = range(len(METRICS))


@njit
def outside_theo(side, cents, center, half_width):
    if not np.isfinite(center):
        return True
    if side == 0:
        return cents > center - half_width + 1e-7
    return cents < center + half_width - 1e-7


@njit
def quote_target(side, center, bid, ask, half_width):
    if not np.isfinite(center) or not np.isfinite(bid) or not np.isfinite(ask) or bid >= ask:
        return -1
    if side == 0:
        price = int(np.floor(min(center - half_width, 100 * ask - 1) + 1e-7))
    else:
        price = int(np.ceil(max(center + half_width, 100 * bid + 1) - 1e-7))
    return price if 1 <= price <= 99 else -1


@njit
def protective_replay(fair, observed, exchange, trade_tape, outcome, check_ticks, routine, lag_ticks, touch,
                      fill_trace=None, half_width=HALF_WIDTH, step=STEP, spread_histogram=None,
                      routine_interval=250_000, minimum_rest=0, extra_half_width=None):
    """Apply a cancel before sending a replacement on the same side."""
    visible_bid, visible_ask = observed
    actual_bid, actual_ask = exchange
    trade_time, trade_price, trade_size, direction, future_mid = trade_tape
    limit = np.full(2, -1, dtype=np.int64)
    leaves = np.zeros(2)
    pending = np.zeros(2, dtype=np.int64)  # 0 idle, 1 post, 2 routine cancel, 3 risk cancel
    pending_at = np.zeros(2, dtype=np.int64)
    pending_limit = np.zeros(2, dtype=np.int64)
    pending_fair = np.zeros(2)
    live_fair_when_requested = np.zeros(2)
    live_since = np.zeros(2, dtype=np.int64)
    inventory = 0.0
    cash = 0.0
    stats = np.zeros(len(METRICS))
    trade = 0
    assert step > 0 and routine_interval >= step and routine_interval % step == 0 and lag_ticks >= 1 and half_width > 0
    assert minimum_rest >= 0
    stop_tick = STOP_SECOND * SECOND // step
    timer_ticks = routine_interval // step

    for tick in range(stop_tick + lag_ticks + 1):
        clock = tick * step
        while trade < len(trade_time) and trade_time[trade] < clock:
            side = 0 if direction[trade] < 0 else 1
            signed_side = 1 - 2 * side
            distance = (limit[side] - trade_price[trade]) * signed_side
            qualifies = distance >= -1e-7 if touch else distance > 1e-7
            if leaves[side] > 1e-8 and qualifies and trade_time[trade] >= live_since[side] + minimum_rest:
                at_trade = trade_time[trade] // step
                center = 100 * fair[at_trade] - SKEW_CENTS_PER_SHARE * inventory
                fill_half_width = half_width if extra_half_width is None else half_width + extra_half_width[at_trade]
                fill = min(leaves[side], trade_size[trade])
                signed_fill = signed_side * fill
                leaves[side] -= fill
                inventory += signed_fill
                assert abs(inventory) <= POSITION_LIMIT + 1e-7
                cash -= signed_fill * limit[side] / 100
                if fill_trace is not None:
                    fill_trace[trade, 0] = signed_fill
                    fill_trace[trade, 1] = limit[side] / 100
                    fill_trace[trade, 2] = live_fair_when_requested[side]
                stats[FILLED] += fill
                stats[FILL_EVENTS] += 1
                if np.isfinite(future_mid[trade]):
                    stats[MARKED] += fill
                    stats[MARKOUT] += signed_fill * (future_mid[trade] - limit[side] / 100)
                if outside_theo(side, limit[side], center, fill_half_width):
                    stats[OUTSIDE_THEO_FILLS] += fill
                    if pending[side] == 3:
                        stats[OUTSIDE_THEO_RISK_PENDING_FILLS] += fill
                if pending[side] >= 2:
                    stats[CANCEL_PENDING_FILLS] += fill
                if pending[side] == 3:
                    stats[RISK_CANCEL_PENDING_FILLS] += fill
            trade += 1

        # Apply simultaneous cancel acknowledgments before testing new post-only orders.
        for side in range(2):
            if pending[side] >= 2 and pending_at[side] == tick:
                limit[side] = -1
                leaves[side] = 0.0
                pending[side] = 0
        for side in range(2):
            if pending[side] != 1 or pending_at[side] != tick:
                continue
            quote = pending_limit[side]
            opposite = actual_ask[tick] if side == 0 else actual_bid[tick]
            crosses = (quote - 100 * opposite) * (1 - 2 * side) >= -1e-7
            own_cross = leaves[1 - side] > 1e-8 and (quote - limit[1 - side]) * (1 - 2 * side) >= 0
            valid = np.isfinite(actual_bid[tick]) and np.isfinite(actual_ask[tick]) and actual_bid[tick] < actual_ask[tick]
            if valid and not crosses and not own_cross:
                limit[side] = quote
                leaves[side] = ORDER_SIZE
                live_fair_when_requested[side] = pending_fair[side]
                live_since[side] = clock
            else:
                stats[REJECTED_POSTS] += 1
                stats[SELF_CROSS_REJECTIONS] += own_cross
            pending[side] = 0

        center = 100 * fair[tick] - SKEW_CENTS_PER_SHARE * inventory
        quote_half_width = half_width if extra_half_width is None else half_width + extra_half_width[tick]
        check_now = tick < stop_tick and tick % check_ticks == 0
        if check_now:
            stats[CHECKS] += 1
        if check_now or tick == stop_tick:
            for side in range(2):
                if pending[side] != 0:
                    continue
                if tick == stop_tick:
                    if leaves[side] > 1e-8:
                        pending[side] = 2
                        pending_at[side] = tick + lag_ticks
                        stats[ROUTINE_CANCELS] += 1
                    continue
                target = quote_target(side, center, visible_bid[tick], visible_ask[tick], quote_half_width)
                if leaves[side] > 1e-8:
                    unsafe = outside_theo(side, limit[side], center, quote_half_width)
                    scheduled_requote = routine and tick % timer_ticks == 0 and target != limit[side]
                    if unsafe or scheduled_requote:
                        pending[side] = 3 if unsafe else 2
                        pending_at[side] = tick + lag_ticks
                        stats[RISK_CANCELS if unsafe else ROUTINE_CANCELS] += 1
                elif target > 0 and tick + lag_ticks < stop_tick:
                    available = POSITION_LIMIT - (1 - 2 * side) * inventory
                    if available >= ORDER_SIZE - 1e-8:
                        pending[side] = 1
                        pending_limit[side] = target
                        pending_fair[side] = fair[tick]
                        pending_at[side] = tick + lag_ticks
                        stats[POSTS] += 1
        for side in range(2):
            if leaves[side] > 1e-8:
                stats[RESTING_TICKS] += 1
                if outside_theo(side, limit[side], center, quote_half_width):
                    stats[OUTSIDE_THEO_TICKS] += 1
                if 0 < actual_bid[tick] < actual_ask[tick] < 1:
                    stats[COMPARABLE_TICKS] += 1
                    same_side_best = actual_bid[tick] if side == 0 else actual_ask[tick]
                    if (limit[side] - 100 * same_side_best) * (1 - 2 * side) >= -1e-7:
                        stats[AT_BEST_TICKS] += 1
        if spread_histogram is not None and leaves[0] > 1e-8 and leaves[1] > 1e-8:
            assert limit[1] > limit[0]
            spread_histogram[limit[1] - limit[0]] += 1
    assert not np.any(leaves > 1e-8) and not np.any(pending)
    stats[PNL] = cash + inventory * outcome
    stats[END_INVENTORY] = inventory
    return stats


def summarize(totals):
    for (pricing, delay, policy, touch), (markets, metrics) in totals.items():
        shares = metrics[FILLED]
        yield {'pricing': pricing, 'command_delay_ms': delay, 'policy': policy,
               'fill_rule': 'touch' if touch else 'trade_through', 'markets': markets,
               **dict(zip(METRICS, metrics)),
               'pnl_c_per_share': 100 * metrics[PNL] / shares if shares else '',
               'markout_5s_c_per_share': 100 * metrics[MARKOUT] / metrics[MARKED] if metrics[MARKED] else '',
               'outside_theo_quote_pct': 100 * metrics[OUTSIDE_THEO_TICKS] / metrics[RESTING_TICKS] if metrics[RESTING_TICKS] else '',
               'at_or_ahead_of_best_quote_pct': 100 * metrics[AT_BEST_TICKS] / metrics[COMPARABLE_TICKS] if metrics[COMPARABLE_TICKS] else '',
               'cancel_pending_fill_pct': 100 * metrics[CANCEL_PENDING_FILLS] / shares if shares else ''}


def run_day(cache, day, markets, model, coefficients):
    books = load_books(cache, day, STEP).partition_by(['clock', 'start'], as_dict=True)
    trades = load_trades(cache, day).partition_by('start', as_dict=True)
    metrics = defaultdict(lambda: np.zeros(len(METRICS)))
    counts = defaultdict(int)
    elapsed_groups = np.digitize(GRID, [60 * SECOND, 180 * SECOND])
    for row in markets.iter_rows(named=True):
        start = int(row['start_time'].timestamp())
        if ('receipt', start) not in books or ('exchange', start) not in books or (start,) not in trades:
            continue
        fair, _ = model.probabilities(start, STEP)
        if not np.isfinite(fair[::SECOND // STEP]).any():
            continue
        outcome = int(row['winning_outcome'] == 'yes')
        times = start * SECOND + GRID
        observed = sample_book(books['receipt', start], times, STEP)
        exchange_frame = books['exchange', start]
        exchange = sample_book(exchange_frame, times, STEP)
        trade = trades[start,].sort('exchange', 'receipt')
        ts = trade['exchange'].to_numpy()
        tape = (ts - start * SECOND, 100 * trade['price'].to_numpy(), trade['size'].to_numpy(),
                trade['direction'].to_numpy(), midpoint(*sample_book(exchange_frame, ts + 5 * SECOND, STEP)))
        centers = {'Chainlink': fair}
        if coefficients is not None:
            market_mid = midpoint(*observed)
            shared = np.isfinite(market_mid) & np.isfinite(fair)
            weights = coefficients[elapsed_groups[shared]]
            blend = fair.copy()
            blend[shared] = expit(weights[:, 0] + weights[:, 1] * log_odds(fair[shared])
                                  + weights[:, 2] * log_odds(market_mid[shared]))
            centers['fitted blend'] = blend
        for name, center in centers.items():
            for delay in COMMAND_DELAYS_MS:
                for policy, (checks, routine) in POLICIES.items():
                    for touch in (False, True):
                        key = (name, delay, policy, touch)
                        counts[key] += 1
                        metrics[key] += protective_replay(center, observed, exchange, tape, outcome, checks,
                                                          routine, delay * 1000 // STEP, touch)
    return {k: (counts[k], v) for k, v in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    parser.add_argument('--blend-parameters', type=Path, default=Path('output/btc5m/online-pricing-parameters.csv'))
    args = parser.parse_args()
    days = [date(2026, 8, 18) + timedelta(days=n) for n in range(4)]
    refs = [days[0] - timedelta(days=1)] + days
    model = FairValue(load_chainlink(args.cache, 'chainlink_streams', refs),
                      load_chainlink(args.cache, 'chainlink_streams_twap60s', refs))
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    coefficients = pl.read_csv(args.blend_parameters).sort('elapsed_start_s').select(
        'intercept', 'chainlink_log_odds_weight', 'midpoint_log_odds_weight').to_numpy()
    if coefficients.shape != (3, 3):
        raise ValueError('Expected the three frozen elapsed-time coefficient sets')
    counts = defaultdict(int)
    aggregate = defaultdict(lambda: np.zeros(len(METRICS)))
    daily = []
    for day in days:
        applicable = coefficients if day >= date(2026, 8, 20) else None
        rows = run_day(args.cache, day, markets.filter(pl.col('start_time').dt.date() == day), model, applicable)
        daily.extend({'day_utc': str(day), **row} for row in summarize(rows))
        for key, (count, stats) in rows.items():
            counts[key] += count
            aggregate[key] += stats
        print(f'{day}: verified quote lifecycle through market close on {max(n for n, _ in rows.values())} markets',
              flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'protective-quote-replay.csv', list(summarize({k: (counts[k], v) for k, v in aggregate.items()})))
    write_csv(args.output / 'protective-quote-replay-daily.csv', daily)


if __name__ == '__main__':
    main()
