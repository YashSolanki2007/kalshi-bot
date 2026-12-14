"""Isolate pricing-signal choice and availability in the fast BTC maker replay."""

import argparse
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from backtest_btc5m import SECOND, WINDOW, FairValue, data_file, load_books, load_chainlink, load_trades, midpoint, sample_book, write_csv
from backtest_btc5m_protective_quotes import FILLED, MARKED, MARKOUT, PNL, protective_replay
from backtest_btc5m_refresh import rolling_vwap


STEP = 10_000
GRID = np.arange(0, WINDOW * SECOND, STEP)
SCORE_AT = np.arange(5, WINDOW - 10, 10) * SECOND // STEP
COMPARE_AT = np.arange(0, len(GRID), 250_000 // STEP)
RECORDED = 'Chainlink, recorded arrivals'
HALF_SECOND = 'Chainlink, 500 ms arrival'
ZERO = 'Chainlink, zero arrival delay'
LIVE = 'midpoint, live'
VWAP = '50% VWAP + 50% live midpoint'
MID_1HZ = 'midpoint, sampled at BTC observation times'
MATCHED_CLOCK = 'midpoint, sampled and delivered on BTC clock'
LAGGED_MID = 'midpoint, fixed 1,350 ms delay'
ANCHOR_25 = '75% live midpoint + 25% Chainlink'
ANCHOR_50 = '50% live midpoint + 50% Chainlink'
PRICERS = (RECORDED, HALF_SECOND, ZERO, LIVE, VWAP, MID_1HZ, MATCHED_CLOCK, LAGGED_MID, ANCHOR_25, ANCHOR_50)


def visible_snapshots(values, observations, visibility, times):
    observed = np.isfinite(values)
    if not observed.any():
        return np.full(len(times), np.nan)
    known_at = visibility[observed]
    chosen = np.searchsorted(known_at, times, side='right') - 1
    sources = np.flatnonzero(observed)[np.maximum(chosen, 0)]
    fresh = (chosen >= 0) & (times - observations[sources] <= 4 * SECOND)
    return np.where(fresh, values[sources], np.nan)


def pricing_views(start, receipt_book, observed, times, raw, models, trade_rows):
    cl = {name: model.probabilities(start, STEP)[0] for name, model in models.items()}
    live = midpoint(*observed)
    vwap, _ = rolling_vwap(trade_rows, times)
    blend = (live + np.where(np.isfinite(vwap), vwap, live)) / 2
    obs, received, _ = raw
    nearby = slice(np.searchsorted(obs, start - 5), np.searchsorted(obs, start + WINDOW))
    observation_times = obs[nearby] * SECOND
    at_observation = midpoint(*sample_book(receipt_book, observation_times, STEP))
    snapshot_mid = visible_snapshots(at_observation, observation_times, observation_times, times)
    matched_clock_mid = visible_snapshots(at_observation, observation_times, received[nearby], times)
    lagged_mid = midpoint(*sample_book(receipt_book, times - 1_350_000, STEP))
    cl_recorded = cl[RECORDED]
    views = {**cl, LIVE: live, VWAP: blend, MID_1HZ: snapshot_mid, MATCHED_CLOCK: matched_clock_mid,
             LAGGED_MID: lagged_mid, ANCHOR_25: .75 * live + .25 * cl_recorded,
             ANCHOR_50: .50 * live + .50 * cl_recorded}
    live_support = np.isfinite(cl_recorded) & np.isfinite(live)
    matched = np.logical_and.reduce([np.isfinite(views[name]) for name in PRICERS])
    return {name: np.where(matched, views[name], np.nan) for name in PRICERS}, matched, live_support


def evaluate_day(cache, day, markets, raw, models, forecast_gaps_only=False):
    books = load_books(cache, day, STEP).partition_by(['clock', 'start'], as_dict=True)
    trades = load_trades(cache, day).partition_by('start', as_dict=True)
    totals = {(name, touch): np.zeros(11) for name in PRICERS for touch in (False, True)}
    scores = {name: np.zeros(3) for name in PRICERS}
    deviations = defaultdict(list)
    support = np.zeros(3, dtype=np.int64)
    forecast_samples = []
    for row in markets.iter_rows(named=True):
        start = int(row['start_time'].timestamp())
        if ('receipt', start) not in books or ('exchange', start) not in books or (start,) not in trades:
            continue
        times = start * SECOND + GRID
        receipt_book = books['receipt', start]
        observed = sample_book(receipt_book, times, STEP)
        trade_rows = trades[start,]
        centers, matched, live_support = pricing_views(start, receipt_book, observed, times, raw, models, trade_rows)
        if not matched.any():
            continue
        support += (1, np.count_nonzero(matched), np.count_nonzero(live_support))
        outcome = int(row['winning_outcome'] == 'yes')
        scored = SCORE_AT[matched[SCORE_AT]]
        if forecast_gaps_only:
            forecast_samples.append(np.column_stack((np.full(len(scored), start), np.full(len(scored), outcome),
                                                     centers[RECORDED][scored], centers[ZERO][scored], centers[LIVE][scored])))
            continue
        sampled = COMPARE_AT[matched[COMPARE_AT]]
        exchange_book = books['exchange', start]
        exchange = sample_book(exchange_book, times, STEP)
        prints = trade_rows.sort('exchange', 'receipt')
        ts = prints['exchange'].to_numpy()
        prices = 100 * prints['price'].to_numpy()
        direction = prints['direction'].to_numpy()
        mid_before = midpoint(*sample_book(exchange_book, ts - 1, STEP))
        mark = midpoint(*sample_book(exchange_book, ts + 5 * SECOND, STEP))
        tape = (ts - start * SECOND, prices, prints['size'].to_numpy(), direction, mark)
        trace = np.zeros((len(ts), 3))
        for name, center in centers.items():
            forecasts = center[scored]
            scores[name] += (len(scored), np.sum((forecasts - outcome)**2),
                             np.count_nonzero((forecasts >= .5) == outcome))
            deviations[name].append(100 * np.abs(center[sampled] - centers[LIVE][sampled]))
            for touch in (False, True):
                trace.fill(0)
                stats = protective_replay(center, observed, exchange, tape, outcome, 1, True, 1, touch,
                                           fill_trace=trace, half_width=2, step=STEP, routine_interval=50_000)
                used = (trace[:, 0] != 0) & np.isfinite(mid_before) & np.isfinite(mark)
                signed, price, fair_at_request = trace[used].T
                totals[name, touch] += (1, stats[FILLED], stats[PNL], stats[MARKED], stats[MARKOUT],
                                        np.abs(signed).sum(), np.dot(signed, fair_at_request - price),
                                        np.dot(signed, mid_before[used] - price), np.dot(signed, mark[used] - mid_before[used]),
                                        np.dot(signed, outcome - mark[used]), np.dot(signed, outcome - price))
    return totals, scores, deviations, support, forecast_samples


def forecast_gap_rows(samples):
    starts, outcome, recorded, instant, mid = np.concatenate(samples).T
    block = (starts // (6 * 3600)).astype(np.int64)
    blocks = np.unique(block)
    draws = np.random.default_rng(873).integers(len(blocks), size=(5000, len(blocks)))
    for timing, forecast in [('recorded', recorded), ('instant spot delivery', instant)]:
        gap = 100 * (forecast - mid)
        abs_gap = np.abs(gap)
        groups = {
            'all': np.ones(len(gap), dtype=bool),
            'under 2¢': abs_gap < 2 - 1e-8,
            '2¢ to under 5¢': (abs_gap >= 2 - 1e-8) & (abs_gap < 5 - 1e-8),
            '5¢ to under 10¢': (abs_gap >= 5 - 1e-8) & (abs_gap < 10 - 1e-8),
            '10¢ or more': abs_gap >= 10 - 1e-8,
            '5¢ or more': abs_gap >= 5 - 1e-8,
            'Chainlink model 5¢ or more above': gap >= 5 - 1e-8,
            'Chainlink model 5¢ or more below': gap <= -5 + 1e-8,
            'different predicted winners': (forecast >= .5) != (mid >= .5),
        }
        cl_error = (forecast - outcome) ** 2
        mid_error = (mid - outcome) ** 2
        for bucket, use in groups.items():
            selected_blocks = np.searchsorted(blocks, block[use])
            totals = np.bincount(selected_blocks, weights=(cl_error - mid_error)[use], minlength=len(blocks))
            counts = np.bincount(selected_blocks, minlength=len(blocks))
            boot = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
            low, high = np.quantile(boot, [.05, .95])
            yield {'chainlink_timing': timing, 'disagreement': bucket, 'snapshots': int(use.sum()),
                   'mean_abs_gap_c': abs_gap[use].mean(), 'median_abs_gap_c': np.median(abs_gap[use]),
                   'chainlink_mean_probability': forecast[use].mean(), 'midpoint_mean_probability': mid[use].mean(),
                   'actual_up_rate': outcome[use].mean(), 'chainlink_brier': cl_error[use].mean(),
                   'midpoint_brier': mid_error[use].mean(), 'brier_gap_p05': low, 'brier_gap_p95': high,
                   'chainlink_accuracy': np.mean((forecast[use] >= .5) == outcome[use]),
                   'midpoint_accuracy': np.mean((mid[use] >= .5) == outcome[use])}


def report_rows(totals, scores):
    for (name, touch), values in totals.items():
        n, shares, pnl, marked, markout, common, post, pre, after, late, settlement = values
        count, brier, accuracy = scores[name]
        yield {'pricing': name, 'fill_rule': 'touch' if touch else 'trade_through', 'markets': int(n),
               'scored_snapshots': int(count), 'brier': brier / count, 'directional_accuracy': accuracy / count,
               'filled_shares': shares, 'pnl': pnl, 'pnl_c_per_share': 100 * pnl / shares,
               'markout_5s_c_per_share': 100 * markout / marked, 'attribution_shares': common,
               'model_edge_at_order_request_c': 100 * post / common, 'edge_at_last_book_before_fill_c': 100 * pre / common,
               'mid_move_next_5s_c': 100 * after / common, 'settlement_move_after_5s_c': 100 * late / common,
               'pnl_c_on_attribution_shares': 100 * settlement / common}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    parser.add_argument('--forecast-gaps', action='store_true', help='Score forecast disagreements without replaying orders')
    args = parser.parse_args()
    days = [date(2026, 8, 18) + timedelta(days=i) for i in range(4)]
    refs = [days[0] - timedelta(days=1)] + days
    raw = load_chainlink(args.cache, 'chainlink_streams', refs)
    obs, received, prices = raw
    twap = load_chainlink(args.cache, 'chainlink_streams_twap60s', refs)
    clocks = {RECORDED: received, HALF_SECOND: obs * SECOND + 500_000, ZERO: obs * SECOND}
    models = {name: FairValue((obs, visible, prices), twap) for name, visible in clocks.items()}
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    totals = defaultdict(lambda: np.zeros(11))
    scores = defaultdict(lambda: np.zeros(3))
    deviations = defaultdict(list)
    support = np.zeros(3, dtype=np.int64)
    daily = []
    forecast_samples = []
    for day in days:
        t, s, g, checks, samples = evaluate_day(args.cache, day, markets.filter(pl.col('start_time').dt.date() == day),
                                                raw, models, forecast_gaps_only=args.forecast_gaps)
        if args.forecast_gaps:
            forecast_samples.extend(samples)
            print(f'{day}: evaluated forecast disagreements across {checks[0]} markets', flush=True)
            continue
        for k, v in t.items():
            totals[k] += v
        for k, v in s.items():
            scores[k] += v
        for k, v in g.items():
            deviations[k].extend(v)
        support += checks
        daily.extend({'day_utc': str(day), **row} for row in report_rows(t, s))
        print(f'{day}: compared live and delayed pricing using {checks[0]} markets', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.forecast_gaps:
        write_csv(args.output / 'price-forecast-disagreements.csv', list(forecast_gap_rows(forecast_samples)))
        return
    write_csv(args.output / 'price-vs-latency.csv', list(report_rows(totals, scores)))
    write_csv(args.output / 'price-vs-latency-daily.csv', daily)
    gap_rows = []
    for name, pieces in deviations.items():
        observations = np.concatenate(pieces)
        gap_rows.append({'pricing': name, 'sampled_times': len(observations),
                         'abs_gap_to_live_mid_p50_c': np.median(observations),
                         'abs_gap_to_live_mid_p90_c': np.quantile(observations, .9),
                         'shared_support_pct_of_live_checks': 100 * support[1] / support[2]})
    write_csv(args.output / 'price-vs-latency-gaps.csv', gap_rows)


if __name__ == '__main__':
    main()
