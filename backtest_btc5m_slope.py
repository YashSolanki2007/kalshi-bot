"""Test weighted midpoint slopes as a directional signal and as a maker quote adjustment."""

import argparse
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from scipy.stats import t

from backtest_btc5m import SECOND, STOP_SECOND, FairValue, data_file, load_books, load_chainlink, load_trades, midpoint, sample_book, write_csv
from backtest_btc5m_protective_quotes import FILLED, MARKED, MARKOUT, METRICS, PNL, protective_replay
from backtest_btc5m_vwap_mid import GRID, STEP


SLOPE_STEP = 100_000
STRIDE = SLOPE_STEP // STEP
POINTS = 51
HORIZONS = (250, 1000, 5000)
SCORE_EVERY = SECOND // SLOPE_STEP
STOP_SAMPLE = STOP_SECOND * SECOND // SLOPE_STEP
BLOCK_SECONDS = 6 * 60 * 60
CENTRAL_T = {confidence: t.ppf((1 + confidence / 100) / 2, POINTS - 2) for confidence in (95, 99)}
SCREENS = ('slope t 95', 'slope t 99', 'price-change noise screen')
CHANGE_SCREENS = ('100 ms changes t 95', '100 ms changes t 99', 'weighted 100 ms changes HAC 95',
                  '500 ms changes t 95', '100 ms changes t 95 reversal')
CHANGE_T = {confidence: t.ppf((1 + confidence / 100) / 2, POINTS - 2) for confidence in (95, 99)}
COARSE_T = t.ppf(.975, 9)


def quote_settings(screens):
    policies = [(screen, style) for screen in screens for style in ('shift both', 'protect exposed side')]
    scenarios = [(screen, style, delay, touch) for screen, style in [('none', 'baseline'), *policies]
                 for delay in (10, 30) for touch in (False, True)]
    return policies, scenarios


@njit
def fit_slopes(mid, volume, recency):
    """Return slopes in cents/second and two deliberately different noise screens."""
    slopes = np.full(len(mid), np.nan)
    level_t = np.full(len(mid), np.nan)
    return_score = np.full(len(mid), np.nan)
    for end in range(POINTS - 1, len(mid)):
        start = end - POINTS + 1
        if not np.isfinite(mid[end]):
            continue
        sum_w = sum_x = sum_y = sum_xx = sum_xy = sum_yy = 0.0
        for i in range(POINTS):
            y = mid[start + i] - mid[end]
            x = (i - POINTS + 1) * .1
            weight = recency[i] * np.sqrt(1 + min(volume[start + i], 200) / 25)
            sum_w += weight
            sum_x += weight * x
            sum_y += weight * y
            sum_xx += weight * x * x
            sum_xy += weight * x * y
            sum_yy += weight * y * y
        if not np.isfinite(sum_y):
            continue
        x_bar = sum_x / sum_w
        sxx = sum_xx - sum_x * x_bar
        sxy = sum_xy - sum_y * x_bar
        syy = sum_yy - sum_y * sum_y / sum_w
        slope = sxy / sxx
        slopes[end] = slope
        residual = max(0.0, syy - slope * sxy)
        level_t[end] = slope / max(1e-10, np.sqrt(residual / ((POINTS - 2) * sxx)))

        # Price levels can accumulate shocks. Express the same slope as a weighted sum
        # of price changes and scale it by noise estimated from trailing 1-second changes.
        sum_coeff_sq = tail_coeff = 0.0
        for i in range(POINTS - 1, 0, -1):
            x = (i - POINTS + 1) * .1
            weight = recency[i] * np.sqrt(1 + min(volume[start + i], 200) / 25)
            tail_coeff += weight * (x - x_bar) / sxx
            sum_coeff_sq += tail_coeff * tail_coeff
        n = 0
        changes = squares = 0.0
        for i in range(end, max(9, end - 200), -10):
            change = mid[i] - mid[i - 10]
            if np.isfinite(change):
                n += 1
                changes += change
                squares += change * change
        if n >= 10:
            variance_per_tick = max(0.0, (squares - changes * changes / n) / (n - 1)) / 10
            if variance_per_tick > 1e-12:
                return_score[end] = slope / np.sqrt(variance_per_tick * sum_coeff_sq)
    return slopes, level_t, return_score


def quote_shift(slope, score, threshold):
    active = np.isfinite(slope) & np.isfinite(score) & (np.abs(score) >= threshold)
    return np.where(active, np.clip(.25 * slope, -1, 1), 0)


def level_signals(mid, volume):
    recency = np.exp2((np.arange(POINTS) - POINTS + 1) * .1 / 1.5)
    slope, level_t, return_score = fit_slopes(mid, volume, recency)
    return {SCREENS[0]: quote_shift(slope, level_t, CENTRAL_T[95]),
            SCREENS[1]: quote_shift(slope, level_t, CENTRAL_T[99]),
            SCREENS[2]: quote_shift(slope, return_score, 1.96)}


@njit
def test_changes(mid, volume, recency):
    """Estimate mean price changes and their t or HAC scores on a trailing five-second window."""
    n = len(recency)
    changes = np.diff(mid)
    weights = np.sqrt(1 + np.minimum(volume[1:], 200) / 25)
    moments = np.full((len(mid), 6), np.nan)
    weighted_residuals = np.empty(n)
    for end in range(n, len(mid)):
        start = end - n
        total = squared = weighted_total = weight_sum = 0.0
        for i in range(n):
            change = changes[start + i]
            weight = recency[i] * weights[start + i]
            total += change
            squared += change * change
            weighted_total += weight * change
            weight_sum += weight
        if not np.isfinite(total):
            continue
        mean = total / n
        variance = max(0.0, squared - mean * total) / (n * (n - 1))
        if variance > 1e-12:
            moments[end, 0] = mean / .1
            moments[end, 1] = mean / np.sqrt(variance)

        weighted_mean = weighted_total / weight_sum
        hac = 0.0
        for i in range(n):
            residual = recency[i] * weights[start + i] * (changes[start + i] - weighted_mean)
            weighted_residuals[i] = residual
            hac += residual * residual
        for lag in range(1, 6):
            product_sum = 0.0
            for i in range(lag, n):
                product_sum += weighted_residuals[i] * weighted_residuals[i - lag]
            hac += 2 * (1 - lag / 6) * product_sum
        hac *= n / ((n - 1) * weight_sum * weight_sum)
        if hac > 1e-12:
            moments[end, 2] = weighted_mean / .1
            moments[end, 3] = weighted_mean / np.sqrt(hac)

        coarse_squares = 0.0
        for i in range(start, end, 5):
            change = mid[i + 5] - mid[i]
            coarse_squares += change * change
        coarse_n = n // 5
        coarse_mean = (mid[end] - mid[start]) / coarse_n
        coarse_variance = max(0.0, coarse_squares - coarse_n * coarse_mean**2) / (coarse_n * (coarse_n - 1))
        if coarse_variance > 1e-12:
            moments[end, 4] = coarse_mean / .5
            moments[end, 5] = coarse_mean / np.sqrt(coarse_variance)
    return moments


def change_signals(mid, volume):
    recency = np.exp2((np.arange(POINTS - 1) - POINTS + 2) * .1 / 1.5)
    rate, score, weighted_rate, hac, coarse_rate, coarse_score = test_changes(mid, volume, recency).T
    plain = quote_shift(rate, score, CHANGE_T[95])
    return dict(zip(CHANGE_SCREENS, (plain, quote_shift(rate, score, CHANGE_T[99]),
                                    quote_shift(weighted_rate, hac, CHANGE_T[95]),
                                    quote_shift(coarse_rate, coarse_score, COARSE_T), -plain)))


def quote_shape(mid, shift_cents, style):
    if style == 'shift both':
        return np.clip(mid + shift_cents / 100, 0, 1), None
    return np.clip(mid + shift_cents / 200, 0, 1), np.abs(shift_cents) / 2


def volume_at_checks(trade_rows, sample_times):
    arrived = trade_rows.sort('receipt')
    receipts = arrived['receipt'].to_numpy()
    sizes = arrived['size'].to_numpy()
    sums = np.r_[0.0, np.cumsum(sizes)]
    end = np.searchsorted(receipts, sample_times, side='right')
    left = np.searchsorted(receipts, sample_times - SLOPE_STEP, side='right')
    return sums[end] - sums[left]


def forecast_summary(signal, observed_mid, exchange_mid, sampling, horizon):
    future = exchange_mid[sampling + horizon * 1000 // STEP]
    now = observed_mid[sampling]
    signal = signal[sampling // STRIDE]
    scored = np.isfinite(future) & np.isfinite(now)
    flagged = scored & (np.abs(signal) > 1e-10)
    change = 100 * (future[flagged] - now[flagged]) * np.sign(signal[flagged])
    moved = np.abs(change) > 1e-8
    return np.array([scored.sum(), flagged.sum(), moved.sum(), np.count_nonzero(change[moved] > 0), change.sum()])


def trade_rows(totals, market_count, blocks=None):
    if blocks:
        rng = np.random.default_rng(53)
        draws = rng.integers(len(blocks), size=(5000, len(blocks)))
        blocks = list(blocks.values())
    for (screen, style, delay, touch), stats in totals.items():
        row = {'screen': screen, 'quote_adjustment': style, 'command_delay_ms': delay,
               'fill_rule': 'touch' if touch else 'trade_through', 'markets': market_count,
               'filled_shares': stats[FILLED], 'pnl': stats[PNL],
               'pnl_c_per_share': 100 * stats[PNL] / stats[FILLED],
               'markout_5s_c_per_share': 100 * stats[MARKOUT] / stats[MARKED]}
        if blocks:
            baseline = ('none', 'baseline', delay, touch)
            candidate = (screen, style, delay, touch)
            differences = np.asarray([block[candidate] - block[baseline] for block in blocks])
            low, high = np.quantile(differences[draws].sum(axis=1), [.05, .95])
            row.update({'pnl_change_vs_baseline': differences.sum(), 'pnl_change_p05': low, 'pnl_change_p95': high})
        yield row


def forecast_rows(totals, blocks=None):
    if blocks:
        rng = np.random.default_rng(29)
        draws = rng.integers(len(blocks), size=(5000, len(blocks)))
        blocks = list(blocks.values())
    for (screen, horizon), stats in totals.items():
        checked, flagged, moved, correct, change = stats
        row = {'screen': screen, 'forward_ms': horizon, 'checks': int(checked), 'signals': int(flagged),
               'signal_frequency_pct': 100 * flagged / checked, 'nonflat_signals': int(moved),
               'correct_direction_when_nonflat_pct': 100 * correct / moved,
               'mean_signed_future_move_c': change / flagged}
        if blocks:
            records = np.array([block[screen, horizon] for block in blocks])
            resampled = records[draws].sum(axis=1)
            lows, highs = np.quantile(resampled[:, 4] / resampled[:, 1], [.05, .95])
            row.update({'move_p05_c': lows, 'move_p95_c': highs})
        yield row


def run_day(cache, day, markets, model, screens, signal_builder, policies, scenarios):
    books = load_books(cache, day, STEP).partition_by(['clock', 'start'], as_dict=True)
    trades = load_trades(cache, day).partition_by('start', as_dict=True)
    quote_totals = {setting: np.zeros(len(METRICS)) for setting in scenarios}
    signal_totals = {(name, horizon): np.zeros(5) for name in screens for horizon in HORIZONS}
    blocks = defaultdict(lambda: defaultdict(lambda: np.zeros(5)))
    quote_blocks = defaultdict(lambda: defaultdict(float))
    sampled = np.arange(POINTS - 1, STOP_SAMPLE, SCORE_EVERY) * STRIDE
    count = 0
    for row in markets.iter_rows(named=True):
        start = int(row['start_time'].timestamp())
        if ('receipt', start) not in books or ('exchange', start) not in books or (start,) not in trades:
            continue
        times = start * SECOND + GRID
        observed = sample_book(books['receipt', start], times, STEP)
        observed_mid = midpoint(*observed)
        chainlink, _ = model.probabilities(start, STEP)
        fair = np.where(np.isfinite(chainlink), observed_mid, np.nan)
        if not np.isfinite(fair).any():
            continue
        count += 1
        outcome = int(row['winning_outcome'] == 'yes')
        exchange_frame = books['exchange', start]
        exchange = sample_book(exchange_frame, times, STEP)
        actual_mid = midpoint(*exchange)
        trade_rows = trades[start,]
        volume = volume_at_checks(trade_rows, times[::STRIDE])
        signals = signal_builder(100 * fair[::STRIDE], volume)
        block_start = start // (6 * 3600)
        block = blocks[block_start]
        for name, signal in signals.items():
            for horizon in HORIZONS:
                summary = forecast_summary(signal, fair, actual_mid, sampled, horizon)
                signal_totals[name, horizon] += summary
                block[name, horizon] += summary
        shapes = {('none', 'baseline'): (fair, None)}
        for screen, style in policies:
            shapes[screen, style] = quote_shape(fair, np.repeat(signals[screen], STRIDE), style)
        prints = trade_rows.sort('exchange', 'receipt')
        ts = prints['exchange'].to_numpy()
        tape = (ts - start * SECOND, 100 * prints['price'].to_numpy(), prints['size'].to_numpy(),
                prints['direction'].to_numpy(), midpoint(*sample_book(exchange_frame, ts + 5 * SECOND, STEP)))
        for key in scenarios:
            screen, style, delay, touch = key
            center, extra_width = shapes[screen, style]
            metrics = protective_replay(center, observed, exchange, tape, outcome, 1, True,
                                        delay * 1000 // STEP, touch, step=STEP, routine_interval=50_000,
                                        extra_half_width=extra_width)
            quote_totals[key] += metrics
            quote_blocks[block_start][key] += metrics[PNL]
    return quote_totals, signal_totals, blocks, quote_blocks, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    parser.add_argument('--price-changes', action='store_true', help='Test means of price changes instead of slopes of levels')
    args = parser.parse_args()
    screens, signal_builder = (CHANGE_SCREENS, change_signals) if args.price_changes else (SCREENS, level_signals)
    policies, scenarios = quote_settings(screens)
    prefix = 'price-change' if args.price_changes else 'slope'
    days = [date(2026, 8, 18) + timedelta(days=n) for n in range(4)]
    refs = [days[0] - timedelta(days=1)] + days
    model = FairValue(load_chainlink(args.cache, 'chainlink_streams', refs),
                      load_chainlink(args.cache, 'chainlink_streams_twap60s', refs))
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    totals = defaultdict(lambda: np.zeros(len(METRICS)))
    forecasts = defaultdict(lambda: np.zeros(5))
    all_blocks = {}
    all_quote_blocks = {}
    daily_trade = []
    daily_forecast = []
    seen = 0
    for day in days:
        q, s, blocks, quote_blocks, count = run_day(
            args.cache, day, markets.filter(pl.col('start_time').dt.date() == day), model, screens,
            signal_builder, policies, scenarios)
        for key, stats in q.items():
            totals[key] += stats
        for key, stats in s.items():
            forecasts[key] += stats
        all_blocks.update(blocks)
        all_quote_blocks.update(quote_blocks)
        daily_trade.extend({'day_utc': str(day), **r} for r in trade_rows(q, count))
        daily_forecast.extend({'day_utc': str(day), **r} for r in forecast_rows(s))
        seen += count
        print(f'{day}: compared {prefix} signals and quotes on {count} markets', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / f'{prefix}-forecast.csv', list(forecast_rows(forecasts, all_blocks)))
    write_csv(args.output / f'{prefix}-forecast-daily.csv', daily_forecast)
    write_csv(args.output / f'{prefix}-quoting.csv', list(trade_rows(totals, seen, all_quote_blocks)))
    write_csv(args.output / f'{prefix}-quoting-daily.csv', daily_trade)


if __name__ == '__main__':
    main()
