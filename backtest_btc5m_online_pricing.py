"""Fit a time-to-close probability blend offline and replay its live inference out of sample."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
import math
from pathlib import Path
from statistics import median
from timeit import repeat

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logit

from backtest_btc5m import (
    BOOK_STEP,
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


STEP = BOOK_STEP
ORDER_LAG = 250_000
SPOT_DELAY = 500_000
GRID = np.arange(0, WINDOW * SECOND, STEP)
SCORE_AT = np.arange(5, WINDOW - 10, 10) * SECOND // STEP
TIME_SEGMENTS = np.digitize(GRID, [60 * SECOND, 180 * SECOND])
MODEL_NAMES = ('Chainlink', 'book midpoint', 'equal probability blend', 'fitted time-varying blend')


@dataclass
class MarketState:
    start: int
    outcome: int
    observed_book: tuple
    chainlink: np.ndarray
    mid: np.ndarray

    @property
    def shared(self):
        return np.isfinite(self.chainlink) & np.isfinite(self.mid)


def market_states(markets, day, reference, books, tape):
    for row in markets.filter(pl.col('start_time').dt.date() == day).iter_rows(named=True):
        start = int(row['start_time'].timestamp())
        if ('receipt', start) not in books or ('exchange', start) not in books or (start,) not in tape:
            continue
        chainlink, _ = reference.probabilities(start, STEP)
        if not np.isfinite(chainlink[::SECOND // STEP]).any():
            continue
        observed_book = sample_book(books['receipt', start], start * SECOND + GRID)
        yield MarketState(start, int(row['winning_outcome'] == 'yes'), observed_book,
                          chainlink, midpoint(*observed_book))


def log_odds(probabilities):
    return logit(np.clip(probabilities, .005, .995))


def design_matrix(state, indices):
    return np.column_stack((np.ones(len(indices)), log_odds(state.chainlink[indices]), log_odds(state.mid[indices])))


def fit_coefficients(examples):
    prior = np.array([0.0, 0.5, 0.5])
    result = []
    for segment_examples in examples:
        x = np.concatenate([features for features, _ in segment_examples])
        y = np.concatenate([outcome for _, outcome in segment_examples])

        def objective(beta):
            logits = (beta * x).sum(axis=1)
            penalty = 0.002 * np.sum((beta - prior)**2)
            loss = np.mean(np.logaddexp(0, logits) - y * logits) + penalty
            gradient = ((expit(logits) - y)[:, None] * x).mean(axis=0) + 0.004 * (beta - prior)
            return loss, gradient

        fitted = minimize(objective, prior, jac=True, method='L-BFGS-B',
                          bounds=[(-2, 2), (0, 3), (0, 3)])
        if not fitted.success:
            raise RuntimeError(f'Probability blend could not be fitted: {fitted.message}')
        result.append(fitted.x)
    return np.asarray(result)


def scalar_inference(chainlink, mid, beta):
    p = max(.005, min(.995, chainlink))
    m = max(.005, min(.995, mid))
    log_odds_price = (beta[0] + beta[1] * (math.log(p) - math.log1p(-p))
                     + beta[2] * (math.log(m) - math.log1p(-m)))
    return 1 / (1 + math.exp(-log_odds_price))


def evaluate(holdout, beta, books, trades):
    quote_totals = defaultdict(lambda: np.zeros(6))
    scores = defaultdict(lambda: np.zeros(4))
    neutral = (np.zeros(len(GRID)),) * 3
    for state in holdout:
        shared = np.flatnonzero(state.shared)
        fitted = np.full(len(GRID), np.nan)
        fitted[shared] = expit((design_matrix(state, shared) * beta[TIME_SEGMENTS[shared]]).sum(axis=1))
        centers = (np.where(state.shared, state.chainlink, np.nan),
                   np.where(state.shared, state.mid, np.nan),
                   np.where(state.shared, (state.chainlink + state.mid) / 2, np.nan), fitted)
        scored = SCORE_AT[state.shared[SCORE_AT]]
        exchange = books['exchange', state.start]
        arrivals = sample_book(exchange, state.start * SECOND + GRID + ORDER_LAG)
        prints = trades[state.start,].sort('exchange', 'receipt')
        times = prints['exchange'].to_numpy()
        tape = (times - state.start * SECOND, 100 * prints['price'].to_numpy(), prints['size'].to_numpy(),
                prints['direction'].to_numpy(), midpoint(*sample_book(exchange, times - 1)),
                midpoint(*sample_book(exchange, times + 5 * SECOND)))
        for name, center in zip(MODEL_NAMES, centers):
            forecast = center[scored]
            stable = np.clip(forecast, .005, .995)
            log_loss = -(state.outcome * np.log(stable) + (1 - state.outcome) * np.log1p(-stable))
            scores[name] += (len(scored), np.sum((forecast - state.outcome) ** 2), log_loss.sum(),
                             np.count_nonzero((forecast >= .5) == state.outcome))
            for touch in (False, True):
                metrics, _ = replay(center, neutral, state.observed_book, arrivals, tape, state.outcome,
                                    4, ORDER_LAG, touch, decision_step=STEP)
                pnl, bought, sold, _, _, marked, markout, _, _ = metrics
                quote_totals[name, touch] += (1, bought + sold > 0, bought + sold, pnl, marked, markout)
    return quote_totals, scores


def summary_rows(quote_totals, scores):
    for (name, touch), (markets, active, shares, pnl, marked, markout) in quote_totals.items():
        n, brier, log_loss, accuracy = scores[name]
        yield {'model': name, 'fill_rule': 'touch' if touch else 'trade_through', 'markets': int(markets),
               'active_markets': int(active), 'scored_snapshots': int(n), 'brier': brier / n,
               'log_loss': log_loss / n, 'directional_accuracy': accuracy / n, 'filled_shares': shares,
               'pnl': pnl, 'pnl_c_per_share': 100 * pnl / shares, 'markout_5s_c_per_share': 100 * markout / marked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    args = parser.parse_args()
    dates = [date(2026, 8, 18) + timedelta(days=n) for n in range(4)]
    refs = [dates[0] - timedelta(days=1)] + dates
    observation, _, price = load_chainlink(args.cache, 'chainlink_streams', refs)
    twap = load_chainlink(args.cache, 'chainlink_streams_twap60s', refs)
    reference = FairValue((observation, observation * SECOND + SPOT_DELAY, price), twap)
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    examples = [[], [], []]
    speed_samples = []
    for day in dates[:2]:
        books = load_books(args.cache, day).partition_by(['clock', 'start'], as_dict=True)
        tape = load_trades(args.cache, day).partition_by('start', as_dict=True)
        n = 0
        for state in market_states(markets, day, reference, books, tape):
            n += 1
            for segment in range(len(examples)):
                inds = SCORE_AT[state.shared[SCORE_AT] & (TIME_SEGMENTS[SCORE_AT] == segment)]
                if len(inds):
                    examples[segment].append((design_matrix(state, inds), np.full(len(inds), state.outcome)))
            valid = SCORE_AT[state.shared[SCORE_AT]]
            speed_samples.extend((state.chainlink[i], state.mid[i], TIME_SEGMENTS[i]) for i in valid)
        print(f'{day}: collected training snapshots for {n} markets', flush=True)
    beta = fit_coefficients(examples)
    quote_totals = defaultdict(lambda: np.zeros(6))
    scores = defaultdict(lambda: np.zeros(4))
    daily = []
    for day in dates[2:]:
        books = load_books(args.cache, day).partition_by(['clock', 'start'], as_dict=True)
        tape = load_trades(args.cache, day).partition_by('start', as_dict=True)
        heldout = list(market_states(markets, day, reference, books, tape))
        q, s = evaluate(heldout, beta, books, tape)
        for key, v in q.items():
            quote_totals[key] += v
        for key, v in s.items():
            scores[key] += v
        daily.extend({'day_utc': str(day), **row} for row in summary_rows(q, s))
        print(f'{day}: evaluated {len(heldout)} markets with frozen coefficients', flush=True)

    # Measure a scalar online inference from ready-to-use inputs. The replay above uses identical vectorized math.
    samples = [(float(p), float(mid), tuple(beta[i])) for p, mid, i in speed_samples[::73]]
    for p, mid, params in samples:
        expected = expit(params[0] + params[1] * log_odds(p) + params[2] * log_odds(mid))
        assert math.isclose(scalar_inference(p, mid, params), expected, abs_tol=1e-12)

    def infer_batch():
        for p, mid, params in samples:
            scalar_inference(p, mid, params)

    runs = 1_000
    latency = median(repeat(infer_batch, number=runs, repeat=5)) / (runs * len(samples)) * 1e6
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'online-pricing-holdout.csv', list(summary_rows(quote_totals, scores)))
    write_csv(args.output / 'online-pricing-daily.csv', daily)
    write_csv(args.output / 'online-pricing-parameters.csv', [
        {'elapsed_start_s': start, 'elapsed_end_s_exclusive': end,
         'training_snapshots': sum(len(x) for x, _ in examples[i]),
         'intercept': b[0], 'chainlink_log_odds_weight': b[1], 'midpoint_log_odds_weight': b[2]}
        for i, (start, end, b) in enumerate(zip((0, 60, 180), (60, 180, WINDOW), beta))
    ])
    write_csv(args.output / 'online-pricing-inference.csv', [
        {'timed_inferences_per_repeat': runs * len(samples), 'median_us_per_inference': latency}
    ])


if __name__ == '__main__':
    main()
