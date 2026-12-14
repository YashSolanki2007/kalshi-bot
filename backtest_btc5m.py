"""Replay passive BTC Up/Down quotes against PMData's Polymarket.com archive."""

import argparse
import csv
from datetime import date, timedelta
from pathlib import Path
from urllib.request import urlopen
import shutil

import numpy as np
import polars as pl
from numba import njit
from scipy.special import ndtr


DATA_URL = (
    'https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data/'
    'resolve/f846bf0a142e3697b463b28f327542d315ea0d7f/'
)
SECOND = 1_000_000
BOOK_STEP = 250_000
WINDOW = 300
ORDER_SIZE = 5.0
POSITION_LIMIT = 25.0
SKEW_CENTS_PER_SHARE = 0.15
STOP_SECOND = 290
MODELS = ('fair', 'vwap', 'imbalance', 'vwap+imbalance', 'flow_guard', 'midpoint_blend')
CALIBRATION_TIMES = (30, 120, 240, 285)


def data_file(cache, filename):
    path = cache / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.part')
        with urlopen(DATA_URL + filename, timeout=90) as response, temporary.open('wb') as f:
            shutil.copyfileobj(response, f, length=2**20)
        temporary.replace(path)
    return path


def partition(cache, stream, day, filename='part-0.parquet'):
    return data_file(cache, f'{stream}/date={day}/{filename}')


def load_chainlink(cache, stream, days):
    paths = [partition(cache, stream, day, 'BTCUSD.parquet') for day in days]
    frame = (
        pl.scan_parquet(paths).select(
            pl.col('observationsTimestamp').cast(pl.Int64).alias('observation'),
            pl.col('receiveMicrosecondTimestamp').cast(pl.Int64).alias('receipt'),
            (pl.col('price').cast(pl.Float64) / 1e18).alias('price'),
        ).sort('receipt').unique('observation', keep='first', maintain_order=True).collect()
    )
    observations = frame['observation'].to_numpy() // SECOND
    receipts = frame['receipt'].to_numpy()
    if np.any(np.diff(observations) <= 0):
        raise ValueError(f'{stream} contains out-of-order observations')
    return observations, receipts, frame['price'].to_numpy()


class FairValue:
    def __init__(self, raw, twap):
        self.observations, self.receipts, self.raw_prices = raw
        self.twap_observations, self.twap_receipts, self.twap_prices = twap
        self.first = self.observations[0]
        seconds = np.arange(self.first, self.observations[-1] + 1)
        # Carry forward older observations across provider gaps. The live stale-feed check still applies.
        self.spot = self.raw_prices[np.searchsorted(self.observations, seconds, side='right') - 1]
        self.price_sum = np.r_[0, np.cumsum(self.spot)]
        squared_changes = np.r_[np.zeros(5), (self.spot[5:] - self.spot[:-5]) ** 2]
        self.squared_sum = np.r_[0, np.cumsum(squared_changes)]

    def probabilities(self, start, decision_step=SECOND, volatility_windows=(900,), volatility_scale=1.0):
        close = start + WINDOW
        times = np.arange(start * SECOND, close * SECOND, decision_step)
        open_index = np.searchsorted(self.twap_observations, start, side='right') - 1
        close_index = np.searchsorted(self.twap_observations, close, side='right') - 1
        if open_index < 0 or self.twap_observations[open_index] < start - 1:
            return np.full(len(times), np.nan), None
        target = self.twap_prices[open_index]
        twap_result = None
        if self.twap_observations[close_index] == close:
            twap_result = int(self.twap_prices[close_index] >= target)

        raw_index = np.searchsorted(self.receipts, times, side='right') - 1
        latest = self.observations[np.maximum(raw_index, 0)]
        sample = latest - self.first
        past_spot = self.spot[sample]
        # Each window estimates variance from overlapping five-second changes.
        variance = np.zeros(len(sample))
        for window_seconds in volatility_windows:
            used = np.minimum(sample - 4, window_seconds).clip(1)
            variance += (self.squared_sum[sample + 1] - self.squared_sum[sample + 1 - used]) / (5 * used)
        vol = (np.sqrt(variance / len(volatility_windows)) * volatility_scale).clip(0.15)
        left = close - latest
        in_average = left < 60
        average_start = np.minimum(close - 60 - self.first + 1, sample + 1)
        observed_sum = self.price_sum[sample + 1] - self.price_sum[average_start]
        mean = np.where(in_average, (observed_sum + left * past_spot) / 60, past_spot)
        variance_time = np.where(in_average, left**3 / (3 * 60**2), left - 40)
        fair = ndtr((mean - target) / (vol * np.sqrt(variance_time)))
        known = (times >= self.twap_receipts[open_index]) & (times - latest * SECOND <= 4 * SECOND) & (raw_index >= 0)
        return np.where(known, fair, np.nan), twap_result


def load_books(cache, day, book_step=BOOK_STEP):
    packed = cache / f'btc5m-bbo-{book_step // 1000}ms-v1-{day}.parquet'
    if packed.exists():
        return pl.read_parquet(packed)
    source = partition(cache, 'l2', day)
    quotes = (
        pl.scan_parquet(source, row_index_name='row')
        .filter(pl.col('event_type').is_in(['book', 'price_change']))
        .select(
            pl.col('market_slug').str.split_exact('-', 3).struct.field('field_3').cast(pl.Int64).alias('start'),
            pl.col('timestamp').cast(pl.Int64).alias('exchange'),
            pl.col('local_timestamp').cast(pl.Int64).alias('receipt'),
            pl.col('row'),
            pl.when(pl.col('event_type') == 'book').then(pl.col('bid_prices').list.first().fill_null(0.0))
            .otherwise(pl.col('best_bid')).alias('bid'),
            pl.when(pl.col('event_type') == 'book').then(pl.col('ask_prices').list.first().fill_null(1.0))
            .otherwise(pl.col('best_ask')).alias('ask'),
        )
        .filter((pl.col('start') * SECOND - 15 * SECOND <= pl.col('exchange'))
                & (pl.col('exchange') < (pl.col('start') + WINDOW) * SECOND))
        .drop_nulls()
    )

    def bucket_quotes(clock):
        return (
            quotes.with_columns(((pl.col(clock) + book_step - 1) // book_step).alias('bucket'))
            .group_by('start', 'bucket').agg(
                pl.struct('bid', 'ask', pl.col(clock).alias('update'))
                .sort_by(clock, 'row').last().alias('quote')
            ).unnest('quote').with_columns(pl.lit(clock).alias('clock'))
        )

    result = pl.concat([bucket_quotes('exchange'), bucket_quotes('receipt')]).sort(
        'clock', 'start', 'bucket'
    ).collect(engine='streaming')
    result.write_parquet(packed)
    return result


def load_trades(cache, day):
    # Use the Up tape consistently with the archived Up book.
    return (
        pl.scan_parquet(partition(cache, 'trades', day))
        .filter((pl.col('outcome') == 'yes') & pl.col('side').is_in(['BUY', 'SELL']) & (pl.col('size') > 0))
        .select(
            pl.col('market_slug').str.split_exact('-', 3).struct.field('field_3').cast(pl.Int64).alias('start'),
            pl.col('timestamp').cast(pl.Int64).alias('exchange'),
            pl.col('local_timestamp').cast(pl.Int64).alias('receipt'),
            pl.col('price'), pl.col('size'),
            pl.when(pl.col('side') == 'BUY').then(1).otherwise(-1).alias('direction'),
        ).filter((pl.col('exchange') >= pl.col('start') * SECOND)
                 & (pl.col('exchange') < (pl.col('start') + WINDOW) * SECOND))
        .collect()
    )


def sample_book(frame, times, book_step=BOOK_STEP):
    bucket = frame['bucket'].to_numpy()
    indices = np.searchsorted(bucket, times // book_step, side='right') - 1
    safe = np.maximum(indices, 0)
    fresh = (indices >= 0) & ((times - frame['update'].to_numpy()[safe]) <= 3 * SECOND)
    return tuple(np.where(fresh, frame[side].to_numpy()[safe], np.nan) for side in ('bid', 'ask'))


def midpoint(bid, ask):
    valid = (bid > 0) & (ask < 1) & (bid < ask)
    return np.where(valid, (bid + ask) * 0.5, np.nan)


def flow_features(trades, decision_times, fair, mid):
    arrived = trades.sort('receipt')
    receipts = arrived['receipt'].to_numpy()
    begin = np.searchsorted(receipts, decision_times - 5 * SECOND, side='right')
    end = np.searchsorted(receipts, decision_times, side='left')
    size = arrived['size'].to_numpy()

    def past_sum(values):
        totals = np.r_[0.0, values.cumsum()]
        return totals[end] - totals[begin]

    volume = past_sum(size)
    vwap = past_sum(size * arrived['price'].to_numpy()) / np.maximum(volume, 1e-9)
    vwap_shift = np.where(volume >= 50, 25 * np.clip(vwap - fair, -0.12, 0.12), 0)
    imbalance_shift = 3 * past_sum(size * arrived['direction'].to_numpy()) / (volume + 50)
    mid_shift = 25 * np.clip(np.where(np.isfinite(mid), mid, fair) - fair, -0.12, 0.12)
    zero = np.zeros(WINDOW)
    return {
        'fair': (zero, zero, zero),
        'vwap': (vwap_shift, zero, zero),
        'imbalance': (imbalance_shift, zero, zero),
        'vwap+imbalance': (np.clip(vwap_shift + imbalance_shift, -5, 5), zero, zero),
        'flow_guard': (zero, np.maximum(0, -imbalance_shift), np.maximum(0, imbalance_shift)),
        'midpoint_blend': (mid_shift, zero, zero),
    }


@njit
def replay(fair, rule, market_at_decision, market_at_arrival, tape, outcome, width, lag, touch,
           attribution=None, fill_log=None, improvement=None, decision_step=SECOND, decision_indices=None,
           order_stats=None):
    assert decision_step > 0 and SECOND % decision_step == 0 and lag >= 0
    decision_bid, decision_ask = market_at_decision
    arrival_bid, arrival_ask = market_at_arrival
    times, prices, quantities, directions, mid_before, mid_after = tape
    shift, bid_widen, ask_widen = rule
    price = np.array([-1, -1])  # Buy then sell, in cents.
    leaves = np.zeros(2)
    desired = np.array([-1, -1])
    sizes = np.zeros(2)
    keep = np.zeros(2, dtype=np.bool_)
    fair_when_posted = np.zeros(2)
    posted_at = np.zeros(2, dtype=np.int64)
    desired_inside = np.zeros(2, dtype=np.bool_)
    placed_inside = np.zeros(2, dtype=np.bool_)
    spreads = np.zeros(100, dtype=np.int64)
    position = 0.0
    cash = 0.0
    matches = 0
    bought = 0.0
    sold = 0.0
    marked_size = 0.0
    markout = 0.0
    drift_size = 0.0
    drift = 0.0
    n = 0
    stop_index = STOP_SECOND * SECOND // decision_step
    if decision_indices is None:
        assert lag <= decision_step
        decision_count = stop_index + 1
    else:
        assert decision_indices[0] == 0 and decision_indices[-1] == stop_index
        decision_count = len(decision_indices)
    for index in range(decision_count):
        decision = index if decision_indices is None else decision_indices[index]
        if decision_indices is not None and index > 0:
            assert decision > decision_indices[index - 1] and (decision - decision_indices[index - 1]) * decision_step >= lag
        # Process exchange prints before each decision, then during the cancel/replace delay.
        for phase in range(2):
            cutoff = decision * decision_step + phase * lag
            while n < len(times) and times[n] < cutoff:
                side = 0 if directions[n] == -1 else 1
                trade_through = (price[side] - prices[n]) * (1 - 2 * side)
                qualifies = trade_through >= -1e-7 if touch else trade_through > 1e-7
                if leaves[side] > 1e-8 and qualifies:
                    fill = min(leaves[side], quantities[n])
                    signed = fill * (1 - 2 * side)
                    position += signed
                    assert abs(position) <= POSITION_LIMIT + 1e-7
                    cash -= signed * price[side] / 100
                    leaves[side] -= fill
                    bought += fill if side == 0 else 0
                    sold += fill if side == 1 else 0
                    matches += 1
                    if fill_log is not None:
                        fill_log[n, 0] = signed
                        fill_log[n, 1] = price[side] / 100
                        if fill_log.shape[1] > 2:
                            fill_log[n, 2] = placed_inside[side]
                        if fill_log.shape[1] > 3:
                            fill_log[n, 3] = times[n] - posted_at[side]
                    if np.isfinite(mid_after[n]):
                        marked_size += fill
                        markout += signed * (mid_after[n] - price[side] / 100)
                        if np.isfinite(mid_before[n]):
                            drift_size += fill
                            drift += signed * (mid_after[n] - mid_before[n])
                            if attribution is not None:
                                fill_fair = fair[times[n] // decision_step]
                                if np.isfinite(fill_fair):
                                    attribution[0] += fill
                                    attribution[1] += signed * (fair_when_posted[side] - price[side] / 100)
                                    attribution[2] += signed * (fill_fair - fair_when_posted[side])
                                    attribution[3] += signed * (mid_before[n] - fill_fair)
                                    attribution[4] += signed * (mid_after[n] - mid_before[n])
                                    attribution[5] += signed * (outcome - mid_after[n])
                                    attribution[6] += signed * (outcome - price[side] / 100)
                n += 1

            if phase == 0:
                desired[:] = -1
                sizes[:] = 0.0
                keep[:] = False
                desired_inside[:] = False
                eligible = (decision < stop_index and np.isfinite(fair[decision])
                            and np.isfinite(decision_bid[decision]) and decision_bid[decision] < decision_ask[decision])
                if not eligible:
                    continue
                center = 100 * fair[decision] + shift[decision] - SKEW_CENTS_PER_SHARE * position
                bid = int(np.floor(min(center - width / 2 - bid_widen[decision],
                                       100 * decision_ask[decision] - 1) + 1e-7))
                ask = int(np.ceil(max(center + width / 2 + ask_widen[decision],
                                      100 * decision_bid[decision] + 1) - 1e-7))
                if improvement is not None:
                    inside_bids, inside_asks, min_edge, inside_only = improvement
                    next_bid, next_ask = inside_bids[decision], inside_asks[decision]
                    if next_bid > 0 and center - next_bid >= min_edge and (inside_only or next_bid > bid):
                        bid = next_bid
                        desired_inside[0] = True
                    elif inside_only:
                        bid = -1
                    if next_ask > 0 and next_ask - center >= min_edge and (inside_only or next_ask < ask):
                        ask = next_ask
                        desired_inside[1] = True
                    elif inside_only:
                        ask = -1
                    if bid >= ask > 0:
                        if center - bid > ask - center or (center - bid == ask - center and position <= 0):
                            ask = -1
                        else:
                            bid = -1
                candidates = (bid, ask)
                for side in range(2):
                    target = candidates[side]
                    if not 1 <= target <= 99:
                        continue
                    available = POSITION_LIMIT - (1 - 2 * side) * position
                    if target == price[side] and leaves[side] > 1e-8:
                        keep[side] = True
                        desired[side] = target
                    else:
                        # The old order could fill before cancellation becomes effective.
                        sizes[side] = min(ORDER_SIZE, available - leaves[side])
                        if sizes[side] >= ORDER_SIZE - 1e-8:
                            desired[side] = target
            else:
                for side in range(2):
                    target = desired[side]
                    if keep[side]:
                        continue
                    if order_stats is not None:
                        # Count one cancel for an order still resting and one submission for a desired replacement.
                        order_stats[0] += leaves[side] > 1e-8
                        order_stats[1] += target >= 0
                    if target < 0:
                        price[side] = -1
                        leaves[side] = 0
                    else:
                        noncrossing = (target < 100 * arrival_ask[decision] - 1e-7 if side == 0
                                       else target > 100 * arrival_bid[decision] + 1e-7)
                        if (noncrossing and np.isfinite(arrival_bid[decision])
                                and arrival_bid[decision] < arrival_ask[decision]):
                            price[side] = target
                            leaves[side] = sizes[side]
                            fair_when_posted[side] = fair[decision]
                            posted_at[side] = cutoff
                            ahead = (target > 100 * arrival_bid[decision] + 1e-7 if side == 0
                                     else target < 100 * arrival_ask[decision] - 1e-7)
                            placed_inside[side] = desired_inside[side] and ahead
                        else:
                            price[side] = -1
                            leaves[side] = 0
                if leaves[0] > 1e-8 and leaves[1] > 1e-8:
                    spreads[price[1] - price[0]] += 1
    return (cash + position * outcome, bought, sold, matches, position,
            marked_size, markout, drift_size, drift), spreads


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def write_summaries(output, rows):
    markets = pl.DataFrame(rows).with_columns((pl.col('bought') + pl.col('sold')).alias('shares'))
    settings = ['model', 'width_c', 'latency_ms', 'fills']
    metrics = [
        pl.len().alias('markets'),
        (pl.col('shares') > 0).sum().alias('active_markets'),
        pl.sum('shares', 'pnl', 'fill_count'),
        pl.col('end_inventory').abs().mean().alias('mean_abs_inventory'),
        (100 * pl.sum('pnl') / pl.sum('shares')).alias('pnl_c_share'),
        (100 * pl.sum('markout_5s_dollars') / pl.sum('markout_shares')).alias('markout5_c'),
        (100 * pl.sum('midpoint_drift_5s_dollars') / pl.sum('drift_shares')).alias('mid_drift5_c'),
    ]
    for filename, keys in [('summary.csv', settings), ('daily.csv', ['day_utc', *settings])]:
        markets.group_by(keys).agg(metrics).sort(keys).write_csv(output / filename)


def run_day(cache, day, markets, fair_value, quick):
    books = load_books(cache, day).partition_by(['clock', 'start'], as_dict=True)
    trades = load_trades(cache, day).partition_by('start', as_dict=True)
    measures = ('pnl', 'bought', 'sold', 'fill_count', 'end_inventory', 'markout_shares',
                'markout_5s_dollars', 'drift_shares', 'midpoint_drift_5s_dollars')
    rows, calibration = [], []
    configs = [(model, width, lag, False) for model in MODELS for width in (2, 4, 6) for lag in (250_000, SECOND)]
    configs += [(model, 4, 250_000, True) for model in MODELS]
    if quick:
        configs = [('fair', 4, 250_000, False), ('vwap', 4, 250_000, False)]
        markets = markets.head(12)
    actual = np.zeros(1001, dtype=np.int64)
    spread_counts = {config: np.zeros(100, dtype=np.int64) for config in configs}
    for record in markets.iter_rows(named=True):
        start = int(record['start_time'].timestamp())
        slug = record['market_slug']
        outcome = int(record['winning_outcome'] == 'yes')
        if ('receipt', start) not in books or ('exchange', start) not in books or (start,) not in trades:
            continue
        observed = books['receipt', start]
        exchange = books['exchange', start]
        decisions = start * SECOND + np.arange(WINDOW) * SECOND
        market_quotes = sample_book(observed, decisions)
        mid = midpoint(*market_quotes)
        for spread in np.rint(1000 * (market_quotes[1] - market_quotes[0])[np.isfinite(mid)]).astype(int):
            actual[spread] += 1
        fair, twap_result = fair_value.probabilities(start)
        if not np.isfinite(fair).any():
            continue
        trade_rows = trades[start,]
        features = flow_features(trade_rows, decisions, fair, mid)
        trade_rows = trade_rows.sort('exchange', 'receipt')
        trades_at = trade_rows['exchange'].to_numpy()
        arrivals = {
            lag: sample_book(exchange, decisions + lag) for lag in {config[2] for config in configs}
        }
        tape = (
            trades_at - start * SECOND, 100 * trade_rows['price'].to_numpy(),
            trade_rows['size'].to_numpy(), trade_rows['direction'].to_numpy(),
            midpoint(*sample_book(exchange, trades_at - 1)),
            midpoint(*sample_book(exchange, trades_at + 5 * SECOND)),
        )
        for second in CALIBRATION_TIMES:
            if np.isfinite(fair[second]) and np.isfinite(mid[second]):
                calibration.append({'day_utc': str(day), 'market': slug, 'elapsed_s': second,
                                    'outcome': outcome, 'fair': fair[second], 'book_mid': mid[second],
                                    'vwap_adjusted': np.clip(fair[second] + features['vwap'][0][second] / 100, 0, 1),
                                    'imbalance_adjusted': np.clip(fair[second] + features['imbalance'][0][second] / 100, 0, 1),
                                    'combined_adjusted': np.clip(fair[second] + features['vwap+imbalance'][0][second] / 100, 0, 1),
                                    'exact_twap_match': '' if twap_result is None else int(twap_result == outcome)})
        for config in configs:
            model, width, lag, touch = config
            metrics, spreads = replay(fair, features[model], market_quotes, arrivals[lag],
                                      tape, outcome, width, lag, touch)
            spread_counts[config] += spreads
            rows.append({'day_utc': str(day), 'market': slug, 'model': model, 'width_c': width,
                         'latency_ms': lag // 1000, 'fills': 'touch' if touch else 'through',
                         **dict(zip(measures, metrics)), 'two_sided_seconds': int(spreads.sum())})
    return rows, calibration, spread_counts, actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/btc5m'))
    parser.add_argument('--start', type=date.fromisoformat, default=date(2026, 8, 18))
    parser.add_argument('--days', type=int, default=4)
    parser.add_argument('--quick', action='store_true', help='First 12 markets and two quoting rules per day')
    args = parser.parse_args()
    if args.days < 1:
        parser.error('--days must be positive')
    days = [args.start + timedelta(days=n) for n in range(args.days)]
    reference_days = [args.start - timedelta(days=1)] + days
    fair_value = FairValue(load_chainlink(args.cache, 'chainlink_streams', reference_days),
                           load_chainlink(args.cache, 'chainlink_streams_twap60s', reference_days))
    markets = pl.read_parquet(data_file(args.cache, 'markets.parquet'))
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for day in days:
        subset = markets.filter(pl.col('start_time').dt.date() == day)
        rows, calibration, spread_counts, actual = run_day(args.cache, day, subset, fair_value, args.quick)
        if not rows:
            raise ValueError(f'No usable markets for {day}')
        all_rows.extend(rows)
        write_csv(args.output / f'markets-{day}.csv', rows)
        write_csv(args.output / f'calibration-{day}.csv', calibration)
        write_csv(args.output / f'spreads-{day}.csv', [
            {'model': model, 'width_c': width, 'latency_ms': lag // 1000,
             'fills': 'touch' if touch else 'through', 'observed_width_c': spread,
             'seconds': int(histogram[spread])}
            for (model, width, lag, touch), histogram in spread_counts.items()
            for spread in np.flatnonzero(histogram)
        ] + [
            {'model': 'historical_book', 'width_c': '', 'latency_ms': '', 'fills': '',
             'observed_width_c': spread / 10, 'seconds': int(actual[spread])}
            for spread in np.flatnonzero(actual)
        ])
        print(f'{day}: replayed {len({row["market"] for row in rows})}/{len(subset)} markets', flush=True)
    write_summaries(args.output, all_rows)


if __name__ == '__main__':
    main()
