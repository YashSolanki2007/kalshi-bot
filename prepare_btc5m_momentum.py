"""Build pre-boundary BTC features. Needs curl, NumPy and Polars."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
import polars as pl

from analyze_btc5m_transitions import OUT, STEP, epoch, write_rows

BINANCE = "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s/"
PMDATA = ("https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data/"
          "resolve/f846bf0a142e3697b463b28f327542d315ea0d7f/")
FIRST = date(2026, 8, 14)
LAST = date(2026, 12, 14)
DEST = OUT / "signals"


def download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fsSL", "--max-time", "90", "--retry", "3", url, "-o", str(tmp)], check=True)
        tmp.replace(path)
    return path


def binance_day(day, cache):
    name = f"BTCUSDT-1s-{day}.zip"
    path = download(BINANCE + name, cache / name)
    checksum = download(BINANCE + name + ".CHECKSUM", cache / (name + ".CHECKSUM"))
    if sha256(path.read_bytes()).hexdigest() != checksum.read_text().split()[0]:
        raise ValueError(f"Checksum failed for {name}")
    with ZipFile(path) as z:
        raw = pl.read_csv(z.read(name[:-3] + "csv"), has_header=False, columns=[0, 4, 6])
    starts, close, ends = [s.to_numpy() for s in raw]
    midnight = epoch(day.isoformat())
    if not np.array_equal(starts, (midnight + np.arange(86400)) * 1_000_000):
        raise ValueError(f"Missing or shifted bars for {day}")
    if not np.all(ends == starts + 999999) or not np.all(close > 0):
        raise ValueError(f"Bad close time or value for {day}")
    # Exactly 300 bars per market. The last one finishes one microsecond before T.
    blocks = close.reshape(-1, STEP)
    result = []
    for i, prices in enumerate(blocks):
        t = midnight + (i+1)*STEP
        row = {"start": t, "last_close": prices[-1]}
        for delay in (0, 2):
            j = STEP - delay
            for k in (10, 20, 30):
                row[f"ret{k}_lag{delay}"] = (prices[j-1]/prices[j-1-k]-1)*10000
            # Calculate in cents to keep exact ties from turning into tiny moves.
            cents = np.rint(prices[j-60:j]*100).astype(np.int64)
            row[f"gap_lag{delay}"] = (cents[-1]*60/cents.sum()-1)*10000
        result.append(row)
    return result


def chainlink_day(day, cache):
    name = f"chainlink_streams/date={day}/BTCUSD.parquet"
    path = download(PMDATA + name, cache / name)
    return (pl.read_parquet(path).select(
        (pl.col("observationsTimestamp").cast(pl.Int64) // 1_000_000).alias("obs"),
        pl.col("receiveMicrosecondTimestamp").cast(pl.Int64).alias("receipt"),
        (pl.col("price").cast(pl.Float64) / 1e18).alias("px")))


def chainlink_features(frames):
    # Select the last observation actually received before each cutoff.
    ticks = pl.concat(frames).sort("receipt").unique("obs", keep="first", maintain_order=True)
    obs, receipt, price = [s.to_numpy() for s in ticks]
    if np.any(np.diff(obs) <= 0):
        raise ValueError("Out-of-order Chainlink observations")
    rows = []
    for t in range(epoch(FIRST.isoformat())+STEP, epoch("2026-08-22")+1, STEP):
        row = {"start": t}
        for k in (0, 10, 20, 30):
            i = np.searchsorted(receipt, (t-k)*1_000_000, side="left") - 1
            if i < 0 or not 0 < t-k-obs[i] <= 4:
                break
            if k == 0:
                row["age_s"] = t-obs[i]
                row["spot"] = price[i]
            else:
                row[f"ret{k}_lag0"] = (row["spot"]/price[i]-1)*10000
        else:
            rows.append(row)
    return rows


def main(cache):
    DEST.mkdir(exist_ok=True, parents=True)
    days = [FIRST + timedelta(days=i) for i in range((LAST-FIRST).days+1)]
    with ThreadPoolExecutor(6) as pool:
        batches = pool.map(lambda day: binance_day(day, cache), days)
        data = [row for batch in batches for row in batch]
        print("Verified Binance dates", len(days), "intervals", len(data), flush=True)
        write_rows(DEST / "binance.csv", data, list(data[0]))
        frames = list(pool.map(lambda day: chainlink_day(day, cache), days[:8]))
        check = chainlink_features(frames)
        print("Chainlink intervals with fresh ticks", len(check))
        write_rows(DEST / "chainlink.csv", check, list(check[0]))
    # Optional cross-check using the four receipt-clock Up books from the prior replay.
    files = [cache / f"btc5m-bbo-250ms-v1-2026-08-{d}.parquet" for d in range(18, 22)]
    if all(p.exists() for p in files):
        books = (pl.read_parquet(files)
                 .filter((pl.col("clock") == "receipt") & (pl.col("bucket") <= pl.col("start")*4))
                 .sort("bucket").group_by("start").last()
                 .with_columns((pl.col("start")*1_000_000-pl.col("update")).alias("age_us"))
                 .filter(pl.col("age_us").is_between(0, 3_000_000) & (pl.col("bid") > 0)
                         & (pl.col("ask") < 1) & (pl.col("bid") < pl.col("ask")))
                 .select("start", "bid", "ask", "age_us").sort("start"))
        books.write_csv(DEST / "opening_books.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "btc5m-prices")
    main(parser.parse_args().cache)
