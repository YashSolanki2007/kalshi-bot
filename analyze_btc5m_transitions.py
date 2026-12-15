"""BTC five-minute transitions from closed Polymarket Gamma events (series 10684).

Run with --fetch to download the history, or without arguments to analyze the
saved CSV offline. Requires curl for downloads, numpy and scipy for inference.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time

STEP = 300
BLOCK = 96 * STEP
OUT = Path("output/btc5m/transitions")
FIELDS = ["start", "slug", "market_id", "winner", "feed", "closed_time", "price_to_beat", "final_price"]


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def epoch(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def write_rows(path, rows, fields):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def parse_event(event):
    slug = event["slug"]
    if not re.fullmatch(r"btc-updown-5m-\d+", slug):
        return None
    start = int(slug.rsplit("-", 1)[1])
    m, = event["markets"]
    if start % STEP or m["slug"] != slug or m["endDate"] != iso(start + STEP):
        raise ValueError(f"Inconsistent market time or slug: {slug}, {m['endDate']}")
    prices = [float(x) for x in json.loads(m["outcomePrices"] or "[]")]
    labels = json.loads(m["outcomes"])
    winner = ""
    if m["closed"] and sorted(prices) == [0, 1] and sorted(labels) == ["Down", "Up"]:
        winner = labels[prices.index(1)]
    meta = event.get("eventMetadata") or {}
    return dict(start=start, slug=slug, market_id=m["id"], winner=winner,
                feed=(m.get("resolutionSource") or "").rstrip("/").split("/")[-1],
                closed_time=m.get("closedTime"), price_to_beat=meta.get("priceToBeat"),
                final_price=meta.get("finalPrice"))


def request(url, allow_missing=False):
    for attempt in range(5):
        try:
            raw = subprocess.check_output(["curl", "-sS", "--compressed", "--max-time", "40",
                                           "-w", "%{http_code}", url])
            if allow_missing and raw[-3:] == b"404":
                return None
            if raw[-3:] != b"200":
                raise ValueError(f"HTTP {raw[-3:]} for {url}")
            return json.loads(raw[:-3])
        except (subprocess.CalledProcessError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def fetch_block(start):
    # Intervals [start, start + 8h) have end dates in (start, start + 8h].
    url = ("https://gamma-api.polymarket.com/events?series_id=10684&closed=true"
           "&limit=100&order=endDate&ascending=false"
           f"&end_date_min={iso(start + 1)}&end_date_max={iso(start + BLOCK)}")
    events = request(url)
    if not isinstance(events, list) or len(events) >= 100:
        raise ValueError(f"Check pagination at {url}")
    rows = [row for e in events if (row := parse_event(e)) is not None]
    if any(not start <= r["start"] < start + BLOCK for r in rows):
        raise ValueError(f"Time filter failed at {url}")
    return rows


def lookup(start):
    event = request(f"https://gamma-api.polymarket.com/events/slug/btc-updown-5m-{start}", True)
    if event and event.get("closed") and any(s["id"] == "10684" for s in event["series"]):
        return parse_event(event)


def fetch(first, stop, cache):
    cache.mkdir(parents=True, exist_ok=True)

    def cached(t):
        path = cache / f"{t}.csv"
        if not path.exists():
            rows = fetch_block(t)
            write_rows(path.with_suffix(".part"), rows, FIELDS)
            path.with_suffix(".part").replace(path)
        with path.open() as f:
            return list(csv.DictReader(f))

    data = []
    blocks = range(stop - BLOCK, first - 1, -BLOCK)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, rows in enumerate(pool.map(cached, blocks), 1):
            data.extend(rows)
            if i % 60 == 0 or i == len(blocks):
                print(f"{i}/{len(blocks)} blocks, {len(data)} markets", flush=True)
    times = sorted(int(row["start"]) for row in data)
    # Check short holes by slug. Never interpolate results across missing markets.
    holes = [t for a, b in zip(times, times[1:]) if b - a <= 86400
             for t in range(a + STEP, b, STEP)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        data.extend(row for row in pool.map(lookup, holes) if row)
    data.sort(key=lambda row: int(row["start"]))
    if len({int(row["start"]) for row in data}) != len(data):
        raise ValueError("Duplicate market timestamps")
    OUT.mkdir(parents=True, exist_ok=True)
    write_rows(OUT / "markets.csv", data, FIELDS)


def summarize(label, rows):
    """Cluster influence scores by UTC day to allow within-day dependence."""
    import numpy as np
    from scipy.stats import t

    # Keep transitions across midnight and assign them to the day of the next market.
    pairs = [(int(b["start"]) // 86400, a["winner"] == "Up", b["winner"] == "Up")
             for a, b in zip(rows, rows[1:]) if int(b["start"]) - int(a["start"]) == STEP]
    if not pairs:
        raise ValueError(f"No adjacent pairs for {label}")
    day, prev, nxt = map(np.array, zip(*pairs))
    days, group = np.unique(day, return_inverse=True)
    n = len(days)
    result = dict(sample=label, first_utc=iso(int(rows[0]["start"])), last_utc=iso(int(rows[-1]["start"])),
                  markets=len(rows), pairs=len(pairs), uu=int(sum(prev & nxt)), ud=int(sum(prev & ~nxt)),
                  du=int(sum(~prev & nxt)), dd=int(sum(~prev & ~nxt)), p_up=nxt.mean())

    def rate_and_scores(mask):
        p = nxt[mask].mean()
        scores = np.bincount(group, weights=mask * (nxt - p)) / mask.sum()
        return p, scores

    def interval(name, estimate, scores):
        result[name] = estimate
        if n > 1:
            se = np.linalg.norm(scores) * np.sqrt(n / (n - 1))
            radius = t.ppf(0.975, n - 1) * se
            result[name + "_lo"] = estimate - radius
            result[name + "_hi"] = estimate + radius
            if name == "difference" and se > 0:
                result["p_two_sided"] = 2 * t.sf(abs(estimate / se), n - 1)

    up, up_scores = rate_and_scores(prev)
    down, down_scores = rate_and_scores(~prev)
    interval("up_after_up", up, up_scores)
    interval("up_after_down", down, down_scores)
    interval("difference", up - down, up_scores - down_scores)
    return result


def analyze():
    with (OUT / "markets.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["winner"] in ("Up", "Down")]
    times = [int(r["start"]) for r in rows]
    if times != sorted(set(times)) or any(ts % STEP for ts in times):
        raise ValueError("Expected ordered, unique five-minute timestamps")
    feeds = {"snapshot": "btc-usd", "30s": "btc-usd-twap-30s-streams", "60s": "btc-usd-twap-60s-streams"}
    current = [r for r in rows if r["feed"] == feeds["60s"]]
    results = [summarize("all", rows)]
    for name, feed in feeds.items():
        results.append(summarize(name, [r for r in rows if r["feed"] == feed]))
    for month in sorted({iso(int(r["start"]))[:7] for r in current}):
        results.append(summarize(month, [r for r in current if iso(int(r["start"]))[:7] == month]))
    write_rows(OUT / "summary.csv", results, list(results[0]))
    for r in results:
        print(f"{r['sample']:>9} {r['pairs']:6,d} pairs   P(Up) {r['p_up']:.3%}   "
              f"after Up {r['up_after_up']:.3%} ({r['up_after_up_lo']:.3%}, {r['up_after_up_hi']:.3%})   "
              f"after Down {r['up_after_down']:.3%}   difference {r['difference']:+.3%} "
              f"({r['difference_lo']:+.3%}, {r['difference_hi']:+.3%})   p={r['p_two_sided']:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Refresh the frozen 2025-12-18 to 2026-12-14 UTC sample")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "btc5m-gamma")
    args = parser.parse_args()
    if args.fetch:
        fetch(epoch("2025-12-18"), epoch("2026-12-15"), args.cache)
    analyze()
