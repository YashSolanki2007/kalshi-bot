"""Find a recent maker fill for each historical address. Negative results are inconclusive."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import urlencode

from analyze_btc5m_transitions import epoch, iso, write_rows

DEST = Path("output/btc5m/wallets/persistence")
START, END = epoch("2026-12-08"), epoch("2026-12-15")


def fetch(addr, takers, cursor=None):
    args = dict(user=addr, start=START, end=END-1, limit=1000, taker_only=str(takers).lower())
    if cursor:
        args["cursor"] = cursor
    url = "https://data-api.polymarket.com/v2/trades?" + urlencode(args)
    time.sleep(.2)
    response = subprocess.check_output(["curl", "-fsSL","--retry","3","--max-time","40","--compressed",url])
    page = json.loads(response)
    ts = [r["timestamp"] for r in page["data"]]
    if ts != sorted(ts, reverse=True) or any(t < START or t >= END for t in ts):
        raise ValueError("Unexpected time filter or trade order")
    return page["data"], page["pagination"].get("next_cursor")


def check(addr):
    row = dict(wallet=addr, status="", observed_rows=0, btc5m_trade_seen=False,
               example_market="", block_utc="", transaction_hash="")
    cursor = tc = None
    known = set()
    floor = END
    for _ in range(20):
        trades,cursor = fetch(addr,False,cursor)
        row["observed_rows"] += len(trades)
        btc = [r for r in trades if r["proxy_wallet"].lower()==addr and r["slug"].startswith("btc-updown-5m-")
               and START <= int(r["slug"].split("-")[-1]) < END and r["transaction_hash"]]
        if btc:
            row["btc5m_trade_seen"] = True
            # Cover the entire second at the oldest candidate to avoid pagination ties.
            while floor >= btc[-1]["timestamp"]:
                tk,tc=fetch(addr,True,tc)
                known.update(r["transaction_hash"] for r in tk if r["proxy_wallet"].lower()==addr)
                floor=tk[-1]["timestamp"] if tc else START-1
            for r in btc:
                if r["transaction_hash"] not in known:
                    row.update(status="maker_seen", example_market=r["slug"],block_utc=iso(r["timestamp"]),
                               transaction_hash=r["transaction_hash"])
                    return row
        if not cursor:
            break
    row["status"]="partial" if cursor else "no_maker_seen"
    return row


if __name__ == "__main__":
    with (DEST/"screen_activity.csv").open() as f:
        addresses=[r["wallet"] for r in csv.DictReader(f)]
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(check,addresses))
    write_rows(DEST/"december_check.csv",rows,list(rows[0]))
    from collections import Counter
    print(Counter((r["status"], r["btc5m_trade_seen"]) for r in rows))
