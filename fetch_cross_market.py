"""Collect complete UTC days shared by both purplefox archives and Gamma outcomes."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from analyze_btc5m_transitions import epoch, iso, request, write_rows

ROOT = Path("output/btc5m/cross_market")
FIRST, END = epoch("2026-12-08"), epoch("2026-12-14")
MID = epoch("2026-12-11")
REVISIONS = {5:"e66f3e5e608283eadafde2cd6d41b673f0f3dbec",15:"b2f23bffe7b6fabe9e47ff3130edfa690cc8ada7"}
SERIES = [(coin,h) for coin in ["btc","eth","sol","xrp"] for h in REVISIONS]
GAMMA = "https://gamma-api.polymarket.com/events"


def fetch_hour(pair):
    h, t = pair
    day, hour = iso(t)[:10], iso(t)[11:13]
    url = (f"https://huggingface.co/datasets/estradax/polymarket-{h}m-updown/"
           f"resolve/{REVISIONS[h]}/data/fills/{day}/{hour}.parquet")
    path = CACHE/f"{h}_{day[-2:]}_{hour}.parquet"
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(["curl","-fsSL","--retry","4","--max-time","120",url,"-o",str(tmp)],check=True)
        tmp.replace(path)


def convert(e):
    m, = e["markets"]
    names,px = json.loads(m["outcomes"]),list(map(float,json.loads(m["outcomePrices"])))
    if not m["closed"] or sorted(names)!=["Down","Up"] or sorted(px)!=[0,1]:
        return None
    slug=e["slug"]
    asset,_,dur,ts=slug.split("-")
    assert slug==m["slug"] and m["endDate"]==iso(int(ts)+int(dur[:-1])*60)
    return dict(slug=slug,start=int(ts),series=asset+dur,up=int(names[px.index(1)]=="Up"),
                feed=m["resolutionSource"].split("/")[-1],condition_id=m["conditionId"])


def outcomes(pool):
    def event(slug):
        return request(GAMMA+"/slug/"+slug,True)
    ids={(a,h):event(f"{a}-updown-{h}m-{FIRST}")["series"][0]["id"] for a,h in SERIES}
    print(ids,flush=True)
    def part(task):
        a,h,t=task
        args=dict(series_id=ids[a,h],closed="true",limit=100,end_date_min=iso(t+1),
                  end_date_max=iso(t+96*h*60),order="endDate",ascending="false")
        events=request(GAMMA+"?"+urlencode(args))
        assert len(events)<100
        return [convert(e) for e in events]
    tasks=[(a,h,t) for a,h in SERIES for t in range(FIRST,END,96*h*60)]
    rows=[r for batch in pool.map(part,tasks) for r in batch if r]
    expected={f"{a}-updown-{h}m-{t}" for a,h in SERIES for t in range(FIRST,END,h*60)}
    missing=expected-{r["slug"] for r in rows}
    for e in pool.map(event,missing):
        if e and (r:=convert(e)):
            rows.append(r)
    assert len(rows)==len(set(r["slug"] for r in rows)) and all(r["slug"] in expected for r in rows)
    write_rows(ROOT/"outcomes.csv",sorted(rows,key=lambda r:r["slug"]),list(rows[0]))
    print("Resolved",len(rows),"expected",len(expected),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    CACHE=p.parse_args().cache
    CACHE.mkdir(parents=True,exist_ok=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        tasks=[(h,t) for t in range(FIRST,END,3600) for h in REVISIONS]
        jobs=[pool.submit(fetch_hour,pair) for pair in tasks]
        with ThreadPoolExecutor(4) as gamma:
            outcomes(gamma)
        for i,j in enumerate(jobs,1):
            j.result()
            if i%48==0:
                print("Files",i,flush=True)
