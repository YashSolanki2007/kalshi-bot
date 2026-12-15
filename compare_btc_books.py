"""Compare simultaneous BTC Up bid, ask and midpoint changes. Six staggered UTC hours."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import subprocess
import numpy as np
import polars as pl
from fetch_cross_market import FIRST, REVISIONS, ROOT, iso, write_rows

def sample(pair):
    t,h=pair
    day,hour=iso(t)[:10],iso(t)[11:13]
    file=cache/f"book_{h}_{day}_{hour}.parquet"
    url=(f"https://huggingface.co/datasets/estradax/polymarket-{h}m-updown/resolve/{REVISIONS[h]}/"
         f"data/book_changes/{day}/{hour}.parquet")
    if not file.exists():
        temp=file.with_suffix(".part")
        subprocess.run(["curl","-fsSL","--retry","3","--max-time","240",url,"-o",str(temp)],check=True)
        temp.replace(file)
    return file

def grid(path,h,t):
    c=pl.col
    b=(pl.scan_parquet(path).filter((c("coin")=="btc")&(c("outcome")=="up"))
        .select(c("slug").str.split("-").list.last().cast(pl.Int64).alias("start"),
                c("ts").dt.epoch("ms").alias("ms"),"seq","best_bid","best_ask")
        .filter((c("ms")>=1000*c("start")) & (c("ms")<1000*(c("start")+60*h)))
        .sort("ms","seq").collect())
    ticks=np.arange(t,t+3600)
    # Sample at each second's end, excluding stale, empty or crossed books.
    ms=ticks*1000+999
    stamps=b["ms"].to_numpy()
    idx=np.searchsorted(stamps,ms,side="right")-1
    bid,ask=[b[k].to_numpy()[idx] for k in ["best_bid","best_ask"]]
    valid=(idx>=0)&(ms-stamps[idx]<=2000)&(bid>0)&(ask<1)&(ask>bid)&(b["start"].to_numpy()[idx]==ticks//(60*h)*(60*h))
    return np.where(valid[:,None],np.column_stack((bid,ask,(bid+ask)/2)),np.nan)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,required=True)
    cache=parser.parse_args().cache
    times=[FIRST+d*(86400+14400) for d in range(6)]
    data=[]
    with ThreadPoolExecutor(4) as pool:
        jobs={(t,h):pool.submit(sample,(t,h)) for t in times for h in [5,15]}
        for t in times:
            data.append(np.stack([grid(jobs[t,h].result(),h,t) for h in (5,15)],axis=1))
            print(iso(t),flush=True)
    out=[]
    for lag in [1,5,10]:
        pairs=np.array(data).reshape(-1,300,2,3)
        diff=(pairs[:,lag::lag]-pairs[:,:-lag:lag]).reshape(-1,2,3)
        for k,label in enumerate(("bid","ask","mid")):
            z=diff[:,:,k]
            x,y=z[np.isfinite(z).all(axis=1)].T
            pos=x>1e-7
            out.append(dict(seconds=lag,metric=label,n=len(x),corr=np.corrcoef(x,y)[0,1],
                            btc5_rose=pos.sum(),btc15_rose_given_5_rose=(y[pos]>1e-7).mean(),
                            flat_given_5_rose=(abs(y[pos])<=1e-7).mean(),fell_given_5_rose=(y[pos]<-1e-7).mean()))
    write_rows(ROOT/"book_moves.csv",out,list(out[0]))
