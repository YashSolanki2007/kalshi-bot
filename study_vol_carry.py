"""Lagged BTC volatility, same-cutoff persistence and horizon-specific damping."""
import argparse
import csv
from pathlib import Path
from datetime import timedelta
from zipfile import ZipFile
from hashlib import sha256
import polars as pl
import numpy as np
from prepare_btc5m_momentum import FIRST,LAST,BINANCE,download,epoch
from analyze_inside_vol import Feed, DAYS, SECOND

OUT=Path('output/btc5m/vol_carry')
OUT.mkdir(exist_ok=True,parents=True)
HIST=288


def save(file,rows):
    with open(OUT/(file+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def binance(cache):
    data=[]; prev=None
    for i in range((LAST-FIRST).days+1):
        d=FIRST+timedelta(days=i)
        name=f'BTCUSDT-1s-{d}.zip'
        path=download(BINANCE+name,cache/name)
        digest=download(BINANCE+name+'.CHECKSUM',cache/(name+'.CHECKSUM'))
        assert sha256(path.read_bytes()).hexdigest()==digest.read_text().split()[0]
        with ZipFile(path) as z:
            bars=pl.read_csv(z.read(name[:-3]+'csv'),has_header=False,columns=[0,4,6])
        start,p,end=[k.to_numpy() for k in bars]
        assert np.array_equal(start,(epoch(str(d))+np.arange(86400))*SECOND)
        assert np.all(end==start+SECOND-1) and (p>0).all()
        log=1e4*np.log(p)
        r2=np.diff(log,prepend=prev if prev is not None else np.nan)**2
        data.append(r2.reshape(288,300))
        prev=log[-1]
    r2=np.vstack(data)
    minute=np.sqrt(r2.reshape(-1,5,60).sum(axis=2))
    # Two-second delay sensitivity using a rolling 300s window ending before the boundary.
    lag=np.sqrt(np.roll(r2.ravel(),2).reshape(-1,300).sum(axis=1))
    lag[0]=np.nan
    return epoch(str(FIRST))+np.arange(len(r2))*300,minute,np.r_[np.nan,lag[:-1]]


def chain(cache):
    feed=Feed(cache)
    t=np.arange(epoch(DAYS[0]),epoch(DAYS[-1])+86400,300)
    m=np.column_stack([feed.rv(t+h*60,60) for h in range(1,6)])
    return t,m,feed.available(t*SECOND,300)


def rolling(x,percent):
    # At start i use i-289,...,i-2. Neither member of the adjacent pair sets the bar.
    windows=np.lib.stride_tricks.sliding_window_view(x,HIST)
    return np.r_[np.full(HIST+1,np.nan),np.quantile(windows[:-2],percent,axis=1)]


def bootstrap(t,condition,outcome):
    # Resample whole UTC dates.
    _,ix=np.unique(t//86400,return_inverse=True)
    n=ix.max()+1
    draw=np.random.default_rng(119).integers(n,size=(4000,n))
    def total(v): return np.bincount(ix,weights=v)[draw].sum(axis=1)
    high=total(condition*outcome)/total(condition)
    base=total(outcome)/total(np.ones(len(t)))
    return np.percentile(high,[2.5,97.5]).tolist()+np.percentile(high-base,[2.5,97.5]).tolist()


def tables(t,m,available,source):
    rv=np.sqrt((m*m).sum(axis=1))
    previous=np.r_[np.nan,rv[:-1]]
    bar=rolling(rv,.8)
    rows=[]; forecasts=[]; records=[]
    ok=np.isfinite(bar+rv+previous+available)
    minutes=np.column_stack([rolling(x,.8) for x in m.T])
    for i in np.where(np.isfinite(bar+available))[0]:
        records.append(dict(start=t[i],previous=previous[i],observable=available[i],threshold=bar[i],
            signal=int(available[i]>bar[i]),next_rv=rv[i],**{f'min{k+1}':m[i,k] for k in range(5)}))
    save(source+'_signals',records)
    for label,v in [('exact',previous),('observable',available)]:
        for b in [.7,.8,.9]:
            cut=bar if b==.8 else rolling(rv,b)
            active=v>cut
            for j in range(6):
                if j and b!=.8:continue
                target=rv if not j else m[:,j-1]
                level=cut if not j else minutes[:,j-1]
                y=target[ok]; high=active[ok]; event=y>level[ok]
                norm=v[ok]/(1. if not j else np.sqrt(5))
                lo,hi,dl,dh=bootstrap(t[ok],high,event)
                rows.append(dict(source=source,signal=label,percentile=int(100*b),minute=j,n=len(y),
                    high_n=int(high.sum()),high_next_high=int(event[high].sum()),base=event.mean(),
                    after_high=event[high].mean(),after_other=event[~high].mean(),low=lo,high=hi,
                    lift_low=dl,lift_high=dh,median_all=np.median(y),median_after_high=np.median(y[high]),
                    median_after_other=np.median(y[~high]),median_prior_normalized=np.median(norm[high]),
                    median_multiplier=np.median(y[high]/norm[high]),below_previous=(y[high]<norm[high]).mean(),
                    corr=np.corrcoef(v[ok],y)[0,1]))
                if label=='exact' and b==.8 and source=='binance':
                    # First 60 UTC days calibrate a simple multiplier. Evaluate on later high signals.
                    fit=high&(t[ok]<t[0]+60*86400)
                    test=high&~fit
                    damp=np.median(y[fit]/norm[fit])
                    typical=rolling(target,.5)[ok]
                    # Multiplicative forecast and two baselines on exactly the same rounds.
                    def mae(pred): return abs(pred[test]-y[test]).mean()
                    forecasts.append(dict(minute=j,calibration_n=fit.sum(),test_n=test.sum(),damp=damp,
                            mae_raw=mae(norm),mae_damped=mae(damp*norm),mae_typical=mae(typical),
                            actual_median_ratio=np.median(y[test]/norm[test])))
    if forecasts:save('damping',forecasts)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True,type=Path)
    cache=p.parse_args().cache
    rows=tables(*chain(cache),'chainlink')
    save('persistence',rows)
    rows+=tables(*binance(cache),'binance')
    save('persistence',rows)
