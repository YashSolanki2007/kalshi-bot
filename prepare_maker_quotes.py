"""Prepare BTC 5m data from the PMData archive and cached exchange / receipt books."""
import argparse
from pathlib import Path
import numpy as np
import polars as pl
from numba import njit
from analyze_btc5m_wallets import C, START, DAYS, match, source, EXCHANGE
from backtest_btc5m import load_books, SECOND

OUT=Path('output/btc5m/maker_quotes')
STEP=10_000


@njit
def sweep(px,sz,offsets):
    # VWAP of exactly 100 shares from the inside out. A thin side gives no signal.
    out=np.full(len(offsets)-1,np.nan)
    for i in range(len(out)):
        cash=0.
        left=100.
        for k in range(offsets[i],offsets[i+1]):
            take=min(left,sz[k])
            cash+=px[k]*take
            left-=take
            if left<=1e-9:
                out[i]=cash/100.
                break
    return out


def depth(s,side):
    px=s[side+'_prices']
    sz=s[side+'_sizes']
    assert (px.list.len()==sz.list.len()).all()
    # Drop empty sides earlier, so exploding gives no null placeholders.
    offsets=np.r_[0,px.list.len().to_numpy().astype(np.int64).cumsum()]
    return sweep(px.explode().to_numpy(),sz.explode().to_numpy(),offsets)


def make_depth(cache,day,dest):
    raw=pl.scan_parquet(source(cache,'l2',day))
    raw=(raw.filter(C('event_type').is_in(['book','tick_size_change']))
         .select(START,'event_type','new_tick_size',C('timestamp').cast(pl.Int64).alias('ts'),
                 C('local_timestamp').cast(pl.Int64).alias('receipt'),
                 'bid_prices','ask_prices','bid_sizes','ask_sizes').collect())
    tick=raw.filter(C('event_type')=='tick_size_change')
    assert set(tick['new_tick_size'])<= {'0.001'}
    tick.group_by('start').agg(C('ts').min(),C('receipt').min()).write_parquet(dest/'tick.parquet')
    s=raw.filter((C('event_type')=='book')&(C('bid_prices').list.len()>0)&(C('ask_prices').list.len()>0))
    d=s.select('start','receipt','ts',C('bid_prices').list.first().alias('bid'),
               C('ask_prices').list.first().alias('ask'),C('bid_sizes').list.first().alias('bq'),
               C('ask_sizes').list.first().alias('aq')).with_columns(
                   pl.Series('depth_bid',depth(s,'bid')),pl.Series('depth_ask',depth(s,'ask')))
    d.sort('start','receipt').write_parquet(dest/'depth.parquet')


def annotate(cache,day,dest):
    # Only for historical selection, never to timestamp a live wallet signal.
    audit={'day':day}
    pair,legs=match(cache,day,audit)
    book=load_books(cache,day,STEP).filter((C("clock")=="exchange")&
        (C("bucket")>=C("start")*100)&(C("bucket")<(C("start")+300)*100)).sort("bucket")
    clock,start,bid,ask=[book[k].to_numpy() for k in ('bucket','start','bid','ask')]
    def at(us):
        b=us//STEP
        i=np.searchsorted(clock,b,side='right')-1
        ok=(i>=0)&(b-clock[i]<=100)&(start[i]==pair['start'].to_numpy())&(bid[i]>0)&(ask[i]<1)&(bid[i]<ask[i])
        return np.where(ok,(bid[i]+ask[i])*50,np.nan),np.where(ok,(ask[i]-bid[i])*100,np.nan)
    times=pair['time'].to_numpy()
    pre,width=at(times-1)
    post,_=at(times+5*SECOND)
    a=(pair.select('tx','aggressor','start','time').with_columns(pl.Series('mid',pre),
        pl.Series('width',width),pl.Series('future',post)).filter(C('mid').is_finite())
        .join(legs,on=['tx','aggressor']).filter((C('wallet')!=C('aggressor'))&(C('qty')>0))
        .with_columns((C('time')-C('start')*SECOND).alias('us'),(C('fill')*100).alias('px'))
        .with_columns((C('us')//30_000_000).alias('bin'),(C('sign')*(C('future')-C('px'))).alias('mo')))
    # One share-weighted score per wallet/round. No using later trades in the day.
    score=(a.filter(C('mo').is_finite()).group_by('start','wallet').agg(
            ((C('mo')*C('qty')).sum()/C('qty').sum()).alias('mark'),
            (C('sign')==1).any().alias('buy'),(C('sign')==-1).any().alias('sell'),C('qty').sum()))
    score.write_parquet(dest/'scores.parquet')
    # Pair consecutive opposite fills within one second in the same bin, stable midpoint.
    tx=(a.group_by('start','wallet','bin','us','sign').agg(C('width').first(),C('mid').first(),
        ((C('px')*C('qty')).sum()/C('qty').sum()).alias('px')).sort('wallet','start','us'))
    ok=((C('wallet')==C('wallet').shift())&(C('start')==C('start').shift())&
        (C('bin')==C('bin').shift())&(C('sign')!=C('sign').shift())&
        (C('us')-C('us').shift()<=SECOND)&((C('mid')-C('mid').shift()).abs()<=.500001))
    tx=(tx.with_columns(pl.when(ok).then((C('px').shift()-C('px'))*C('sign')).alias('pair'))
        .group_by('wallet','start','bin').agg(C('width').sum(),pl.len().alias('n'),
        C('pair').sum().alias('pair_sum'),C('pair').count().alias('pairs')))
    tx.write_parquet(dest/'widths.parquet')
    audit['usable_legs']=a.height
    pl.DataFrame([audit]).write_csv(dest/'audit.csv')
    print(audit,flush=True)


def make_day(cache,day):
    dest=cache/'maker_quotes'/day
    dest.mkdir(exist_ok=True,parents=True)
    if not (dest/'depth.parquet').exists():
        make_depth(cache,day,dest)
    if not (dest/'audit.csv').exists():
        if not (cache/f'btc5m-bbo-10ms-v1-{day}.parquet').exists():
            source(cache,'l2',day)
        annotate(cache,day,dest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    args=p.parse_args()
    for day in DAYS:
        make_day(args.cache,day)
