"""Point-in-time features for BTC five-minute predictive cancellation."""
from pathlib import Path
import argparse
import csv
import numpy as np
import polars as pl
from scipy.signal import lfilter
from scipy.special import ndtr
import replay_maker_quotes as replay
from backtest_btc5m import load_chainlink
from prepare_maker_quotes import C, START, make_depth, source

OUT=replay.OUT.parent/'cancellation'
DAYS=replay.DAYS
TRAIN=DAYS[:4]
VAL=DAYS[4]
TEST=DAYS[5:]
S=replay.SECOND
GRID=replay.GRID
HORIZONS=[250,500,1000,2000,5000]
VOL_NAMES=['constant','roll10','roll60','roll900','ewma','har']
BOOK='spread top five micro depth ofi flow move250 move1 mid recent_vol remaining central missing_depth'.split()
BTC='gap gap1 r1 r5 vol10 vol60 ratio age late_gap'.split()
NAMES=BOOK+BTC+['gap_'+k for k in VOL_NAMES[:-1]]+['raw_cdf']


def save(file,rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with open(OUT/(file+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def lag(x,n):
    return np.r_[np.full(n,np.nan),x[:-n]]


def rolling(x,n):
    y=np.r_[0.,np.nancumsum(x)]
    return y[1:]-y[np.maximum(np.arange(1,len(y))-n,0)]


class BTCFeed:
    def __init__(self,cache):
        times,receipt,p=load_chainlink(cache,'chainlink_streams',['2026-08-12','2026-08-13']+DAYS)
        self.twap=load_chainlink(cache,'chainlink_streams_twap60s',DAYS)
        self.times,self.receipt=times,receipt
        self.start=times[0]
        seconds=np.arange(times[0],times[-1]+1)
        self.spot=p[np.searchsorted(times,seconds,'right')-1]
        self.cs=np.r_[0.,self.spot.cumsum()]
        self.logp=np.log(self.spot)*10000
        ret=np.diff(self.logp,prepend=self.logp[0])
        v=ret**2
        rolls=[rolling(v,w)/w for w in (10,60,900)]
        alpha=1-2**(-1/30)
        ema=lfilter([alpha],[1,alpha-1],v)
        design=np.column_stack([np.ones(len(v)),*rolls,ema])
        # Forecast the next 30s mean squared one-second log change in bp^2.
        i=np.arange(900,len(v)-30,30)
        actual=rolling(v,30)[i+30]/30
        train=(seconds[i+30]<replay.epoch(TRAIN[0])-5)
        coef=np.linalg.lstsq(design[i[train]],actual[train],rcond=None)[0]
        self.var=np.maximum(.0001,np.column_stack([np.full(len(v),actual[train].mean()),*rolls,ema,np.einsum('ij,j->i',design,coef)]))
        assert np.isfinite(self.var).all()
        save('variance_fit',[dict(term=k,weight=w) for k,w in zip(['intercept','10s','60s','900s','ema'],coef)])
        test=seconds[i]>=replay.epoch(TEST[0])
        y=actual[test]
        z=self.var[i[test]]
        rows=[]
        for j,name in enumerate(VOL_NAMES):
            est=z[:,j]
            rows.append(dict(model=name,samples=len(y),mse=np.mean((est-y)**2),
                rmse_vol_bp=np.mean((np.sqrt(30*est)-np.sqrt(30*y))**2)**.5,
                qlike=np.mean(np.log(est)+y/est)))
        save('variance',rows)
        past=rolling(v,30)[i]/30
        borders=np.quantile(past[train],[.2,.4,.6,.8])
        band=np.searchsorted(borders,past[test])
        save('clustering',[dict(quintile=k+1,n=sum(band==k),past_rv_bp=np.sqrt(30*past[test][band==k]).mean(),
            next_rv_bp=np.sqrt(30*y[band==k]).mean()) for k in range(5)])
        d=ret[seconds>=replay.epoch(TEST[0])]
        save('autocorrelation',[dict(lag_s=h,**{key:np.corrcoef(vals[:-h],vals[h:])[0,1]
             for key,vals in [('signed',d),('absolute',abs(d)),('squared',d*d)]}) for h in [1,5,10,30,60]])
        print('BTC observations',len(p),'median reporting delay',np.median(receipt/S-times),flush=True)

    def features(self,start,now,mid):
        # The opening reference is usable only after its actual receipt.
        t,r,k=self.twap
        j=np.searchsorted(t,start,'right')-1
        ar=np.searchsorted(self.receipt,now,'right')-1
        latest=self.times[ar]
        idx=latest-self.start
        age=now/S-latest
        valid=(ar>=0)&(age>=0)&(age<=4)&(j>=0)&(t[j]>=start-1)&(now>=r[j])
        # Approximate ln(TWAP) with the mean of future log prices.
        # Known observations enter the required remaining arithmetic average directly.
        left=start+300-latest
        m=np.clip(left,1,60)
        fixed=self.cs[idx+1]-self.cs[np.minimum(idx+1,start+300-60+1-self.start)]
        needed=(60*k[j]-np.where(left<60,fixed,0))/m
        var_time=np.maximum(0,left-60)+(m+1)*(2*m+1)/(6*m)
        z=(self.logp[idx]-np.log(np.maximum(needed,1.e-6))*10000)[:,None]/np.sqrt(self.var[idx]*var_time[:,None])
        theo=100*ndtr(z)
        theo[~valid]=np.nan
        gap=theo[:,-1]-mid
        a,b=np.sqrt(self.var[idx,1]),np.sqrt(self.var[idx,2])
        return [gap, theo[:,-1]-lag(theo[:,-1],4),self.logp[idx]-self.logp[idx-1],
            self.logp[idx]-self.logp[idx-5],a,b,a/b,age,gap*(GRID>=240*S),
            *list((theo[:,:-1]-mid[:,None]).T),theo[:,-1]],valid


def extra(cache,day):
    folder=cache/'maker_quotes'/day
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/'depth.parquet').exists():
        make_depth(cache,day,folder)
    out=cache/'cancellation'/day
    out.mkdir(parents=True,exist_ok=True)
    if not (out/'levels.parquet').exists():
        raw=pl.scan_parquet(source(cache,'l2',day))
        sides=['bid','ask']
        levels=(raw.filter((C('event_type')=='book')&(C('bid_prices').list.len()>0)&(C('ask_prices').list.len()>0))
          .select(START,C('local_timestamp').cast(pl.Int64).alias('receipt'),C('timestamp').cast(pl.Int64).alias('ts'),
                  *[C(k+'_prices').list.first().alias(k) for k in sides],
                  *[C(k+'_sizes').list.first().alias(k+'1') for k in sides],
                  *[C(k+'_sizes').list.head(5).list.sum().alias(k+'5') for k in sides])
          .sort('start','receipt',maintain_order=True).collect())
        levels.write_parquet(out/'levels.parquet')
    levels=replay.by_market(pl.read_parquet(out/'levels.parquet'),['receipt','ts','bid','ask','bid1','ask1','bid5','ask5'])
    tape=(pl.read_parquet(source(cache,'trades',day)).select(START,C('local_timestamp').cast(pl.Int64).alias('receipt'),
        'size',pl.when((C('side')=='BUY')==(C('outcome')=='yes')).then(C('size')).otherwise(-C('size')).alias('signed')))
    return levels,replay.by_market(tape,['receipt','size','signed'])


def book_features(now,obs,offset,snap,tape):
    mid=obs.mean(axis=1)/10
    rec,ts,b,a,bq,aq,b5,a5=snap
    j=rec.searchsorted(now,'right')-1
    ok=(j>=0)&(now-ts[j]<=S)&(np.rint(b[j]*1000)==obs[:,0])&(np.rint(a[j]*1000)==obs[:,1])
    def imb(x,y):
        return np.where(ok,((x-y)/np.maximum(x+y,1e-8))[j],0.)
    top=imb(bq,aq)
    spread=(obs[:,1]-obs[:,0])/10
    def pressure(price,q):
        return (price>=lag(price,1))*q-(price<=lag(price,1))*np.nan_to_num(lag(q,1))
    ofi=pressure(b,bq)-pressure(-a,aq)
    def last_second(t,x):
        sums=np.r_[0.,np.cumsum(x)]
        return sums[t.searchsorted(now,'right')]-sums[t.searchsorted(now-S,'right')]
    flow=last_second(tape[0],tape[2])/np.maximum(10.,last_second(tape[0],tape[1]))
    pressure1=np.arcsinh(last_second(rec,ofi)/100.)
    change=mid-lag(mid,1)
    return [spread,top,imb(b5,a5),top*spread/2,offset/10,pressure1,flow,change,mid-lag(mid,4),
        mid-50,np.sqrt(rolling(change*change,20)),1-GRID/(300*S),abs(mid-50),~ok]


def prepare(cache):
    feed=BTCFeed(cache)
    for day in DAYS:
        levels,flow=extra(cache,day)
        obs,ex,dobs,dex,ticks,trades=replay.load(cache,day)
        starts=[]; features=[]; future=[]; mids=[]; avail=[]
        for start in sorted(set(obs)&set(ex)&set(dobs)&set(dex)&set(trades)&set(flow)&set(levels)):
            if not replay.epoch(day)<=start<replay.epoch(day)+86400: continue
            now=start*S+GRID
            book=replay.book_at(obs[start],now)
            mid=book.mean(axis=1)/10
            delta,_=replay.depth_at(now,dobs[start])
            micro=book_features(now,book,delta,levels[start],flow[start])
            btc,mask=feed.features(start,now,mid)
            x=np.column_stack(micro+btc)
            assert x.shape[1]==len(NAMES)
            x=np.nan_to_num(x,nan=0.)
            y=[]
            for h in HORIZONS:
                mark=replay.book_at(ex[start],now+1000*h).mean(axis=1)/10
                mark[GRID+1000*h>=300*S]=np.nan
                y.append(mark-mid)
            starts.append(start); features.append(x); future.append(np.column_stack(y)); mids.append(mid); avail.append(mask)
        np.savez(cache/'cancellation'/day/'features.npz',start=starts,x=np.array(features,dtype='f4'),
            y=np.array(future,dtype='f4'),mid=np.array(mids,dtype='f4'),valid=np.array(avail)&np.isfinite(mids))
        print(day,len(starts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    prepare(p.parse_args().cache)
