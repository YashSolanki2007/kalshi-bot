"""BTC volatility and quote improvement. Descriptive windows and separate causal signals."""
from pathlib import Path
import argparse
import csv
import numpy as np
from backtest_btc5m import load_chainlink, SECOND

BASE=Path('output/btc5m/cancellation')
OUT=BASE.parent/'inside_vol'
DAYS=[f'2026-08-{n}' for n in range(12,22)]
TEST=DAYS[-3:]
Q=[.2,.4,.6,.8]


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def save(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


class Feed:
    def __init__(self,cache):
        t,r,p=load_chainlink(cache,'chainlink_streams',DAYS)
        self.t,self.r=t,r
        secs=np.arange(t[0],t[-1]+1)
        log=np.log(p[t.searchsorted(secs,'right')-1])*10000.
        self.var=np.r_[0.,np.cumsum(np.diff(log)**2)]
        self.prices=np.exp(log/10000.)

    def rv(self,end,window):
        j=end-self.t[0]
        k=np.clip(j,window,len(self.var)-1)
        return np.where((j>=window)&(j<len(self.var)),np.sqrt(self.var[k]-self.var[k-window]),np.nan)

    def available(self,now,window):
        j=self.r.searchsorted(now,'right')-1
        obs=self.t[j]
        fresh=(j>=0)&(now>=obs*SECOND)&(now-obs*SECOND<=4*SECOND)
        return np.where(fresh,self.rv(obs,window),np.nan)


def metrics(x,keep):
    v=x[keep]
    n=len(v)
    f,shares,pnl,valid,improve,both,marks,marked=v.T
    return dict(windows=n,fills=int(f.sum()),mean_fills=f.mean(),median_fills=np.median(f),
           no_fill_pct=100*(f==0).mean(),shares=shares.sum(),pnl=pnl.sum(),usd_per_window=pnl.mean(),
           cents_per_share=pnl.sum()*100/shares.sum(),room_pct=100*improve.sum()/valid.sum(),
           both_pct=100*both.sum()/valid.sum(),checks_per_round=improve.mean(),mark1_c=marks.sum()/marked.sum())


def stats(cache):
    feed=Feed(cache)
    raw=read(BASE/'inside_fill_counts.csv')
    windows=[r for r in raw if int(r['min_rest'])==0]
    starts=np.array([int(r['start']) for r in windows])
    assert np.all(np.diff(starts)>0)
    days=np.array([r['day'] for r in windows])
    test=np.isin(days,TEST)
    # The last archive second can be missing. Carry forward up to 4 seconds for retrospective RV.
    end=np.minimum(starts+300,feed.t[-1])
    assert np.all(starts+300-end<=4)
    realized=feed.rv(end,300-(starts+300-end))
    pre=feed.available(starts*SECOND,300)
    recent=feed.available(starts*SECOND,60)
    columns='fills shares pnl valid_checks improve_one_or_more improve_both m1 w1'.split()
    data={}
    for ms in (0,100):
        v=[r for r in raw if int(r['min_rest'])==ms]
        assert [int(r['start']) for r in v]==starts.tolist()
        data[ms]=np.array([[float(r[k]) for k in columns] for r in v])
    rows=[]; detail=[]; controls=[]
    for i,t in enumerate(starts):
        detail.append(dict(day=days[i],start=t,realized_5m_bp=realized[i],prior_5m_bp=pre[i],prior_60s_bp=recent[i],
            **{k:data[0][i,j] for j,k in enumerate(columns)},rest100_fills=data[100][i,0],rest100_shares=data[100][i,1],rest100_pnl=data[100][i,2]))
    save('windows',detail)
    for label,v in [('realized_5m',realized),('within_day',realized),('prior_5m',pre),('prior_60s',recent)]:
        fixed=label.startswith('prior')
        band=np.zeros(len(v),int)
        cuts=np.nanquantile(v[~test] if fixed else v,Q)
        band[:]=np.searchsorted(cuts,v)+1
        if label=='within_day':
            for d in DAYS:
                sel=days==d
                band[sel]=np.searchsorted(np.quantile(v[sel],Q),v[sel])+1
        band[~np.isfinite(v)]=0
        for ms,x in data.items():
            for period,group in [('all',np.ones(len(v),bool)),('Aug12-18',~test),('Aug19-21',test)]:
                for b in range(1,6):
                    use=(band==b)&group
                    if not use.any():continue
                    rows.append(dict(signal=label,period=period,min_rest_ms=ms,band=b,
                        lower_bp=0 if b==1 else (cuts[b-2] if label!='within_day' else ''),
                        upper_bp=cuts[b-1] if b<5 and label!='within_day' else '',median_bp=np.median(v[use]),
                        **metrics(x,use)))
            for d in DAYS:
                for b in range(1,6):
                    use=(days==d)&(band==b)
                    if use.any() and x[use,1].sum()>0:
                        controls.append(dict(signal=label,day=d,min_rest_ms=ms,band=b,**metrics(x,use)))
    save('round_summary',rows); save('daily',controls)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    for r in stats(p.parse_args().cache):
        if r['period']=='all' or (r['period']=='Aug19-21' and r['signal']=='prior_5m'):
            print(r['signal'],r['period'],r['min_rest_ms'],r['band'],r['windows'], *[round(r[k],3) for k in ('median_bp','room_pct','mean_fills','no_fill_pct','usd_per_window','cents_per_share','mark1_c')])
