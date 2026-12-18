"""Aggregate diagnostics and compute uncertainty with contiguous UTC six-hour blocks."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np

OUT=Path('output/btc5m/inside_vol')
def read(name):
    with open(OUT/(name+'.csv')) as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with open(OUT/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def block_sum(starts):
    groups,idx=np.unique(starts//21600,return_inverse=True)
    pick=np.random.default_rng(1218).integers(0,len(groups),size=(5000,len(groups)))
    def bootstrap(values):
        return np.bincount(idx,weights=values)[pick].sum(axis=1)
    return bootstrap


def interval(x):
    return np.nanpercentile(x,[2.5,97.5])


def outcomes():
    w=read('windows')
    t=np.array([int(r['start']) for r in w])
    days=np.array([r['day'] for r in w])
    later=days>='2026-08-19'
    rv=np.array([float(r['realized_5m_bp']) for r in w])
    bands=np.searchsorted(np.quantile(rv,[.2,.4,.6,.8]),rv)+1
    ids=[('all',np.ones(len(t),bool)),('Aug12-18',~later),('Aug19-21',later),('60s_TWAP',days>='2026-08-14')]
    draws={k:block_sum(t[m]) for k,m in ids}
    data=defaultdict(list)
    for r in read('policy_rounds'):
        data[r['policy'],r['fill'],int(r['min_rest_ms'])].append([float(r[k]) for k in
                     ['start','pnl','shares','fills','mark1','marked','residual']])
    a={k:np.array(x) for k,x in data.items()}
    result=[]; by_day=[]; levels=[]
    for (rule,fill,rest),x in a.items():
        base=a['original',fill,rest]
        assert np.array_equal(x[:,0],t)
        for period,keep in ids:
            bt=draws[period]
            _,p,s,f,m,n,res=x[keep].T
            delta=p-base[keep,1]
            lo,hi=interval(bt(delta))
            result.append(dict(period=period,policy=rule,fill=fill,min_rest_ms=rest,windows=len(p),active_pct=100*(f>0).mean(),
                   fills=f.sum(),mean_fills=f.mean(),shares=s.sum(),pnl=p.sum(),usd_per_round=p.mean(),cents_per_share=100*p.sum()/s.sum(),
                   mark1_c=m.sum()/n.sum(),mean_abs_settle=res.mean(),diff=delta.sum(),diff_lo=lo,diff_hi=hi))
            if rule=='original':
                for b in range(1,6):
                    msk=bands[keep]==b
                    if not msk.any(): continue
                    pp=bt(p*msk); ss=bt(s*msk)
                    lo,hi=interval(100*pp/np.where(ss>0,ss,np.nan))
                    levels.append(dict(period=period,fill=fill,min_rest_ms=rest,band=b,n=msk.sum(),pnl=p[msk].sum(),
                          pnl_c_share=100*p[msk].sum()/s[msk].sum(),low_c=lo,high_c=hi,mean_fills=f[msk].mean()))
        for d in np.unique(days):
            sel=days==d
            p=x[sel,1].sum(); s=x[sel,2].sum()
            by_day.append(dict(day=d,policy=rule,fill=fill,min_rest_ms=rest,n=sel.sum(),shares=s,
                          fills=x[sel,3].sum(),pnl=p,diff=p-base[sel,1].sum(),cents_per_share=100*p/s if s else None))
    save('policy_summary',result); save('policy_daily',by_day); save('realized_intervals',levels)


def spreads():
    groups=defaultdict(lambda:np.zeros(5))
    for r in read('spread_checks'):
        split='Aug12-18' if r['day']<'2026-08-19' else 'Aug19-21'
        v=np.array([float(r[k]) for k in ['n','tight','improve','both','total_c']])
        for period in ['all',split]:
            groups[period,r['state'],r['band']]+=v
    rows=[]
    for (period,state,band),(n,tight,improve,both,c) in sorted(groups.items()):
        rows.append(dict(period=period,state=state,band=band,n=n,tight_pct=100*tight/n,
                         room_pct=100*improve/n,both_pct=100*both/n,mean_spread_c=c/n))
    save('trailing_spread',rows)


if __name__=='__main__':
    outcomes(); spreads()
