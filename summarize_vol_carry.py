"""Paired resampling of UTC days includes zero P&L for skipped five-minute rounds."""
import csv
import numpy as np
from collections import defaultdict
from pathlib import Path

OUT=Path('output/btc5m/vol_carry')


def read(file):
    with (OUT/(file+'.csv')).open() as f:
        return list(csv.DictReader(f))


def save(file,rows):
    with (OUT/(file+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summary():
    data=defaultdict(list)
    for r in read('replay'):
        data[r['session'],r['fill'],int(r['rest_ms'])].append([float(r[k]) for k in
             'start ratio pnl shares fills mark1 marked residual checks room'.split()])
    a={k:np.array(v) for k,v in data.items()}
    ref=a['full','queue',0]
    t=ref[:,0]; ratio=ref[:,1]
    days=t.astype('datetime64[s]').astype('datetime64[D]').astype(str)
    dates,idx=np.unique(days,return_inverse=True)
    draws=np.random.default_rng(52).integers(0,len(dates),(5000,len(dates)))
    def boot(x):return np.bincount(idx,weights=x)[draws].sum(axis=1)
    def ci(x):return np.nanpercentile(x,[2.5,97.5])
    def divide(x,y): return np.divide(x,y,out=np.full(np.shape(x),np.nan),where=y!=0)
    all_rows=[]; daily=[]
    for (session,fill,rest),v in a.items():
        assert np.array_equal(v[:,:2],ref[:,:2])
        for label,take in [('all',ratio>0),('high',ratio>1),('other',ratio<=1),('damped_high',.8*ratio>1)]:
            p,s,f,m,n,res,checks,room=(v[:,2:]*take[:,None]).T
            dlo,dhi=ci(boot(p-a['full',fill,rest][:,2]))
            lo,hi=ci(100*divide(boot(p),boot(s)))
            key=dict(session=session,fill=fill,rest_ms=rest,signal=label)
            for d in dates:
                keep=days==d
                daily.append(dict(**key,day=d,selected=take[keep].sum(),pnl=p[keep].sum(),shares=s[keep].sum(),fills=f[keep].sum()))
            all_rows.append(dict(**key,total=len(t),selected=take.sum(),active=(f>0).sum(),pnl=p.sum(),
                usd_selected=p.sum()/take.sum(),shares=s.sum(),mean_fills=f.sum()/take.sum(),
                pnl_c_share=100*p.sum()/s.sum(),low_c=lo,high_c=hi,mark1_c=m.sum()/n.sum(),
                room_pct=100*room.sum()/checks.sum(),residual=res.sum()/take.sum(),
                vs_full=p.sum()-a['full',fill,rest][:,2].sum(),vs_full_lo=dlo,vs_full_hi=dhi,
                last_3d=p[days>='2026-08-19'].sum(),positive_days=sum(p[days==d].sum()>0 for d in dates)))
    save('summary',all_rows); save('daily',daily)


def exits():
    raw=read('minute_marks')
    out=[]
    for mode in ('queue','strict'):
        for rest in ('0','100'):
            v=np.array([[float(r[k]) for k in ('ratio','shares','inv','mid','touch','settle')] for r in raw
                        if r['fill']==mode and r['rest_ms']==rest])
            for key,mask in [('all',v[:,0]>0),('high',v[:,0]>1),('other',v[:,0]<=1),('damped_high',v[:,0]>1.25)]:
                x=v[mask]
                matched=x[np.isfinite(x[:,3])]
                out.append(dict(fill=mode,rest_ms=rest,signal=key,selected=len(x),traded=(x[:,1]>0).sum(),
                      residual=(abs(x[:,2])>1.e-6).sum(),missing_mark=len(x)-len(matched),
                      mid=matched[:,3].sum(),touch=matched[:,4].sum(),paired_settle=matched[:,5].sum(),
                      all_settle=x[:,5].sum()))
    save('exit_summary',out)


if __name__=='__main__':
    summary()
    exits()
