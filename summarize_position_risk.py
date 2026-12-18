"""Report paired policy results and baseline inventory observations."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

OUT=Path('output/btc5m/position_risk')


def read(name):
    with open(OUT/(name+'.csv')) as f:
        yield from csv.DictReader(f)


def save(name,rows):
    with open(OUT/(name+'.csv'),'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def compare():
    old={}
    for r in read('../maker_quotes/rounds'):
        if r['strategy']=='depth2':
            old[int(r['start']),r['delay_ms'],r['fill_rule']]=float(r['pnl'])
    pnl=defaultdict(list)
    for r in read('rounds'):
        delay,q,rule=r['delay'],r['queue'],r['rule']
        mode='queue' if q=='1' else 'strict'
        if rule=='baseline':
            assert abs(old[int(r['start']),delay,mode]-float(r['pnl']))<1e-5
        pnl[delay,mode,rule].append([float(r[x]) for x in 'start pnl shares marks marked blocked exposure peak residual'.split()])
    pnl={k:np.array(v) for k,v in pnl.items()}
    starts=next(iter(pnl.values()))[:,0]
    blocks,ix=np.unique(starts//21600,return_inverse=True)
    rng=np.random.default_rng(42)
    draws=rng.integers(0,len(blocks),size=(5000,len(blocks)))
    rows,paired=[],[]
    for (delay,q,rule),v in pnl.items():
        assert np.array_equal(v[:,0],starts) and v[:,7].max()<=25.00001
        a=v.sum(axis=0)
        key=dict(delay=delay,fill=q,rule=rule)
        rows.append(dict(**key,n=len(v),pnl=a[1],shares=a[2],pnl_c_share=100*a[1]/a[2],
                    mark5_c=a[3]/a[4],paused_pct=100*a[5]/(1200*len(v)),avg_inv=v[:,6].mean(),
                    avg_peak=v[:,7].mean(),avg_settle=v[:,8].mean(),worst5_mean=np.sort(v[:,1])[:int(.05*len(v))].mean()))
        for ref in ['baseline','size','aligned','no_skew','against','no_skew_size','periodic','periodic_size']:
            if rule==ref: continue
            x=v[:,1]-pnl[delay,q,ref][:,1]
            low,high=np.percentile(np.bincount(ix,weights=x)[draws].sum(axis=1),[2.5,97.5])
            paired.append(dict(**key,reference=ref,delta=x.sum(),ci_low=low,ci_high=high,changed=(np.abs(x)>1e-6).sum()))
    save('summary',rows)
    save('paired',paired)


def states():
    x=np.array([[float(r[k]) for k in 'start seconds signed_pnl_c signed_flow vol_c next5_c to_close_c'.split()]
                for r in read('states')])
    t,sec,pnl,f,vol,fwd,settle=x.T
    valid=np.isfinite(fwd)&(sec<295)
    rows=[]
    for v,z in [('all',sec>=0),('quiet',vol<5),('fast',vol>=5)]:
        for horizon,h in [('all',sec>=0),('first_2min',sec<120),('middle',(sec>=120)&(sec<240)),('last_min',sec>=240)]:
            for label,keep in [('all',sec>=0),('against',f<=-.4),('aligned',f>=.4),('other',abs(f)<.4)]:
                for cost,c in [('all',sec>=0),('losing',pnl<0),('nonnegative',pnl>=0)]:
                    b=z&h&keep&c
                    a=b&valid
                    if a.sum()<1: continue
                    rows.append(dict(vol=v,period=horizon,flow=label,cost=cost,n=b.sum(),usable5=a.sum(),rounds=len(np.unique(t[a])),
                        next5_c=fwd[a].mean(),favorable5=(fwd[a]>0).mean(),above_cost5=((pnl[a]+fwd[a])>0).mean(),
                        hold_to_close_c=settle[b].mean(),above_cost_close=((pnl[b]+settle[b])>0).mean()))
    save('outlook',rows)
    losing=np.flatnonzero(pnl<0)
    first=losing[np.unique(t[losing],return_index=True)[1]]
    rows=[]
    for label,keep in [('all',sec>=0),('first_2min',sec<120),('middle',(sec>=120)&(sec<240)),('last_min',sec>=240),
                       ('quiet',vol<5),('fast',vol>=5),('against',f<=-.4),('aligned',f>=.4)]:
        b=first[keep[first]]
        a=b[valid[b]]
        rows.append(dict(group=label,rounds=len(b),usable=len(a),change5_c=fwd[a].mean(),
                     above_cost5=((pnl[a]+fwd[a])>0).mean(),change_close_c=settle[b].mean(),
                     above_cost_close=((pnl[b]+settle[b])>0).mean()))
    save('first_loss',rows)


if __name__=='__main__':
    compare()
    states()
