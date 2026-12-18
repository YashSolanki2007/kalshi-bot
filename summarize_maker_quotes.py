"""Summarize quotes by session, preserving paired UTC time blocks across policies."""
from collections import defaultdict
from pathlib import Path
import csv
import numpy as np

OUT=Path('output/btc5m/maker_quotes')


def read(name):
    with open(OUT/(name+'.csv')) as f:
        yield from csv.DictReader(f)


def save(name,rows):
    with open(OUT/(name+'.csv'),'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def grouped(name,keys,fields):
    groups=defaultdict(float)
    for r in read(name):
        k=tuple(r[key] for key in keys.split())
        groups[k]+=np.array([float(r[col]) for col in fields.split()])
    return groups


def pnl():
    totals=defaultdict(list)
    for r in read('rounds'):
        k=r['delay_ms'],r['fill_rule'],r['strategy']
        totals[k].append([float(r[key]) for key in 'start pnl shares mark_total marked posts improvements live width_total fills peak'.split()])
    arrays={k:np.array(v) for k,v in totals.items()}
    starts=next(iter(arrays.values()))[:,0]
    assert np.all(np.diff(starts)>0)
    blocks,ix=np.unique(starts//21600,return_inverse=True)
    rng=np.random.default_rng(514)
    draw=rng.integers(0,len(blocks),(5000,len(blocks)))
    summaries,daily,deltas=[],[],[]
    for (delay,rule,name),v in arrays.items():
        assert np.array_equal(starts,v[:,0]) and np.max(v[:,-1])<=25.0001
        _,profit,shares,mark,marked,posts,better,live,width,fills,_=v.sum(axis=0)
        key=dict(delay_ms=delay,fill_rule=rule,strategy=name)
        days=np.array(starts,dtype='datetime64[s]').astype('datetime64[D]')
        profits=[]
        for d in np.unique(days):
            subset=v[days==d]
            profits.append(subset[:,1].sum())
            daily.append(dict(**key,day=str(d),rounds=len(subset),pnl=profits[-1],shares=subset[:,2].sum()))
        summaries.append(dict(**key,rounds=len(starts),pnl=profit,shares=shares,fills=int(fills),pnl_c_per_share=100*profit/shares,
            markout_5s_c=mark/marked,marked_fraction=marked/shares,improved_fraction=better/posts,
            mean_live_spread_c=width/live,positive_days=sum(p>0 for p in profits)))
    for delay,rule in sorted({k[:2] for k in arrays}):
        for trial,ref in [('depth2','mid2'),('depth4','mid4'),('fixed18','depth2'),('wallet2','depth2'),
                          ('curve','flat'),('curve','depth2'),('narrow','curve'),('curve_wallet','curve'),
                          ('narrow_wallet','narrow'),('narrow_wallet','depth2'),('improve','narrow_wallet'),
                          ('improve','depth2'),('improve_base','narrow'),('one','narrow_wallet'),('short','narrow_wallet')]:
            a,b=[arrays[delay,rule,x] for x in (trial,ref)]
            x=a[:,1]-b[:,1]
            lo,hi=np.percentile(np.bincount(ix,weights=x)[draw].sum(axis=1),[2.5,97.5])
            deltas.append(dict(delay_ms=delay,fill_rule=rule,trial=trial,reference=ref,pnl_delta=x.sum(),
                   ci_low=lo,ci_high=hi,share_delta=(a[:,2]-b[:,2]).sum(),blocks=len(blocks)))
    save('summary',summaries)
    save('paired',deltas)
    save('daily',daily)
    return len(starts)


def profile(n):
    s=grouped('spread_rounds','elapsed_s state','n total small can_improve fine wide both_possible')
    wallet={r['elapsed_s']:r for r in read('wallet_curves') if r['lookback']=='150' and r['k']=='5'}
    rows=[]
    for b in map(str,range(0,300,30)):
        ns,total,small,possible,fine,wide,both=s[b,'all']
        center,outer=[s[b,x] for x in ('central','outer')]
        w=wallet[b]
        rows.append(dict(elapsed_s=b,usable_fraction=ns/(n*120),public_c=total/ns,at_most_1c=small/ns,
            can_improve_one_side=possible/ns,both_possible=both/ns,fine_tick=fine/ns,at_least_3c=wide/ns,central_n=int(center[0]),
            central_c=center[1]/center[0],outer_c=outer[1]/outer[0],maker_obs=w['observations'],
            at_fill_c=w['public_at_fill_c'],pairs=w['pairs'],paired_c=w['paired_width_c'],
            target_c=w['mean_target_c'],narrow_c=.9*float(w['mean_target_c'])))
    save('spread_profile',rows)
    matched=defaultdict(list)
    for r in read('wallet_markouts'):
        matched[r['lookback'],r['k']].append([float(r['selected_c']),float(r['others_c'])])
    save('wallet_performance',[dict(lookback=l,k=k,matched_rounds=len(v),selected_c=np.mean(v,axis=0)[0],
         others_c=np.mean(v,axis=0)[1],advantage_c=np.mean(np.array(v)[:,0]-np.array(v)[:,1]))
         for (l,k),v in matched.items()])
    ticks=grouped('rounding','profile tick_c','n changed')
    save('tick_summary',[dict(profile=k,tick_c=t,n=int(cnt),changed=int(ch),fraction=ch/cnt)
                         for (k,t),(cnt,ch) in ticks.items()])
    f=grouped('forecast_rounds','signal','decisions covered n absolute_delta baseline_sse sse energy')
    save('forecast_summary',[dict(signal=k[0],coverage=c/d,n=int(v),mean_abs_change_c=m/v,
             reference_rmse_c=np.sqrt(a/v),rmse_c=np.sqrt(z/v),delta_c=np.sqrt(z/v)-np.sqrt(a/v),
             diagnostic_optimal_scale=(a+energy-z)/(2*energy))
             for k,(d,c,v,m,a,z,energy) in f.items()])


if __name__=='__main__':
    profile(pnl())
