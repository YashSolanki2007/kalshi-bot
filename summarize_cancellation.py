"""Paired comparisons and checks against the stored, independently run depth2 baseline."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

OUT=Path('output/btc5m/cancellation')


def read(name):
    with (OUT/(name+'.csv')).open() as f:
        yield from csv.DictReader(f)


def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summarize():
    old={(r['start'],r['delay_ms'],r['fill_rule']):float(r['pnl']) for r in read('../maker_quotes/rounds') if r['strategy']=='depth2'}
    groups=defaultdict(list)
    for r in read('rounds'):
        if r['rule']=='baseline':
            assert abs(float(r['pnl'])-old[r['start'],r['delay'],r['fill']])<1e-5
        assert float(r['peak'])<=25.000001
        groups[r['delay'],r['fill'],r['rule']].append([float(r[k]) for k in
            'start pnl shares marks marked mark1 marked1 skips pulls blocks posts peak residual exposure live pending'.split()])
    a={k:np.array(v) for k,v in groups.items()}
    starts=next(iter(a.values()))[:,0]
    assert np.all(np.diff(starts)>0)
    days=starts.astype('datetime64[s]').astype('datetime64[D]')
    blocks,ix=np.unique(starts//10800,return_inverse=True)
    draws=np.random.default_rng(123).integers(0,len(blocks),(5000,len(blocks)))
    def boot(x):
        return np.bincount(ix,weights=x)[draws].sum(axis=1)
    def per_share(x):
        return 100*boot(x[:,1])/boot(x[:,2])
    rows=[]; daily=[]; pairs=[]
    for (delay,fill,rule),v in a.items():
        assert np.array_equal(v[:,0],starts)
        key=dict(delay=delay,fill=fill,rule=rule)
        baseline=a[delay,fill,'baseline']
        for d in np.unique(days):
            x=v[days==d]
            daily.append(dict(**key,day=str(d),n=len(x),pnl=x[:,1].sum(),shares=x[:,2].sum(),
                         pnl_c_share=100*x[:,1].sum()/x[:,2].sum(),mark1_c=x[:,5].sum()/x[:,6].sum()))
        _,p,s,m5,n5,m1,n1,sk,pull,block,posts,peak,resid,exposure,live,pending=v.sum(axis=0)
        rows.append(dict(**key,rounds=len(v),pnl=p,shares=s,retention=s/baseline[:,2].sum(),pnl_c_share=100*p/s,
            mark1_c=m1/n1,mark5_c=m5/n5,coverage1=n1/s,coverage5=n5/s,pulls=int(pull),blocks=int(block),posts=int(posts),
            exposure=exposure/len(v),residual=resid/len(v),pending=pending/s,worst5_avg=np.sort(v[:,1])[:int(len(v)*.05)].mean()))
        for ref in ['baseline','book_1000','full_1000','shuffle_'+rule,'conditional']:
            if ref==rule or (delay,fill,ref) not in a: continue
            b=a[delay,fill,ref]
            diff=v[:,1]-b[:,1]
            lo,hi=np.percentile(boot(diff),[2.5,97.5])
            low,high=np.percentile(per_share(v)-per_share(b),[2.5,97.5])
            pairs.append(dict(**key,reference=ref,delta=diff.sum(),ci_low=lo,ci_high=hi,
                    delta_c=100*(p/s-b[:,1].sum()/b[:,2].sum()),ci_low_c=low,ci_high_c=high,blocks=len(blocks)))
    save('summary',rows); save('daily',daily); save('paired',pairs)
    _,n,w,y,p,base,sse=np.array([[float(v) for v in r.values()] for r in read('conditional_test')]).sum(axis=0)
    save('conditional_summary',[dict(fills=n,shares=w,actual_c=y/w,predicted_c=p/w,zero_rmse_c=np.sqrt(base/w),
             constant_test_mean_rmse_c=np.sqrt(base/w-(y/w)**2),rmse_c=np.sqrt(sse/w))])


if __name__=='__main__':
    summarize()
