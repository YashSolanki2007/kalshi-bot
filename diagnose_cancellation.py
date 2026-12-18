"""Post hoc diagnostics. Nothing here is an input to the decisions."""
import argparse
import numpy as np
from replay_cancellation import Path, TRAIN, TEST, SETTINGS, rounds, outcomes, simulate, ZERO, save, NAMES
from cancellation_features import BTCFeed, rolling, replay


def diagnose(cache):
    feed=BTCFeed(cache)
    v=np.diff(feed.logp,prepend=feed.logp[0])**2
    i=np.arange(900,len(v)-30,30)
    rv=np.sqrt(rolling(v,30))
    past=rv[i]
    bands=np.quantile(past[i+feed.start+30<replay.epoch(TRAIN[0])-5],[.2,.4,.6,.8])
    group=np.searchsorted(bands,past)
    rows=[]; cohorts=[]; checks=[]; winners=outcomes()
    for day in TEST:
        start=replay.epoch(day)
        for g in range(5):
            j=i[(i+feed.start>=start)&(i+feed.start<start+86400)&(group==g)]
            rows.append(dict(day=day,band=g+1,n=len(j),prior_bp=rv[j].mean() if len(j) else None,next_bp=rv[j+30].mean() if len(j) else None))
        for start,x,ok,pred,args in rounds(cache,day,winners,SETTINGS):
            delay,q=args[-2:]
            half=np.repeat((x[:,0]/2)[:,None],2,axis=1).astype(float)
            for name,cut in [('inside_only',1.e-5),('best_or_better',-1.e-5)]:
                r=simulate(*args,2,half,cut,-1.,np.zeros((0,5)))
                checks.append((start,day,delay//1000,'queue' if q else 'strict',name,r[0],r[1],r[4],r[5],r[11]))
            if (delay,q)!=SETTINGS[0]: continue
            rec=np.zeros((len(args[6][0]),5))
            simulate(*args,0,ZERO,0.,0.,rec)
            a=rec[rec[:,3]>0]
            k=a[:,0].astype(int)
            dist=a[:,2]-x[k,NAMES.index('spread')]/2
            for label,keep in [('better',dist<-.00001),('at_best',abs(dist)<=.00001),('behind',dist>.00001)]:
                q=a[keep,3]
                cohorts.append((day,label,len(q),q.sum(),q@a[keep,4]))
    save('volatility_daily',rows)
    results=[]
    for label in ['better','at_best','behind']:
        for day in TEST+['all']:
            n,q,m=np.sum([x[2:] for x in cohorts if x[1]==label and day in (x[0],'all')],axis=0)
            results.append(dict(day=day,quote_position=label,fills=n,shares=q,mark1_c=m/q if q else None))
    save('baseline_fills',results)
    report=[]
    for day in TEST+['all']:
        for delay,q in SETTINGS:
            fill='queue' if q else 'strict'
            for name in ('inside_only','best_or_better'):
                x=np.array([r[5:] for r in checks if day in (r[1],'all') and (r[2],r[3],r[4])==(delay//1000,fill,name)])
                p,s,m,a,e=x.sum(axis=0)
                report.append(dict(day=day,delay=delay//1000,fill=fill,rule=name,n=len(x),traded=(x[:,1]>0).sum(),
                  pnl=p,shares=s,per_share_c=p*100/s,mark1=m/a,residual=e/len(x)))
    save('position_controls',report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True,type=Path)
    diagnose(p.parse_args().cache)
