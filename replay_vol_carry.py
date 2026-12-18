"""Replay the existing price improvement policy with a pre-open volatility gate."""
import argparse
from pathlib import Path
import numpy as np
from analyze_inside_vol import read,BASE,DAYS
from study_vol_carry import save,OUT
from replay_cancellation import GRID,S,EMPTY,old,outcomes,simulate
from prepare_maker_quotes import make_depth


def run(cache):
    winners=outcomes()
    lookup={int(r['start']):r for r in read(OUT/'chainlink_signals.csv')}
    prior={(int(x['start']),int(x['min_rest']),x['fill']):x for x in read(BASE/'inside_rounds.csv')
           if int(x['delay'])==50 and int(x['min_rest']) in (0,100)}
    result=[]; exits=[]
    for day in DAYS[1:]:
        dest=cache/'maker_quotes'/day
        dest.mkdir(exist_ok=True,parents=True)
        if not (dest/'depth.parquet').exists():
            make_depth(cache,day,dest)
        obs,ex,dobs,dex,ticks,trades=old.load(cache,day)
        for start in sorted(set(obs)&set(ex)&set(dobs)&set(dex)&set(trades)&set(winners)&set(lookup)):
            if (start,0,'queue') not in prior or not old.epoch(day)<=start<old.epoch(day)+86400: continue
            now=start*S+GRID
            book=old.book_at(obs[start],now)
            center=book.mean(axis=1)+.5*old.depth_at(now,dobs[start])[0]
            te,tr=ticks.get(start,(10**18,10**18))
            tick=np.where(now>=tr,1.,10.)
            dt,px,size,direction=trades[start]
            def mark(k):
                future=old.book_at(ex[start],dt+k*S).mean(axis=1)
                future[dt+k*S>=(start+300)*S]=np.nan
                return future
            tape=(dt-start*S,px,size,direction,mark(5),mark(1))
            spread=book[:,1]-book[:,0]
            half=np.repeat((spread/20.)[:,None],2,axis=1)
            delay=50000
            arr=old.book_at(ex[start],now+delay)
            ahead=old.queue_size(now+delay,arr,dex[start])
            grid=np.where(now+delay>=te,1.,10.)
            sig=lookup[start]
            ratio=float(sig['observable'])/float(sig['threshold'])
            for label,mask in [('full',GRID<300*S),('first',GRID<60*S),('later',GRID>=60*S)]:
                score=half.copy()
                score[~mask]=-1.e6
                for fill,queue in [('queue',1),('strict',0)]:
                    for rest in (0,100):
                        counts=np.zeros(3,dtype=np.int64)
                        r=simulate(center,tick,book,arr,grid,ahead,tape,winners[start],delay,queue,2,score,
                                 1.e-5,-1.,EMPTY,rest*1000,counts)
                        if label=='first':
                            # Payout has no effect on the quoting path. A second payout gives
                            # signed inventory from the difference in terminal cash.
                            flip=1-winners[start]
                            alt=simulate(center,tick,book,arr,grid,ahead,tape,flip,delay,queue,2,score,
                                 1.e-5,-1.,EMPTY,rest*1000)
                            inv=(alt[0]-r[0])/(flip-winners[start])
                            assert abs(abs(inv)-r[11])<1.e-6
                            value=r[0]-inv*winners[start]
                            bid,ask=arr[240]/1000
                            mid=value+inv*(bid+ask)/2 if abs(inv)>1.e-6 else value
                            touch=value+inv*(bid if inv>0 else ask) if abs(inv)>1.e-6 else value
                            exits.append(dict(start=start,day=day,ratio=ratio,fill=fill,rest_ms=rest,shares=r[1],
                                              inv=inv,mid=mid,touch=touch,settle=r[0]))
                        if label=='full':
                            b=prior[start,rest,fill]
                            assert abs(float(b['pnl'])-r[0])<1.e-6 and abs(float(b['shares'])-r[1])<1.e-6
                        valid=mask&np.isfinite(spread)
                        result.append(dict(start=start,day=day,ratio=ratio,session=label,fill=fill,rest_ms=rest,
                              pnl=r[0],shares=r[1],fills=counts[0],mark1=r[4],marked=r[5],residual=r[11],
                              checks=valid.sum(),room=((spread>tick)&valid).sum()))
        print(day,len(result),flush=True)
    assert len(result)==3*sum(k[0] in lookup for k in prior)
    save('replay',result)
    save('minute_marks',exits)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True,type=Path)
    run(p.parse_args().cache)
