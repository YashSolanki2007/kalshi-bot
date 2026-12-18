"""Test activity filters based on trailing BTC volatility. No changes to price or inventory."""
import argparse
from pathlib import Path
import numpy as np
from analyze_inside_vol import Feed, DAYS, TEST, OUT, BASE, read, save, Q
from replay_cancellation import simulate, GRID, S, EMPTY, outcomes, old
from prepare_maker_quotes import make_depth


def signal_cuts(feed):
    # Predefined calibration sample. One trailing 60s observation at each market open.
    opens=np.array([int(x['start']) for x in read(BASE/'inside_fill_counts.csv')
                    if int(x['min_rest'])==0 and x['day']<TEST[0]])
    return np.nanquantile(feed.available(opens*S,60),Q)


def gates(band,adaptive):
    # A zero denotes unavailable or stale spot. Filter variants fall back to normal.
    quiet=(band>0)&(band<=2)
    yield 'original',np.zeros(len(band),bool),False
    yield 'skip_quiet',quiet,False
    yield 'join_quiet',quiet,True
    yield 'only_highest',(band>0)&(band<5),False
    yield 'only_middle',(band>0)&(band!=3),False
    yield 'only_quiet',band>2,False
    yield 'skip_relative_quiet',adaptive,False


def run(cache):
    feed=Feed(cache)
    cut=signal_cuts(feed)
    winners=outcomes()
    # At each open, calibrate a local 40th percentile on completed prior minutes only.
    minutes=np.arange(old.epoch(DAYS[0])+60,old.epoch(DAYS[-1])+86400,60)
    past=feed.available(minutes*S,60)
    previous={(int(x['start']),int(x['min_rest']),x['fill']):x for x in read(BASE/'inside_rounds.csv') if int(x['delay'])==50 and int(x['min_rest']) in (0,100)}
    rows=[]; checks=[]
    print('Calibration cutoffs',cut,flush=True)
    for day in DAYS:
        dest=cache/'maker_quotes'/day
        dest.mkdir(exist_ok=True,parents=True)
        if not (dest/'depth.parquet').exists():
            make_depth(cache,day,dest)
        obs,ex,dobs,dex,ticks,trades=old.load(cache,day)
        for start in sorted(set(obs)&set(ex)&set(dobs)&set(dex)&set(trades)&set(winners)):
            if (start,0,'queue') not in previous or not old.epoch(day)<=start<old.epoch(day)+86400: continue
            now=start*S+GRID
            book=old.book_at(obs[start],now)
            mid=book.mean(axis=1)
            center=mid+.5*old.depth_at(now,dobs[start])[0]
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
            rv=feed.available(now,60)
            band=np.where(np.isfinite(rv),np.searchsorted(cut,rv)+1,0)
            for b in np.unique(band):
                for state,mask in [('all',np.ones(len(GRID),bool)),('middle_20_80', (mid>=200)&(mid<=800)),('first_4min',GRID<240*S)]:
                    sel=(band==b)&mask&np.isfinite(mid)
                    if np.any(sel):
                        w=spread[sel]
                        checks.append(dict(day=day,start=start,state=state,band=b,n=len(w),tight=sum(w==tick[sel]),
                            improve=sum(w>tick[sel]),both=sum(w>=3*tick[sel]),total_c=w.sum()/10))
            delay=50000
            arr=old.book_at(ex[start],now+delay)
            ahead=old.queue_size(now+delay,arr,dex[start])
            grid=np.where(now+delay>=te,1.,10.)
            stop=np.searchsorted(minutes,start)
            history=past[max(0,stop-360):stop]
            local=np.nanquantile(history,.4) if len(history)>=60 else np.nan
            for name,mask,join in gates(band,rv<=local):
                score=half.copy()
                if join:
                    score[mask]+=2.e-5  # 0.00002 cents permits equality but never a full tick behind.
                else:
                    score[mask]=-1.e6
                for queue,fill in [(1,'queue'),(0,'strict')]:
                    for rest in (0,100):
                        counts=np.zeros(3,dtype=np.int64)
                        r=simulate(center,tick,book,arr,grid,ahead,tape,winners[start],delay,queue,2,score,
                                 1.e-5,-1.,EMPTY,rest*1000,counts)
                        if name=='original':
                            check=previous[start,rest,fill]
                            assert abs(float(check['pnl'])-r[0])<1e-6 and abs(float(check['shares'])-r[1])<1e-6
                        rows.append(dict(day=day,start=start,policy=name,fill=fill,min_rest_ms=rest,
                              pnl=r[0],shares=r[1],fills=counts[0],mark1=r[4],marked=r[5],residual=r[11]))
        print(day,len(rows),flush=True)
    assert len(rows)==len(previous)*7
    save('policy_rounds',rows); save('spread_checks',checks)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True,type=Path)
    run(p.parse_args().cache)
