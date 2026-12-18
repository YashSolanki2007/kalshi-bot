"""Post hoc stress test of the inside-only rule. It needs no BTC feed or learned inputs."""
import argparse
from pathlib import Path
import numpy as np
import polars as pl
from prepare_maker_quotes import make_depth
from replay_cancellation import GRID, S, EMPTY, TEST, TRAIN, VAL, OUT, old, simulate, outcomes, save


def run(cache):
    winners=outcomes()
    records=[]
    fill_rows=[]
    for day in TEST+TRAIN+[VAL,'2026-08-12','2026-08-13']:
        dest=cache/'maker_quotes'/day
        dest.mkdir(exist_ok=True,parents=True)
        if not (dest/'depth.parquet').exists():
            make_depth(cache,day,dest)
        obs,ex,dobs,dex,ticks,trades=old.load(cache,day)
        for start in sorted(set(obs)&set(ex)&set(dobs)&set(dex)&set(trades)&set(winners)):
            if not old.epoch(day)<=start<old.epoch(day)+86400: continue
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
            half=np.repeat(((book[:,1]-book[:,0])/20.)[:,None],2,axis=1)
            for delay in (50000,250000):
                arr=old.book_at(ex[start],now+delay)
                ahead=old.queue_size(now+delay,arr,dex[start])
                grid=np.where(now+delay>=te,1.,10.)
                for queue in (0,1):
                    for rest in (0,50000,100000,250000):
                        counts=np.zeros(3,dtype=np.int64)
                        r=simulate(center,tick,book,arr,grid,ahead,tape,winners[start],delay,queue,2,half,
                                   1.e-5,-1.,EMPTY,rest,counts)
                        if delay==50000 and queue and rest in (0,100000):
                            spread=book[:,1]-book[:,0]
                            fill_rows.append((day,start,50,'queue',rest//1000,r[0],r[1],r[4],r[5],r[11],r[14],*counts,
                                              np.isfinite(spread).sum(),(spread>tick).sum(),(spread>=3*tick).sum()))
                        records.append((day,start,delay//1000,'queue' if queue else 'strict',rest//1000,
                                       r[0],r[1],r[4],r[5],r[11],r[14]))
        print(day,len(records),flush=True)
        frame=pl.DataFrame(records,schema='day start delay fill min_rest pnl shares m1 w1 residual pending'.split(),orient='row')
        frame.write_csv(OUT/'inside_rounds.csv')
        groups=['delay','fill','min_rest']
        def agg(df,keys):
            return (df.group_by(keys).agg(pl.len().alias('n'),(pl.col('shares')>0).sum().alias('traded'),
                pl.col('pnl').sum(),pl.col('shares').sum(),(pl.col('pnl').sum()*100/pl.col('shares').sum()).alias('pnl_c_share'),
                (pl.col('m1').sum()/pl.col('w1').sum()).alias('mark1'),pl.col('residual').mean(),
                (pl.col('pending').sum()/pl.col('shares').sum()).alias('pending_fraction')).sort(keys))
        agg(frame,['day']+groups).write_csv(OUT/'inside_daily.csv')
        period=pl.when(pl.col('day').is_in(TEST)).then(pl.lit('Aug19-21')).when(pl.col('day')<TRAIN[0]).then(
            pl.lit('Aug12-13')).otherwise(pl.lit('Aug14-18'))
        agg(frame.with_columns(period.alias('period')),['period']+groups).write_csv(OUT/'inside_stress.csv')


    cols="day start delay fill min_rest pnl shares m1 w1 residual pending fills orders buys valid_checks improve_one_or_more improve_both"
    freq=pl.DataFrame(fill_rows,schema=cols.split(),orient='row').sort(['min_rest','start'])
    freq.write_csv(OUT/'inside_fill_counts.csv')
    dist=[]
    for ms in (0,100):
        sample=freq.filter(pl.col('min_rest')==ms)
        for low,high in [(0,0),(1,4),(5,9),(10,27),(28,None)]:
            part=sample.filter(pl.col('fills').is_between(low,high if high is not None else sample['fills'].max()))
            dist.append(dict(min_rest_ms=ms,low=low,high=high,windows=len(part),fills=part['fills'].sum(),
                             buys=part['buys'].sum(),sells=part['fills'].sum()-part['buys'].sum(),
                             valid_checks=part['valid_checks'].sum(),improve_one_or_more=part['improve_one_or_more'].sum(),
                             improve_both=part['improve_both'].sum()))
    save('fill_distribution',dist)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True,type=Path)
    run(p.parse_args().cache)
