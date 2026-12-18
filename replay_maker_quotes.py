"""Walk-forward test of time-varying spreads and maker-informed price adjustments."""
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import polars as pl
from numba import njit
from prepare_maker_quotes import OUT, STEP, SECOND, DAYS, C, START, source, EXCHANGE, make_day
from analyze_btc5m_transitions import epoch,iso,write_rows
from backtest_btc5m import load_books

BEGIN=epoch(DAYS[0])
END=BEGIN+86400*len(DAYS)
GRID=np.arange(0,300*SECOND,250000)
SPECS=[(150,5),(150,1),(50,5)]
# Every 50 rounds, leave a full round between selection and deployment.
FIRST=BEGIN+151*300
BLOCK=50*300


def save(name,rows):
    write_rows(OUT/f"{name}.csv",rows,list(rows[0]))


def fit(cache):
    folder=cache/'maker_quotes'
    scores=pl.read_parquet(folder/'*/scores.parquet')
    widths=pl.read_parquet(folder/'*/widths.parquet')
    cover=pl.concat([pl.read_csv(path) for path in sorted(folder.glob("*/audit.csv"))])
    cover.write_csv(OUT/'coverage.csv')
    selected,curves,realized={},[],[]
    for t in range(FIRST,END,BLOCK):
        for length in [150,50]:
            before=(C('start')>=t-300*(length+1))&(C('start')<t-300)
            sub=scores.filter(before)
            candidates=(sub.group_by('wallet').agg(pl.len().alias("n"),C("mark").sum(),(C("buy")&C("sell")).sum().alias("two"))
             .filter((C('n')>=(40 if length==150 else 14))&(C("two")>=.3*C("n")))
             .with_columns((C("mark")/(C('n')+20)).alias("score")).sort(["score","wallet"],descending=[True,False]))
            if len(candidates)<5:
                continue
            for k in ([5,1] if length==150 else [5]):
                names=candidates['wallet'].head(k).to_list()
                # Compare only within later rounds in which both groups had usable executions.
                future=scores.filter((C('start')>=t)&(C('start')<t+BLOCK)&C('wallet').is_in(candidates['wallet'].to_list()))
                grouped=future.group_by('start').agg(
                    C('mark').filter(C('wallet').is_in(names)).mean().alias('selected'),
                    C('mark').filter(~C('wallet').is_in(names)).mean().alias('others'),
                    C('wallet').is_in(names).sum().alias('active'))
                for start,score,rest,active in grouped.sort('start').drop_nulls().iter_rows():
                    realized.append(dict(start=start,lookback=length,k=k,active=active,selected_c=score,others_c=rest))
                w=widths.filter(before&C('wallet').is_in(names))
                base=w['width'].sum()/w['n'].sum()
                tbl=w.group_by("bin").agg(C('width').sum(),C('n').sum(),C('pairs').sum(),C('pair_sum').sum())
                values=np.full(10,base)
                for b,total,n,count,paired in tbl.iter_rows():
                    # 25 pseudo-observations for the public width and 20 for sparse opposite-side pairs.
                    anchor=(total+25*base)/(n+25)
                    values[b]=np.clip((paired+20*anchor)/(count+20),.5,6.)
                selected[t,length,k]=(names,values)
                curves.append(dict(first_test=iso(t),last_train=iso(t-600),lookback=length,k=k,
                   available_train_markets=sub['start'].n_unique(),eligible=len(candidates),wallets=' '.join(names),
                   top_score_c=candidates['score'][0],**{f'width_{b*30}s':values[b] for b in range(10)}))
    save('selection',curves)
    save('wallet_markouts',realized)
    # Measure executed prices out of sample, separately from the public time series.
    by=defaultdict(list)
    for (t,L,k),(names,profile) in selected.items():
        w=widths.filter((C('start')>=t)&(C('start')<t+BLOCK)&C('wallet').is_in(names))
        by[L,k].append(w)
    # Keep each address only in its own forward selection windows.
    per_wallet=[]
    selected_fills=pl.concat(by[150,5])
    for address in {a for (t,L,k),(names,_) in selected.items() if L==150 and k==5 for a in names}:
        x=selected_fills.filter(C('wallet')==address)
        frozen=[t for (t,L,k),(names,_) in selected.items() if L==150 and k==5 and address in names]
        leaders=sum(selected[t,150,5][0][0]==address for t in frozen)
        for b in range(10):
            sample=x.filter(C('bin')==b)
            n=sample['n'].sum()
            pairs=sample['pairs'].sum()
            per_wallet.append(dict(wallet=address,selected_blocks=len(frozen),leader_blocks=leaders,
                elapsed_s=b*30,active_markets=sample['start'].n_unique(),observations=n,
                public_at_fill_c=sample['width'].sum()/n if n else '',pairs=pairs,
                paired_width_c=sample['pair_sum'].sum()/pairs if pairs else ''))
    save('per_wallet',sorted(per_wallet,key=lambda r:(-r['leader_blocks'],-r['selected_blocks'],r['wallet'],r['elapsed_s'])))
    rows=[]
    for (L,k),segments in by.items():
        w=pl.concat(segments)
        for b in range(10):
            x=w.filter(C('bin')==b)
            n=x['n'].sum()
            pairs=x['pairs'].sum()
            values=[curve[f'width_{b*30}s'] for curve in curves if curve['lookback']==L and curve['k']==k]
            rows.append(dict(lookback=L,k=k,elapsed_s=30*b,observations=n,public_at_fill_c=x['width'].sum()/n if n else '',
                 pairs=pairs,paired_width_c=x['pair_sum'].sum()/pairs if pairs else '',mean_target_c=np.mean(values)))
    save('wallet_curves',rows)
    return selected


@njit
def simulate(center, widths, tick, inside, obs, arrival, arrival_tick, ahead_qty, tape, outcome, delay, queue):
    # All limit prices in thousandths of a dollar. One ordinary tick = 10 units.
    times,px,size,direction,future=tape
    placed=np.zeros(2)
    left=np.zeros(2)
    ahead=np.zeros(2)
    target=np.zeros(2)
    desired_qty=np.zeros(2)
    inv=cash=shares=marks=marked=0.
    fills=posts=both=width_sum=better=n=0
    max_inv=0.
    for i in range(1201):
        now=i*250000
        for phase in range(2):
            cutoff=now+phase*delay
            while n<len(times) and times[n]<cutoff:
                j=0 if direction[n]<0 else 1
                sign=1-2*j
                through=sign*(placed[j]-px[n])
                if left[j]>0 and (through>1e-6 or (queue and through>=-1e-6)):
                    if through>1e-6:
                        ahead[j]=0.
                    available=max(0.,size[n]-ahead[j])
                    ahead[j]=max(0.,ahead[j]-size[n])
                    q=min(left[j],available)
                    if q>0:
                        left[j]-=q
                        inv+=sign*q
                        cash-=sign*q*placed[j]/1000
                        max_inv=max(max_inv,abs(inv))
                        shares+=q
                        fills+=1
                        if np.isfinite(future[n]):
                            marks+=sign*q*(future[n]-placed[j])/10
                            marked+=q
                n+=1
            if phase==0:
                target[:]=0.
                desired_qty[:]=0.
                if i>=1200 or not np.isfinite(center[i]):
                    continue
                bid,ask=obs[i,0],obs[i,1]
                step=tick[i]
                fair=center[i]-1.5*inv
                # Use the nearest feasible full width and round the center on that grid.
                steps=max(1,int(np.floor(widths[i]/step+.5+1e-7)))
                buy=step*np.floor(fair/step-steps/2+.5+1e-9)
                sell=buy+steps*step
                buy=min(buy,ask-step)
                sell=max(sell,bid+step)
                if inside and ask-bid>=2*step:
                    # Improve a side only when it stays strictly on the favorable side of fair.
                    if bid+step<fair-1e-6:
                        buy=max(buy,bid+step)
                    if ask-step>fair+1e-6:
                        sell=min(sell,ask-step)
                for j in range(2):
                    p=buy if j==0 else sell
                    if p<step or p>1000-step or p%step!=0:
                        continue
                    if placed[j]==p and left[j]>1e-8:
                        target[j]=p
                        desired_qty[j]=-1.
                    elif 25-(1-2*j)*inv-left[j]>=5-1e-8:
                        target[j]=p
                        desired_qty[j]=5.
            else:
                for j in range(2):
                    if desired_qty[j]<0:
                        continue
                    left[j]=placed[j]=ahead[j]=0.
                    p=target[j]
                    if p==0 or p%arrival_tick[i]!=0 or not np.isfinite(arrival[i,0]):
                        continue
                    if (j==0 and p>=arrival[i,1]) or (j==1 and p<=arrival[i,0]):
                        continue
                    placed[j]=p
                    posts+=1
                    left[j]=desired_qty[j]
                    lead=(1-2*j)*(p-arrival[i,j])
                    if lead>0:
                        better+=1
                    elif queue==1:
                        ahead[j]=ahead_qty[i,j] if lead==0 else 1e12
                if left[0]>1e-8 and left[1]>1e-8:
                    assert placed[1]>placed[0]
                    both+=1
                    width_sum+=(placed[1]-placed[0])/10
    assert max_inv<=25.0001
    return cash+inv*outcome,shares,marks,marked,posts,better,both,width_sum,fills,max_inv


def book_at(book,us):
    bucket,bid,ask,stamp=book
    i=np.searchsorted(bucket,us//STEP,side="right")-1
    b,a=bid[i],ask[i]
    ok=(i>=0)&(us-stamp[i]<=SECOND)&(b>0)&(b<a)&(a<1000)
    return np.column_stack([np.where(ok,x,np.nan) for x in (b,a)])


def by_market(data,fields):
    data=data.sort(['start',fields[0]])
    starts=data['start'].to_numpy()
    split=np.r_[0,np.flatnonzero(np.diff(starts))+1,len(starts)]
    arrays=[data[k].to_numpy() for k in fields]
    return {int(starts[a]):tuple(x[a:b] for x in arrays) for a,b in zip(split,split[1:]) if b>a}


def load(cache,day):
    dest=cache/'maker_quotes'/day
    book=load_books(cache,day,STEP).with_columns(*[(C(k)*1000).round() for k in ['bid','ask']])
    books=[by_market(book.filter(C("clock")==clock),['bucket','bid','ask','update']) for clock in ('receipt','exchange')]
    depth=pl.read_parquet(dest/'depth.parquet').with_columns(
        ((C('depth_bid')+C('depth_ask')-C('bid')-C('ask'))*500).alias('offset'))
    depth_obs=by_market(depth,['receipt','offset','ts'])
    depth_ex=by_market(depth,['ts','bid','ask','bq','aq'])
    ticks={s:(ts,r) for s,ts,r in pl.read_parquet(dest/'tick.parquet').iter_rows()}
    trade=pl.read_parquet(source(cache,'trades',day)).select(START,C('timestamp').cast(pl.Int64).alias('ts'),
        pl.when(C('outcome')=='yes').then(C('price')*1000).otherwise((1-C('price'))*1000).alias('px'),
        'size',pl.when((C('side')=='BUY')==(C('outcome')=='yes')).then(1).otherwise(-1).alias('direction'))
    trade=by_market(trade.filter((C('ts')>=C('start')*SECOND)&(C('ts')<(C('start')+300)*SECOND)&(C('size')>0)),
                    ['ts','px','size','direction'])
    return (*books,depth_obs,depth_ex,ticks,trade)


def wallets(cache,day,profiles):
    # On-chain observations ONLY, with no use of the historical tape matching algorithm.
    names=set()
    for (t,L,k),(addresses,_) in profiles.items():
        if t<epoch(day)+86400 and t+BLOCK>epoch(day):
            names.update(addresses)
    data=(pl.scan_parquet(source(cache,'onchain_fills',day))
        .filter((C('taker')!=EXCHANGE)&(C('maker')!=C('taker'))&C('maker').is_in(list(names)))
        .select(START,C('timestamp').cast(pl.Int64).alias('block'),C("maker"),
            C("token_amount").alias("qty"),pl.when(C("outcome")=="Yes").then(C("price")*1000)
            .otherwise((1-C("price"))*1000).alias("p"),
            pl.when((C("maker_side")=="BUY")==(C("outcome")=="Yes")).then(1).otherwise(-1).alias("sign"))
        .filter((C("block")>=C("start")*SECOND)&(C("block")<(C("start")+300)*SECOND))
        .collect())
    return by_market(data,['block','maker','qty','p','sign'])


def wallet_center(ready,group,curve,base,lag):
    if group is None:
        return base,np.zeros(len(GRID),bool)
    block,maker,vol,price,side=group
    addresses,_=curve
    ok=np.isin(maker,addresses)
    t=block[ok]+lag
    hi=np.searchsorted(t,ready,side='right')
    lo=np.searchsorted(t,ready-5*SECOND,side='right')
    def window(z):
        s=np.r_[0.,z.cumsum()]
        return s[hi]-s[lo]
    qty=vol[ok]
    # Undo half the expected width to proxy the maker's reservation price.
    bins=((block[ok]-ready[0])//(30*SECOND)).astype(int)
    implied=price[ok]+side[ok]*curve[1][bins]*5
    wt=window(qty)
    anchor=window(qty*implied)/np.maximum(wt,1e-8)
    use=(wt>=1.)&np.isfinite(base)
    return np.where(use,base+.25*np.clip(anchor-base,-20,20),base),use


def depth_at(times,snap):
    recv,offset,stamp=snap
    j=np.searchsorted(recv,times,'right')-1
    good=(j>=0)&(times-stamp[j]<=SECOND)&np.isfinite(offset[j])
    return np.where(good,np.clip(offset[j],-10,10),0.),good


def queue_size(at,arr,snap):
    ts,b,a,bq,aq=snap
    j=np.searchsorted(ts,at,'right')-1
    known=(j>=0)&(at-ts[j]<=250000)
    return np.column_stack([np.where(known&(np.rint(p[j]*1000)==arr[:,i]),q[j],1e12)
                            for i,(p,q) in enumerate([(b,bq),(a,aq)])])


def study(cache,limit=None):
    OUT.mkdir(exist_ok=True,parents=True)
    profiles=fit(cache)
    outcomes={int(r["start"]):int(r["winner"]=="Up") for r in
              pl.read_csv(OUT.parent/'transitions/markets.csv').filter(C("winner").is_in(["Up","Down"])).iter_rows(named=True)}
    result,prices,spread_rows,rounding=[],[],[],[]
    count_per_market=0
    for day in DAYS:
        obs,ex,dobs,dex,ticks,trades=load(cache,day)
        activity=wallets(cache,day,profiles)
        for start in range(epoch(day),epoch(day)+86400,300):
            if start<FIRST or any(start not in x for x in [obs,ex,dobs,dex,trades,outcomes]):
                continue
            t=FIRST+((start-FIRST)//BLOCK)*BLOCK
            if any((t,L,k) not in profiles for L,k in SPECS):
                continue
            now=start*SECOND+GRID
            obs_q=book_at(obs[start],now)
            mid=obs_q.mean(axis=1)
            delta,has_depth=depth_at(now,dobs[start])
            base=mid+.5*delta
            te,tr=ticks.get(start,(10**18,10**18))
            tick=np.where(now>=tr,1.,10.)
            dt,price,size,direction=trades[start]
            future=book_at(ex[start],dt+5*SECOND).mean(axis=1)
            tape=(dt-start*SECOND,price,size,direction,future)
            actual=(obs_q[:,1]-obs_q[:,0])/10
            # Public width includes all times with valid quotes, even when nobody fills.
            for b in range(10):
                mask=(GRID//(30*SECOND)==b)&np.isfinite(mid)
                for label,keep in [('all',mask),('central',mask&(mid>=200)&(mid<=800)),('outer',mask&((mid<200)|(mid>800)))]:
                    x=actual[keep]
                    if len(x):
                        spread_rows.append((start,b*30,label,len(x),x.sum(),(x<=1.00001).sum(),
                                            (x>tick[keep]/10+1e-7).sum(),(tick[keep]==1).sum(),(x>=2.9999).sum(),(x>=3*tick[keep]/10-1e-7).sum()))
            profiles_for_round=[profiles[t,L,k] for L,k in SPECS]
            widths=[v[1][GRID//(30*SECOND)]*10 for v in profiles_for_round]
            adjusted=[wallet_center(now,activity.get(start),v,base,SECOND) for v in profiles_for_round]
            slower,slowuse=wallet_center(now,activity.get(start),profiles_for_round[0],base,3*SECOND)
            both,use=adjusted[0]
            target=book_at(ex[start],now+5*SECOND).mean(axis=1)
            for label,estimate,coverage in [('depth',base,has_depth),('five',both,use),('one',*adjusted[1]),
                                             ('short',*adjusted[2]),('slower',slower,slowuse)]:
                valid=coverage&np.isfinite(target)&np.isfinite(mid)
                ref=mid if label=='depth' else base
                diff=(estimate-ref)/10
                prices.append((start,label,np.isfinite(mid).sum(),coverage[np.isfinite(mid)].sum(),valid.sum(),
                 np.abs(diff[valid]).sum(),(((target-ref)[valid]/10)**2).sum(),(((target-estimate)[valid]/10)**2).sum(),
                 ((diff[valid]*(target-ref)[valid])>0).sum(),(diff[valid]**2).sum()))
            w=widths[0]
            # Quotes use a common inventory skew and size. Nearest feasible tick is enforced.
            cases=[('mid4',mid,w*0+40,False),('mid2',mid,w*0+20,False),
                   ('depth4',base,w*0+40,False),('depth2',base,w*0+20,False),
                   ('fixed18',base,w*0+18,False),('wallet2',both,w*0+20,False),('flat',base,w*0+w.mean(),False),
                   ('curve',base,w,False),('curve_wallet',both,w,False),
                   ('narrow',base,.9*w,False),('narrow_wallet',both,.9*w,False),
                   ('improve_base',base,.9*w,True),('improve',both,.9*w,True),('one',adjusted[1][0],.9*widths[1],False),
                   ('short',adjusted[2][0],.9*widths[2],False),('slower',slower,.9*w,False)]
            count_per_market=len(cases)*6
            for scale,label in [(w,'curve'),(w*0+20,'fixed2')]:
                def rounded(x):
                    return tick*np.maximum(1,np.floor(x/tick+.5+1e-7))
                valid=np.isfinite(mid)
                for step in [10,1]:
                    ok=valid&(tick==step)
                    rounding.append((start,label,step/10,ok.sum(),(rounded(.9*scale)[ok]<rounded(scale)[ok]).sum()))
            for delay in [50000,250000]:
                at=now+delay
                arrival=book_at(ex[start],at)
                q=queue_size(at,arrival,dex[start])
                grid=np.where(at>=te,1.,10.)
                for queue,rule in enumerate(("strict","queue","touch")):
                    for name,fair,width,inside in cases:
                        v=simulate(fair,width,tick,inside,obs_q,arrival,grid,q,tape,outcomes[start],delay,queue)
                        result.append((start,day,name,delay//1000,rule,*v))
            if limit is not None and len(result)>=limit*count_per_market:
                break
        print(day,'markets',len(result)//max(1,count_per_market),flush=True)
        if limit is not None and len(result)>=limit*count_per_market:
            break
    pl.DataFrame(rounding,schema='start profile tick_c n changed'.split(),orient='row').write_csv(OUT/'rounding.csv')
    pl.DataFrame(result,schema='start day strategy delay_ms fill_rule pnl shares mark_total marked posts improvements live width_total fills peak'.split(),
                 orient='row').write_csv(OUT/'rounds.csv')
    pl.DataFrame(prices,schema='start signal decisions covered n absolute_delta baseline_sse sse right energy'.split(),orient='row').write_csv(OUT/'forecast_rounds.csv')
    pl.DataFrame(spread_rows,schema='start elapsed_s state n total small can_improve fine wide both_possible'.split(),orient='row').write_csv(OUT/'spread_rounds.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True,type=Path)
    args=p.parse_args()
    for day in DAYS:
        make_day(args.cache,day)
    study(args.cache)
