"""Compare periodic inventory rules using the prior BTC five-minute queue replay."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import numpy as np
import polars as pl
from numba import njit
import replay_maker_quotes as old

OUT=old.OUT.parent/'position_risk'
GRID,SECOND=old.GRID,old.SECOND
RULES=['baseline','no_skew','size','against','aligned','underwater','both','volatile','price_vs_cost','no_skew_against','recent_against',
       'no_skew_size','no_skew_underwater','no_skew_both','no_skew_price','periodic','periodic_against','exit_against',
       'periodic_size','periodic_underwater','periodic_both','periodic_price']


def maker_flow(now,group,names,window=30):
    # Volume-weighted, signed Up exposure from recently observable passive fills only.
    empty=np.zeros(len(now))
    if group is None:
        return empty,empty
    block,wallet,qty,price,side=group
    use=np.isin(wallet,names)
    t=block[use]+SECOND
    hi=np.searchsorted(t,now,'right')
    lo=np.searchsorted(t,now-window*SECOND,'right')
    def total(x):
        a=np.r_[0.,np.cumsum(x[use])]
        return a[hi]-a[lo]
    volume=total(qty)
    valid=volume>=10
    denom=np.maximum(volume,1.e-9)
    return np.where(valid,total(qty*side)/denom,0.),np.where(valid,total(qty*price)/denom,np.nan)


def movement(mid):
    # Trailing 10-second realized movement of the contract, in cents.
    squared=np.diff(mid/10,prepend=np.nan)**2
    c=np.r_[0.,np.nancumsum(squared)]
    n=np.r_[0,np.cumsum(np.isfinite(squared))]
    end=np.arange(1,len(mid)+1)
    start=np.maximum(0,end-40)
    return np.where(n[end]-n[start]>=36,np.sqrt(c[end]-c[start]),np.nan)


@njit
def update_cost(inv,avg,change,price):
    if inv*change>=0:
        return (abs(inv)*avg+abs(change)*price)/(abs(inv)+abs(change))
    if abs(change)>abs(inv):
        return price
    if abs(change)==abs(inv):
        return 0.
    return avg


@njit
def gate(rule,inv,avg,mid,flow,vol,maker_price,recent):
    if rule>=18: rule-=7
    if rule==11: rule=2
    if rule==12: rule=5
    if rule==13: rule=6
    if rule==14: rule=8
    if rule==16 or rule==17: rule=3
    if abs(inv)<10.-1.e-8:
        return 0.
    side=np.sign(inv)
    underwater=(mid-avg)*side<0.
    against=flow*side<=-.4
    active=(rule==2 or (rule in (3,9) and against) or (rule==4 and flow*side>=.4)
            or (rule==5 and underwater) or (rule==6 and against and underwater)
            or (rule==7 and vol>=5.) or (rule==8 and (maker_price-avg)*side<=-10.)
            or (rule==10 and recent*side<=-.4))
    return side if active else 0.


@njit
def simulate(center, tick, obs, arrival, arrival_tick, ahead_qty, tape, outcome, delay, queue, rule, flow, volatility, maker_price, recent, states):
    # All limit prices in thousandths of a dollar. One ordinary tick = 10 units.
    times,px,size,direction,future=tape
    placed=np.zeros(2)
    left=np.zeros(2)
    ahead=np.zeros(2)
    target=np.zeros(2)
    desired_qty=np.zeros(2)
    inv=cash=shares=marks=marked=0.
    fills=posts=both=width_sum=better=n=0
    skew_inv=max_inv=avg=paused=blocked=exposure=0.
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
                        avg=update_cost(inv,avg,sign*q,placed[j])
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
                if i<1200:
                    exposure+=abs(inv)
                if i%20==0:
                    paused=0.
                    skew_inv=inv
                if i>=1200 or not np.isfinite(center[i]):
                    continue
                bid,ask=obs[i,0],obs[i,1]
                step=tick[i]
                mid=(bid+ask)*.5
                if i%20==0:
                    paused=gate(rule,inv,avg,mid,flow[i],volatility[i],maker_price[i],recent[i])
                    if rule==0 and abs(inv)>=10.-1.e-8:
                        states[i//20,0]=inv
                        states[i//20,1]=avg
                if paused*inv<=0 or abs(inv)<10.-1.e-8:
                    paused=0.
                if paused!=0:
                    blocked+=1
                # Keep a sampled skew for at most five seconds or until we flatten/reverse.
                if skew_inv*inv<=0:
                    skew_inv=0.
                control=inv
                if rule in (1,9,11,12,13,14):
                    control=0.
                elif rule in (15,16) or rule>=18:
                    control=skew_inv
                fair=center[i]-1.5*control
                # Use the nearest feasible full width and round the center on that grid.
                steps=max(1,int(np.floor(20./step+.5+1e-7)))
                buy=step*np.floor(fair/step-steps/2+.5+1e-9)
                sell=buy+steps*step
                buy=min(buy,ask-step)
                sell=max(sell,bid+step)
                if rule==17 and paused>0:
                    sell=max(bid+step,sell-step)
                if rule==17 and paused<0:
                    buy=min(ask-step,buy+step)
                for j in range(2):
                    if (1-2*j)*paused>0:
                        continue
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
    return cash+inv*outcome,shares,marks,marked,blocked,exposure/1200,max_inv,abs(inv)


def study(cache):
    OUT.mkdir(exist_ok=True,parents=True)
    outcomes={int(r['start']):int(r['winner']=='Up') for r in pl.read_csv(old.OUT.parent/'transitions/markets.csv').iter_rows(named=True)
              if r['winner'] in ('Up','Down')}
    profiles={}
    with open(old.OUT/'selection.csv') as f:
        for r in csv.DictReader(f):
            if r['lookback']=='150' and r['k']=='5':
                t=int(datetime.fromisoformat(r['first_test'].replace('Z','+00:00')).timestamp())
                profiles[t,150,5]=(r['wallets'].split(),None)
    rows,events=[],[]
    for day in old.DAYS:
        obs,ex,dobs,dex,ticks,trades=old.load(cache,day)
        activity=old.wallets(cache,day,profiles)
        for start in range(old.epoch(day),old.epoch(day)+86400,300):
            if start<old.FIRST or any(start not in x for x in [obs,ex,dobs,dex,trades,outcomes]):
                continue
            t=old.FIRST+((start-old.FIRST)//old.BLOCK)*old.BLOCK
            names=profiles[t,150,5][0]
            now=start*SECOND+GRID
            book=old.book_at(obs[start],now)
            mid=book.mean(axis=1)
            center=mid+.5*old.depth_at(now,dobs[start])[0]
            vol=movement(mid)
            flow,mp=maker_flow(now,activity.get(start),names)
            recent,_=maker_flow(now,activity.get(start),names,10)
            te,tr=ticks.get(start,(10**18,10**18))
            tick=np.where(now>=tr,1.,10.)
            dt,price,size,direction=trades[start]
            future=old.book_at(ex[start],dt+5*SECOND).mean(axis=1)
            tape=(dt-start*SECOND,price,size,direction,future)
            target=old.book_at(ex[start],now+5*SECOND).mean(axis=1)
            for delay,queue in [(50000,1),(250000,1),(50000,0)]:
                arrival=old.book_at(ex[start],now+delay)
                q=old.queue_size(now+delay,arrival,dex[start])
                grid=np.where(now+delay>=te,1.,10.)
                states=np.zeros((60,2))
                for rule,label in enumerate(RULES):
                    v=simulate(center,tick,book,arrival,grid,q,tape,outcomes[start],delay,queue,rule,
                               flow,vol,mp,recent,states)
                    rows.append((start,day,delay//1000,queue,label,*v))
                if delay==50000 and queue:
                    for j in np.flatnonzero(states[:,0]):
                        inv,avg=states[j]
                        i=20*j
                        s=np.sign(inv)
                        events.append((start,j*5,inv,avg/10,mid[i]/10,(mid[i]-avg)*s/10,flow[i]*s,
                         vol[i],(target[i]-mid[i])*s/10,(outcomes[start]*1000.-mid[i])*s/10))
        print(day,len(rows),len(events),flush=True)
    pl.DataFrame(rows,schema='start day delay queue rule pnl shares marks marked blocked exposure peak residual'.split(),
                 orient='row').write_csv(OUT/'rounds.csv')
    pl.DataFrame(events,schema='start seconds inv cost_c mid_c signed_pnl_c signed_flow vol_c next5_c to_close_c'.split(),
                 orient='row').write_csv(OUT/'states.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True,type=Path)
    study(p.parse_args().cache)
