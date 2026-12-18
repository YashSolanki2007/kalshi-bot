"""Frozen quote replay with a side-specific filter and a fill-conditioned Ridge model."""
import argparse
from pathlib import Path
import numpy as np
import polars as pl
from numba import njit
import replay_maker_quotes as old
from cancellation_features import S, GRID, TRAIN, VAL, TEST, HORIZONS, OUT, NAMES, save
from cancellation_models import linear, fill_features, FILL_NAMES, dataset, mat

# Use old depth2 logic verbatim for base prices, inventory caps, priority and arrival checks.
# guard 0 = unchanged, 1 = signed midpoint forecast, 2 = signed expected post-fill mark,
# 3 = only pull existing orders, 4 = only filter new orders, 5 = side-randomized placebo.
@njit
def simulate(center, tick, obs, arrival, arrival_tick, ahead_qty, tape, outcome, delay, queue, guard, score, threshold, slope, records, min_rest_us=0, counts=None):
    # All limit prices in thousandths of a dollar. One ordinary tick = 10 units.
    times,px,size,direction,future,f1=tape
    placed=np.zeros(2)
    left=np.zeros(2)
    ahead=np.zeros(2)
    posted=np.zeros(2)
    target=np.zeros(2)
    desired_qty=np.zeros(2)
    inv=cash=shares=marks=marked=0.
    fills=posts=both=width_sum=better=n=0
    max_inv=skipped=pulled=blocked=exposure=live=pending=0.
    one=one_n=0.
    for i in range(1201):
        now=i*250000
        for phase in range(2):
            cutoff=now+phase*delay
            while n<len(times) and times[n]<cutoff:
                j=0 if direction[n]<0 else 1
                sign=1-2*j
                through=sign*(placed[j]-px[n])
                if left[j]>0 and times[n]>=posted[j]+min_rest_us and (through>1e-6 or (queue and through>=-1e-6)):
                    if through>1e-6:
                        ahead[j]=0.
                    available=max(0.,size[n]-ahead[j])
                    ahead[j]=max(0.,ahead[j]-size[n])
                    q=min(left[j],available)
                    if q>0:
                        if counts is not None:
                            counts[0]+=1
                            counts[1]+=int(left[j]==5.)  # First execution on a fresh five-share order.
                            counts[2]+=int(j==0)
                        left[j]-=q
                        inv+=sign*q
                        cash-=sign*q*placed[j]/1000
                        max_inv=max(max_inv,abs(inv))
                        shares+=q
                        fills+=1
                        if phase==1 and desired_qty[j]>=0:
                            pending+=q
                        if np.isfinite(f1[n]):
                            mo=sign*(f1[n]-placed[j])/10
                            one+=q*mo
                            one_n+=q
                            if len(records)>0:
                                # Most recent decision that could still affect this fill.
                                k=int((times[n]-delay)//250000)
                                assert 0<=k<1200
                                edge=sign*((obs[k,0]+obs[k,1])*.5-placed[j])/10
                                records[n,0]=k
                                records[n,1]=sign
                                records[n,2]=edge
                                records[n,3]=q
                                records[n,4]=mo
                        if np.isfinite(future[n]):
                            marks+=sign*q*(future[n]-placed[j])/10
                            marked+=q
                n+=1
            if phase==0:
                if i<1200:
                    live+=int(left[0]>0)+int(left[1]>0)
                    exposure+=abs(inv)
                target[:]=0.
                desired_qty[:]=0.
                if i>=1200 or not np.isfinite(center[i]):
                    continue
                bid,ask=obs[i,0],obs[i,1]
                step=tick[i]
                fair=center[i]-1.5*inv
                # Use the nearest feasible full width and round the center on that grid.
                steps=max(1,int(np.floor(20./step+.5+1e-7)))
                buy=step*np.floor(fair/step-steps/2+.5+1e-9)
                sell=buy+steps*step
                buy=min(buy,ask-step)
                sell=max(sell,bid+step)
                for j in range(2):
                    p=buy if j==0 else sell
                    if p<step or p>1000-step or p%step!=0:
                        continue
                    keep=placed[j]==p and left[j]>1e-8
                    allowed=25-(1-2*j)*inv-left[j]>=5-1e-8
                    if guard and (keep or allowed):
                        edge=(1-2*j)*((bid+ask)*.5-p)/10
                        bad=score[i,j]+slope*edge < threshold
                        if bad and (guard!=3 or keep) and (guard!=4 or not keep):
                            skipped+=1
                            if keep:
                                pulled+=1
                            else:
                                blocked+=1
                            continue
                    if keep:
                        target[j]=p
                        desired_qty[j]=-1.
                    elif allowed:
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
                    posted[j]=cutoff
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
    return cash+inv*outcome,shares,marks,marked,one,one_n,skipped,pulled,blocked,posts,max_inv,abs(inv),exposure/1200,live,pending


FIELDS='pnl shares marks marked mark1 marked1 skips pulls blocks posts peak residual exposure live pending'.split()
EMPTY=np.empty((0,5))
ZERO=np.zeros((1200,2))
SETTINGS=[(50000,1),(250000,1),(50000,0)]
LIMITS=[-.05,-.1,-.25,-.5,-.75,-1.,-1.5,-2.]
FILL_LIMITS=[0.,-.25,-.5,-.75,-1.,-1.25,-1.5,-2.,-2.5,-3.,-4.]
FORECASTS=['raw_1000','cdf_1000','book_1000','book_cdf_1000','full_ols_1000']+['full_'+str(h) for h in HORIZONS]+['book_250','book_cdf_250']
COND=['conditional','conditional_book','conditional_pull','conditional_post','conditional_edge']
POLICIES=FORECASTS+COND+['pull_only','post_only']
OUTCOMES=old.OUT.parent/'transitions/markets.csv'


def outcomes():
    return {r['start']:int(r['winner']=='Up') for r in pl.read_csv(OUTCOMES).iter_rows(named=True)
            if r['winner'] in ('Up','Down')}


def rounds(cache,day,winners,settings):
    d=dataset(cache,day)
    data={k:d[k] for k in d.files}
    forecasts={}
    if day not in TRAIN:
        with np.load(cache/'cancellation'/day/'predictions.npz') as pred:
            forecasts={k:pred[k] for k in FORECASTS}
    obs,ex,dobs,dex,ticks,trades=old.load(cache,day)
    for u,start in enumerate(data['start']):
        if start not in winners: continue
        now=start*S+GRID
        book=old.book_at(obs[start],now)
        base=book.mean(axis=1)+.5*old.depth_at(now,dobs[start])[0]
        te,tr=ticks.get(start,(10**18,10**18))
        tick=np.where(now>=tr,1.,10.)
        dt,px,size,direction=trades[start]
        def mark(k):
            future=old.book_at(ex[start],dt+k*S).mean(axis=1)
            future[dt+k*S>=(start+300)*S]=np.nan
            return future
        tape=(dt-start*S,px,size,direction,mark(5),mark(1))
        for delay,q in settings:
            arr=old.book_at(ex[start],now+delay)
            ahead=old.queue_size(now+delay,arr,dex[start])
            arr_tick=np.where(now+delay>=te,1.,10.)
            args=(base,tick,book,arr,arr_tick,ahead,tape,winners[start],delay,q)
            yield start,data['x'][u],data['valid'][u],{k:v[u] for k,v in forecasts.items()},args


def examples(args,x,valid):
    records=np.zeros((len(args[6][0]),5))
    v=simulate(*args,0,ZERO,0.,0.,records)
    a=records[records[:,3]>0]
    a=a[valid[a[:,0].astype(int)]]
    features=fill_features(x[a[:,0].astype(int)],a[:,1],a[:,2])
    return v,features,a[:,3],a[:,4]


def fit_fill(cache,winners):
    batches=[]
    for day in TRAIN:
        for start,x,ok,pred,args in rounds(cache,day,winners,SETTINGS[:1]):
            batches.append(examples(args,x,ok)[1:])
        print('Fill training',day,flush=True)
    x,w,y=[np.concatenate(li) for li in zip(*batches)]
    assert x.shape[1]==len(FILL_NAMES)
    a,b=linear(x,y,w)
    save('conditional_fit',[dict(term=k,weight=c,n=len(y),shares=w.sum()) for k,c in zip(['constant']+FILL_NAMES,[a,*b])])
    variants={'conditional':(a,b)}
    btc='gap gap1 r1 r5 late_gap vol10 vol60 ratio age abs_gap'.split()
    for name,cols in [('conditional_book',[k for k in FILL_NAMES if k not in btc]),
                      ('conditional_edge',['edge','distance','side','remaining','central','recent_vol'])]:
        idx=[FILL_NAMES.index(k) for k in cols]
        intercept,coeff=linear(x[:,idx],y,w)
        expanded=np.zeros(len(FILL_NAMES))
        expanded[idx]=coeff
        variants[name]=intercept,expanded
    save('conditional_ablations',[dict(model=k,term=term,weight=value) for k,(a,b) in variants.items()
         for term,value in zip(['constant']+FILL_NAMES,[a,*b])])
    return variants


def scores(x,ok,pred,model):
    result={}
    for name in FORECASTS:
        v=pred[name]
        result[name]=(1,np.column_stack([v,-v]).astype('f8'),0.)
    m=[fill_features(x,np.full(len(x),sign),np.zeros(len(x))) for sign in [1,-1]]
    for name,(a,b) in model.items():
        base=[np.where(ok,a+mat(f,b),1.e8) for f in m]
        result[name]=(2,np.column_stack(base),b[-1]+b[-2])
    for label,mode in [('conditional_pull',3),('conditional_post',4)]:
        result[label]=(mode,*result['conditional'][1:])
    for label,mode in [('pull_only',3),('post_only',4)]:
        result[label]=(mode,result['full_1000'][1],0.)
    return result


def run(cache):
    winners=outcomes()
    model=fit_fill(cache,winners)
    val={}; limits={}; rows=[]; conditional=[]
    for start,x,ok,pred,args in rounds(cache,VAL,winners,SETTINGS[:1]):
        base=simulate(*args,0,ZERO,0.,0.,EMPTY)
        val.setdefault(('baseline',0.),np.zeros(len(base)))[:] += base
        for label,(mode,v,slope) in scores(x,ok,pred,model).items():
            for cut in FILL_LIMITS if label in COND else LIMITS:
                a=simulate(*args,mode,v,cut,slope,EMPTY)
                val.setdefault((label,cut),np.zeros(len(a)))[:] += a
    base=val['baseline',0.]
    for label in POLICIES:
        # Freeze best validation P&L/share subject to retaining 60% of volume.
        candidates=[(t[0]/t[1],cut) for (name,cut),t in val.items() if name==label and t[1]>=.60*base[1]]
        limits[label]=max(candidates)[1] if candidates else -1.e6
    save('validation',[dict(rule=k,threshold_c=cut,selected=cut==limits.get(k,0),pnl=t[0],shares=t[1],
             pnl_c_share=100*t[0]/max(1,t[1]),retention=t[1]/base[1],skips=t[6]) for (k,cut),t in val.items()])
    print('Frozen cutoffs',limits,flush=True)
    for day in TEST:
        for start,x,ok,pred,args in rounds(cache,day,winners,SETTINGS):
            delay,q=args[-2:]
            scenario=(start,day,delay//1000,'queue' if q else 'strict')
            if (delay,q)==SETTINGS[0]:
                base,fx,w,y=examples(args,x,ok)
                p=mat(fx,model['conditional'][1])+model['conditional'][0]
                conditional.append((start,len(y),w.sum(),w@y,w@p,w@(y*y),w@((p-y)**2)))
            else:
                base=simulate(*args,0,ZERO,0.,0.,EMPTY)
            rows.append((*scenario,'baseline',*base))
            for label,(mode,v,slope) in scores(x,ok,pred,model).items():
                a=simulate(*args,mode,v,limits[label],slope,EMPTY)
                rows.append((*scenario,label,*a))
                if label in ['full_1000','book_1000','conditional']:
                    # Matched opportunity count, assigned blindly in time and side.
                    reject=v<limits[label]
                    if label=='conditional':
                        reject=(v+slope)<limits[label]
                    rand=np.random.default_rng(int(start)).permutation(reject.ravel()).reshape(v.shape)
                    a=simulate(*args,5,(-rand.astype(float)), -.5,0.,EMPTY)
                    rows.append((*scenario,'shuffle_'+label,*a))
        print('Evaluated',day,len(rows),flush=True)
    pl.DataFrame(rows,schema='start day delay fill rule'.split()+FIELDS,orient='row').write_csv(OUT/'rounds.csv')
    pl.DataFrame(conditional,schema='start n shares actual predicted base_sse sse'.split(),orient='row').write_csv(OUT/'conditional_test.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    run(p.parse_args().cache)
