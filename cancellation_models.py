"""Chronological linear fits. Predict changes from the received midpoint, in cents."""
import argparse
from pathlib import Path
import numpy as np
from cancellation_features import TRAIN, VAL, TEST, HORIZONS, VOL_NAMES, BOOK, BTC, NAMES, save

SPECS={**{'cdf_'+k:['gap_'+k] for k in VOL_NAMES[:-1]},'raw':['raw_cdf'],'cdf':['gap'],'btc':BTC,
       'book':BOOK,'book_cdf':BOOK+['gap'],'full_ols':BOOK+BTC,'full':BOOK+BTC}
FILL_NAMES=['side','gap','gap1','r1','r5','top','five','micro','depth','ofi','flow','move250',
            'move1','mid','late_gap','spread','recent_vol','central','remaining','vol10','vol60','ratio','age',
            'missing_depth','abs_move','abs_gap','abs_ofi','edge','distance']


def dataset(cache,day):
    return np.load(cache/'cancellation'/day/'features.npz')


def mat(a,b):
    # Use explicit contraction, including for degenerate columns on Accelerate BLAS.
    out=np.einsum('ij,j->i',a,b,optimize=False)
    assert np.isfinite(out).all()
    return out


def linear(x,y,weight=None,ridge=.001):
    x=np.asarray(x,dtype='f8')
    y=np.asarray(y,dtype='f8')
    w=np.ones(len(y)) if weight is None else np.array(weight,dtype='f8')
    w/=w.sum()
    mu=np.einsum('i,ij->j',w,x)
    x=x-mu
    sd=np.sqrt(np.einsum('i,ij,ij->j',w,x,x))
    sd[sd<1.e-9]=1.
    x/=sd
    ym=np.sum(w*y)
    gram=np.einsum('ij,ik->jk',x*w[:,None],x,optimize=True)
    vec=np.einsum('ij,i->j',x,w*(y-ym))
    b=np.linalg.lstsq(gram+ridge*np.eye(len(sd)),vec,rcond=1.e-10)[0]/sd
    a=ym-np.sum(b*mu)
    assert np.all(np.isfinite(b)) and np.isfinite(a)
    return a,b


def fill_features(x,sign,edge):
    # 'edge' is the per-share distance from the decision midpoint to the limit.
    def col(k):
        return x[:,NAMES.index(k)]
    signed=[sign*col(k) for k in FILL_NAMES[1:15]]
    state=[col(k) for k in FILL_NAMES[15:24]]
    return np.column_stack([sign,*signed,*state,abs(col('move250')),abs(col('gap')),abs(col('ofi')),
                            edge,edge-col('spread')*.5])


def forecast(cache):
    batches=[]
    for day in TRAIN:
        d=dataset(cache,day)
        valid=d['valid']
        batches.append((d['x'][valid],d['y'][valid]))
    x=np.concatenate([a for a,b in batches]).astype('f8')
    y=np.concatenate([b for a,b in batches]).astype('f8')
    del batches
    coef=[]; models={}
    for j,h in enumerate(HORIZONS):
        use=np.isfinite(y[:,j])
        xt=x[use]; yt=y[use,j]
        for name,cols in SPECS.items():
            idx=[NAMES.index(k) for k in cols]
            a,b=linear(xt[:,idx],yt,ridge=.001 if name in ('book','book_cdf','btc','full') else 0.)
            beta=np.zeros(len(NAMES))
            beta[idx]=b
            models[name,h]=a,beta
            coef.extend(dict(model=name,horizon_ms=h,n=len(yt),term=k,weight=w) for k,w in zip(['constant']+cols,[a,*b]))
        print('Fitted',h,flush=True)
    save('coefficients',coef)
    del x,y,xt,yt
    rows=[]; cal=[]
    for day in [VAL]+TEST:
        d=dataset(cache,day)
        x=d['x']; y=d['y']; valid=d['valid']; mid=d['mid']
        predictions={}
        for j,h in enumerate(HORIZONS):
            ok=valid&np.isfinite(y[:,:,j])
            z=y[:,:,j][ok].astype('f8')
            for name in SPECS:
                a,b=models[name,h]
                pred=mat(x.reshape(-1,x.shape[-1]),b).reshape(valid.shape)+a
                p=pred[ok]
                move=z!=0
                rows.append(dict(day=day,horizon_ms=h,model=name,n=len(z),base_sse=np.sum(z*z),sse=np.sum((p-z)**2),
                             nonflat=move.sum(),right=(z*p>0).sum(),mean_abs=np.abs(p).sum(),
                             signed_move=np.sum(np.sign(p)*z)))
                if h==1000 or name in ('full','book','book_cdf'):
                    predictions[f'{name}_{h}']=np.where(valid,pred,0.).astype('f4')
                if name=='full' and h==1000:
                    for lo,hi in [(0,.1),(.1,.25),(.25,.5),(.5,1),(1,np.inf)]:
                        q=(abs(p)>=lo)&(abs(p)<hi)
                        cal.append(dict(day=day,lower_c=lo,n=q.sum(),predicted=np.abs(p[q]).sum(),realized=np.sum(np.sign(p[q])*z[q])))
        np.savez(cache/'cancellation'/day/'predictions.npz',**predictions)
        print('Predicted',day,flush=True)
    save('forecast_daily',rows)
    save('calibration_daily',cal)
    report=[]
    for h in HORIZONS:
        for name in SPECS:
            data=[r for r in rows if r['day'] in TEST and r['model']==name and r['horizon_ms']==h]
            def total(k): return sum(r[k] for r in data)
            n=total('n')
            report.append(dict(model=name,horizon_ms=h,n=n,base_rmse_c=(total('base_sse')/n)**.5,
                       rmse_c=(total('sse')/n)**.5,r2_pct=100*(1-total('sse')/total('base_sse')),
                       nonflat_accuracy=total('right')/total('nonflat'),mean_signed_move_c=total('signed_move')/n))
    save('forecast',report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    forecast(p.parse_args().cache)
