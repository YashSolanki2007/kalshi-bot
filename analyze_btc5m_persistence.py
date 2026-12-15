"""Measure same-address recurrence across BTC five-minute markets. No identity inference."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl

from analyze_btc5m_wallets import DAYS, EXCHANGE, OUT, START, C, source
from analyze_btc5m_transitions import epoch, write_rows

DEST = OUT / 'persistence'
FIRST = epoch(DAYS[0])
SLOTS = 288
END = SLOTS * len(DAYS)
SPLIT = 4 * SLOTS


def read_day(cache, day, stream):
    logs = (pl.scan_parquet(source(cache, 'onchain_fills', day))
            .select(START, 'maker', 'taker', 'token_amount', C('timestamp').dt.epoch('s').alias('ts'))
            .filter((C('taker') != EXCHANGE) & (C('maker') != C('taker')) & (C('token_amount') > 0)))
    if stream == 'in_window':
        logs = logs.filter((C('ts')-C('start')).is_between(0,299))
    return (logs.group_by('maker','start').agg(C('token_amount').sum().alias('shares'))
            .rename({'maker':'wallet'}).collect())


def screen(path):
    return set(pl.read_csv(OUT / path).filter(C('role')=='maker')['wallet'])


def ratio(a, b):
    return float(a/b) if b else None


def analyze(fills, name, selected, eligible, shortlist):
    wallets, idx = np.unique(fills['wallet'].to_numpy(),return_inverse=True)
    slot = (fills['start'].to_numpy()-FIRST)//300
    assert slot.min()==0 and slot.max()==END-1
    volume = np.zeros((len(wallets),END),dtype=float)
    volume[idx,slot] = fills['shares'].to_numpy()
    assert np.isclose(volume.sum(), fills['shares'].sum())
    active = volume>0
    observed = active.any(axis=0)
    counts = active.reshape(len(wallets),-1,SLOTS).sum(axis=2)
    days = counts>0
    ids = np.arange(END)
    periods = {'all':ids>=0,'later':ids>=SPLIT,'later_clean':(ids>=SPLIT)&(ids//SLOTS!=5)}
    assert selected.issubset(set(wallets))
    groups = {'all':np.ones(len(wallets),bool),'eligible':np.isin(wallets,list(eligible)),
              'screen':np.isin(wallets,list(selected)),'shortlist':np.isin(wallets,list(shortlist))}
    # Follow the most active makers by *past* shares without reference to performance.
    top = np.argsort(-volume[:,:SPLIT].sum(axis=1))[:100]
    groups['top100_volume'] = np.isin(np.arange(len(wallets)),top)
    if name=='primary':
        np.savez_compressed(DEST/'sessions.npz',wallets=wallets[groups['screen']].astype(str),
                            activity=active[groups['screen']],observed=observed)
        details = pl.DataFrame({'wallet':wallets,'initial_screen':groups['screen'],
                                'shortlist':groups['shortlist'],'top100_volume':groups['top100_volume'],
                                **{d:counts[:,i] for i,d in enumerate(DAYS)},
                                'days':days.sum(axis=1),'markets':counts.sum(axis=1),
                                'later_days':days[:,4:].sum(axis=1),'later_markets':counts[:,4:].sum(axis=1),
                                'shares':volume.sum(axis=1)})
        details.sort('shares',descending=True).write_csv(DEST/'by_address.csv',float_precision=3)
        (details.filter(C('initial_screen')).join(pl.read_csv(OUT/'screen.csv').filter(C('role')=='maker')
                .select('wallet','rank'),on='wallet').sort('rank').write_csv(DEST/'screen_activity.csv',float_precision=3))
    stats, daily, distribution = [],[],[]
    for group,mask in groups.items():
        a = active[mask]
        v = volume[mask]
        d = days[mask]
        for j,day in enumerate(DAYS):
            now = d[:,j]
            section = slice(j*SLOTS,(j+1)*SLOTS)
            daily.append(dict(sample=name,group=group,day=day,markets=observed[section].sum(),
                              wallets=now.sum(),returning_from_yesterday=(now & d[:,j-1]).sum() if j else None,
                              also_tomorrow=(now & d[:,j+1]).sum() if j<7 else None,
                              median_markets_active=np.median(counts[mask,j][now]),
                              volume_share=v[:,section].sum()/volume[:,section].sum()))
        for period,use in periods.items():
            keep=observed & use
            adjacent=np.flatnonzero(keep[:-1] & keep[1:])
            per_wallet=a[:,keep].sum(axis=1)
            per_day=d[:,use[::SLOTS]].sum(axis=1)
            present=per_wallet>0
            n=per_day.max()
            for k in range(n+1):
                subset=per_day==k
                if group=='all' and k==0:
                    continue
                distribution.append(dict(sample=name,group=group,period=period,days=k,wallets=subset.sum(),
                                         fraction_shares=v[subset][:,keep].sum()/volume[:,keep].sum()))
            before=a[:,adjacent]
            after=a[:,adjacent+1]
            day_pairs=np.flatnonzero(use[::SLOTS][1:] & use[::SLOTS][:-1])
            tomorrow=(d[:,day_pairs]&d[:,day_pairs+1]).sum()
            stats.append(dict(sample=name,group=group,period=period,markets=keep.sum(),pairs=len(adjacent),
                              wallets=present.sum(),daily=(per_day==n).sum(),days_possible=n,
                              median_markets_active=np.median(per_wallet[present]),median_markets_cohort=np.median(per_wallet),
                              at_least_half=(per_wallet>=keep.sum()/2).sum(),at_least_90pct=(per_wallet>=keep.sum()*.9).sum(),
                              every_session=(per_wallet==keep.sum()).sum(),
                              next_market=ratio((before&after).sum(),before.sum()),
                              next_day=ratio(tomorrow,d[:,day_pairs].sum()),
                              prior_market_share=ratio((v[:,adjacent+1]*before).sum(),v[:,adjacent+1].sum()),
                              volume_share=ratio(v[:,keep].sum(),volume[:,keep].sum())))
    return stats,daily,distribution


def main(cache):
    DEST.mkdir(exist_ok=True,parents=True)
    outputs=[[],[],[]]
    for name in ['primary','in_window']:
        fills=pl.concat([read_day(cache,d,name) for d in DAYS])
        for out,rows in zip(outputs,analyze(fills,name,screen('screen.csv'),screen('wallets.csv'),screen('research_only.csv'))):
            out.extend(rows)
    for label,rows in zip(['summary','daily','day_counts'],outputs):
        write_rows(DEST/f'{label}.csv',rows,list(rows[0]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    main(parser.parse_args().cache)
