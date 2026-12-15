"""Cross-market participation and settlement P&L for matched Polymarket addresses."""
from pathlib import Path
import argparse
import numpy as np
import polars as pl
from fetch_cross_market import FIRST, MID, END, ROOT, SERIES, iso, write_rows

C=pl.col
FAMILIES=[f"{a}{h}m" for a,h in SERIES]
SUMS=["maker_shares","maker_notional","maker_pnl","up_flow","down_flow","shares","pnl","fees","maker_fills"]


def prepare(cache):
    markets=pl.read_csv(ROOT/"outcomes.csv").select("slug","start","series","up")
    assert markets["slug"].n_unique()==markets.height==9216
    audit=[]
    for t in range(FIRST,END,86400):
        for h in [5,15]:
            date=iso(t)[:10]
            paths=sorted(cache.glob(f"{h}_{date[-2:]}_??.parquet"))
            assert len(paths)==24
            df=(pl.read_parquet(paths,columns=["block_ts","tx_hash","log_index","exchange","maker","taker","side",
                                              "slug","outcome","price","size","fee"])
                .with_columns((C("taker")!=C("exchange")).alias("passive"),
                              C("block_ts").dt.epoch("s").alias("ts")))
            assert df.select(pl.struct("tx_hash","log_index").n_unique()).item()==df.height
            assert df.filter((C("size")<=0)|(~C("price").is_between(0,1))|
                             (~C("side").is_in(["buy","sell"]))|(~C("outcome").is_in(["up","down"]))).is_empty()
            # Verify the exchange-side summary matches the resting orders, once per hash.
            audit_tx=df.group_by("tx_hash").agg(
                pl.when(C("passive")).then(C("size")).otherwise(-C("size")).sum().abs().alias("err"),
                (~C("passive")).sum().alias("summaries"),(C("maker")==C("taker")).any().alias("self"))
            assert audit_tx.filter((C("err")>1e-5)|(C("summaries")!=1)).is_empty()
            excluded=audit_tx.filter(C("self")).select("tx_hash")
            df=(df.join(excluded,on="tx_hash",how="anti").drop("tx_hash","log_index","exchange","taker","block_ts")
                .join(markets,on="slug",how="left").rename({"maker":"wallet"}))
            assert not df["up"].null_count()
            df=df.with_columns(
                pl.when(C("side")=="buy").then(C("size")).otherwise(-C("size")).alias("signed"),
                pl.when(C("outcome")=="up").then(C("up")).otherwise(1-C("up")).alias("win")
            ).with_columns(
                (C("signed")*(C("win")-C("price"))-C("fee")).alias("pnl"),
                pl.when(C("outcome")=="up").then(C("signed")).otherwise(-C("signed")).alias("net"))
            for fam in [a+str(h)+"m" for a in ("btc","eth","sol","xrp")]:
                z=df.filter(C("series")==fam)
                mk=z.filter(C("passive"))
                audit.append(dict(day=date,series=fam,contracts=z["slug"].n_unique(),logged=z.height,
                                  maker_legs=mk.height,shares=mk["size"].sum(),maker_fees=mk["fee"].sum(),
                                  gross_mismatch=z["pnl"].sum()+z["fee"].sum()))
            (df.group_by("wallet","series","start").agg(
                C("size").filter(C("passive")).sum().alias("maker_shares"),
                (C("size")*C("price")).filter(C("passive")).sum().alias("maker_notional"),
                C("pnl").filter(C("passive")).sum().alias("maker_pnl"),
                C("size").filter(C("passive")&(C("net")>0)).sum().alias("up_flow"),
                C("size").filter(C("passive")&(C("net")<0)).sum().alias("down_flow"),
                C("size").sum().alias("shares"),C("pnl").sum(),C("fee").sum().alias("fees"),
                C("passive").sum().alias("maker_fills"))
              .write_parquet(cache/f"contracts_{date}_{h}.parquet"))
            # A change is known at the first half-minute checkpoint at or after its block.
            (df.filter(C("series")==f"btc{h}m")
               .with_columns(((C("ts")-C("start")+29)//60).clip(0,None).alias("tick"))
               .filter(C("tick")<h).group_by("wallet","start","tick").agg(C("net").sum())
               .write_parquet(cache/f"exposure_{date}_{h}.parquet"))
            print(date,h,df.height,"excluded self transactions",excluded.height,flush=True)
    write_rows(ROOT/"coverage.csv",audit,list(audit[0]))


def family_stats(df):
    return (df.group_by("wallet","series").agg(
        (C("maker_shares")>0).sum().alias("markets"),
        (C("start")//86400).filter(C("maker_shares")>0).n_unique().alias("days"),
        *[C(k).sum() for k in SUMS])
        .with_columns((100*C("pnl")/C("shares")).alias("all_c"),
                      pl.when(C("maker_shares")>0).then(100*C("maker_pnl")/C("maker_shares")).alias("maker_c"),
                      (C("maker_shares")/C("shares")).alias("passive_ratio"),
                      (pl.min_horizontal("up_flow","down_flow")/C("maker_shares")).alias("minority")))


def qualify(f):
    return f.filter((C("markets")>=30)&(C("days")>=2)&(C("passive_ratio")>=0.5)&(C("minority")>=0.1))


def both(f):
    return sorted(set(f.filter(C("series")=="btc5m")["wallet"]) &
                  set(f.filter(C("series")=="btc15m")["wallet"]))


def inventories(cache, wallets, major):
    # Reconstruct net outcome units, not capital, from both passive and aggressive legs.
    # A paired split or merge changes both outcomes equally and cancels in this difference.
    lookup={w:i for i,w in enumerate(wallets)}
    exposure=[]
    for h in (5,15):
        rows=pl.read_parquet(cache/f"exposure_*_{h}.parquet").filter(C("wallet").is_in(wallets))
        i=np.array([lookup[w] for w in rows["wallet"]])
        j=(rows["start"].to_numpy()-FIRST)//60+rows["tick"].to_numpy()
        book=np.zeros((len(wallets),(END-FIRST)//60))
        np.add.at(book,(i,j),rows["net"].to_numpy())
        exposure.append(book.reshape(len(wallets),-1,h).cumsum(axis=2).reshape(book.shape))
    a,b=exposure
    # Descriptive similarity, restricted to minutes where BOTH addresses have exposure.
    similarity=[]
    for h,book in zip((5,15),exposure):
        for wi,u in enumerate(major):
            for v in major[wi+1:]:
                left,right=book[lookup[u]],book[lookup[v]]
                joint=(abs(left)>=5)&(abs(right)>=5)
                if joint.sum()<100:
                    continue
                agree=((left[joint]*right[joint])>0).mean()
                similarity.append(dict(btc_minutes=h,wallet_a=u,wallet_b=v,minutes=joint.sum(),
                                       same_direction=agree))
    write_rows(ROOT/"similarity.csv",similarity,list(similarity[0]))
    concurrent=(abs(a)>=5)&(abs(b)>=5)
    aligned=(np.arange(a.shape[1])%15>=10)
    fields={"both_minutes":concurrent.sum(1),"overlap_5m":concurrent.reshape(len(a),-1,5).any(2).sum(1),
            "overlap_days":concurrent.reshape(len(a),-1,1440).any(2).sum(1)}
    for prefix,include in [("all",concurrent),("same_expiry",concurrent&aligned),("other_expiry",concurrent&~aligned)]:
        n=include.sum(1)
        fields[prefix+"_minutes"]=n
        fields[prefix+"_opposite"]=np.divide(((a*b<0)&include).sum(1),n,out=np.full(len(a),np.nan),where=n>0)
    return pl.DataFrame(dict(wallet=wallets,**fields)).fill_nan(None)


def scores(df,f):
    q=qualify(f)
    wallets=both(q)
    data=df.filter(C("wallet").is_in(wallets))
    days=data.group_by("wallet", (C("start")//86400).alias("day")).agg(C("pnl").sum(),C("maker_pnl").sum())
    hours=(data.group_by("wallet",(C("start")//3600).alias("hour")).agg(*[C(k).sum() for k in SUMS])
           .with_columns(*[(C(p)-C(s)*C(p).sum().over("wallet")/C(s).sum().over("wallet")).alias("res_"+p)
                          for p,s in [("pnl","shares"),("maker_pnl","maker_shares")]]))
    stats=(hours.group_by("wallet").agg(*[C(k).sum() for k in SUMS],pl.len().alias("hours"),
        *[(100*(C("res_"+p)**2).sum().sqrt()/C(s).sum()*(pl.len()/(pl.len()-1)).sqrt()).alias("se_"+p)
          for p,s in [("pnl","shares"),("maker_pnl","maker_shares")]])
        .with_columns((C("pnl")*100/C("shares")).alias("all_c"),
                      (C("maker_pnl")*100/C("maker_shares")).alias("maker_c"))
        .with_columns((C("all_c")-C("se_pnl")).alias("score_c"),
                      (C("maker_c")-C("se_maker_pnl")).alias("maker_score_c"),
                      C("maker_notional").rank("ordinal",descending=True).alias("size_rank"))
        .join(days.group_by("wallet").agg((C("pnl")>0).sum().alias("positive_days"),C("pnl").min().alias("worst_day")),on="wallet")
        .join(q.group_by("wallet").agg(pl.len().alias("active_series"),(C("pnl")>0).sum().alias("profitable_series"),
             C("series").sort().str.join(" ").alias("series_list")),on="wallet"))
    # Require two-way fills in the SAME contracts to narrow to plausible repeat liquidity providers.
    for family in ("btc5m","btc15m"):
        subset=data.filter((C("series")==family)&(C("maker_shares")>0))
        stats=stats.join(subset.group_by("wallet").agg(
            pl.len().alias(family+"_markets"),
            ((C("up_flow")>0)&(C("down_flow")>0)).sum().alias(family+"_two_way")),on="wallet")
    return (stats.with_columns(((C("active_series")>=3)&(C("maker_shares")>=100000)&
                                (C("btc5m_two_way")>=10)&(C("btc15m_two_way")>=10)).alias("major"))
        .sort("score_c",descending=True).with_row_index("rank",offset=1))


def run(cache):
    data=pl.read_parquet(cache/"contracts_*.parquet")
    assert data.select(pl.struct("series","start").n_unique()).item()==9216
    assert data.group_by("series","start").agg((C("pnl")+C("fees")).sum().abs().alias("gross"))["gross"].max()<.01
    f=family_stats(data)
    seen=f.filter(C("markets")>0)
    w=both(seen)
    series=(seen.filter(C("wallet").is_in(w)).group_by("wallet").agg(
        pl.len().alias("seen_series"),C("maker_notional").sum().alias("notional")))
    overlaps=[]
    for fam in FAMILIES:
        for source,name in [(seen,"any_fill"),(qualify(f),"repeat")]:
            z=source.filter(C("series")==fam)
            overlaps.append(dict(series=fam,criterion=name,addresses=z.height,
                also_btc5m=z.filter(C("wallet").is_in(source.filter(C("series")=="btc5m")["wallet"].to_list())).height,
                also_both_btc=z.filter(C("wallet").is_in(both(source))).height))
    write_rows(ROOT/"overlap.csv",overlaps,list(overlaps[0]))
    scored=scores(data,f)
    exposure=inventories(cache,w,scored.filter(C("major"))["wallet"].to_list())
    series.join(exposure,on="wallet").sort("notional",descending=True).write_csv(ROOT/"btc_overlap.csv",float_precision=5)
    profiles=scored.join(exposure,on="wallet")
    active=profiles["wallet"].to_list()
    aug=pl.read_csv(ROOT.parent/"wallets"/"screen.csv").filter(C("role")=="maker")["wallet"].to_list()
    early=data.filter(C("start")<MID)
    later=data.filter(C("start")>=MID)
    frozen=scores(early,family_stats(early))
    for part,label in [(early,"early"),(later,"later")]:
        agg=(part.filter(C("wallet").is_in(list(set(active+frozen["wallet"].to_list()))))
             .group_by("wallet").agg(*[C(k).sum().alias(label+"_"+k) for k in ("pnl","shares","maker_shares","maker_pnl")])
             .with_columns((C(label+"_pnl")*100/C(label+"_shares")).alias(label+"_c")))
        profiles=profiles.join(agg,on="wallet",how="left")
        if label=="later":
            frozen=frozen.join(agg,on="wallet",how="left").sort("rank")
    frozen.write_csv(ROOT/"frozen.csv",float_precision=6)
    profiles=(profiles.with_columns(C("wallet").is_in(aug).alias("august_screen"))
              .sort("rank").join(frozen.select("wallet",C("rank").alias("early_rank")),on="wallet",how="left")
              .sort("rank"))
    for fam in ("btc5m","btc15m"):
        for period,part in [("first",early),("second",later)]:
            metrics=part.filter(C("series")==fam).group_by("wallet").agg(
                C("maker_pnl").sum().alias(f"{fam}_{period}_passive"),C("pnl").sum().alias(f"{fam}_{period}_all"))
            profiles=profiles.join(metrics,on="wallet",how="left")
    profiles=profiles.with_columns(*[pl.all_horizontal(
        [(C(f"{fam}_{period}_{role}")>0).fill_null(False) for fam in ("btc5m","btc15m")
         for period in ("first","second")]).alias(f"both_halves_{role}") for role in ("passive","all")]).sort("rank")
    profiles.write_csv(ROOT/"ranking.csv",float_precision=6)
    profiles.filter(C("major")).with_row_index("major_rank",offset=1).write_csv(ROOT/"major.csv",float_precision=6)
    f.filter(C("wallet").is_in(active)).sort("wallet","series").write_csv(ROOT/"by_series.csv",float_precision=6)
    (data.filter(C("wallet").is_in(active)).group_by("wallet","series",pl.from_epoch("start").dt.date().alias("day"))
        .agg(*[C(k).sum() for k in SUMS]).sort("wallet","day","series").write_csv(ROOT/"by_day.csv",float_precision=6))
    print("all both",len(w),"repeat",len(active),"major",profiles["major"].sum(),"early",len(frozen))
    print("Aug",len(set(w)&set(aug)),len(set(active)&set(aug)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--rebuild",action="store_true")
    args=p.parse_args()
    if args.rebuild or len(list(args.cache.glob("contracts_*.parquet")))!=12:
        prepare(args.cache)
    run(args.cache)
