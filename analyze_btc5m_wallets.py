"""Historical BTC5m wallet screen using PMData's CTF V2 records and Up book.

Run with --cache pointing to backtest_btc5m.py's PMData directory. No trading.
"""
import argparse
from pathlib import Path
import subprocess
import numpy as np
import polars as pl

from backtest_btc5m import load_books, DATA_URL, SECOND
from analyze_btc5m_transitions import write_rows

EXCHANGE = "0xe111180000d2663c0091e4f400237545b87b996b"
OUT = Path("output/btc5m/wallets")
DAYS = [f"2026-08-{d}" for d in range(14,22)]
STEP = 10000
C = pl.col
KEY = ["start", "outcome", "side", "price_key", "qty_key"]
START = C("market_slug").str.split_exact("-", 3).struct.field("field_3").cast(pl.Int64).alias("start")
STATS = ["fill_c", "spread_c", "immediate_c", "m1_c", "m5_c", "settle_c", "delayed_c", "excess_c"]


def source(cache, stream, day):
    name = f"{stream}/date={day}/part-0.parquet"
    path = cache/name
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", DATA_URL+name, "-o", str(tmp)], check=True)
        tmp.replace(path)
    return path


def keyed(df):
    return df.with_columns((C("price")*10000).round().cast(pl.Int32).alias("price_key"),
                           (C("size")*1e6).round().cast(pl.Int64).alias("qty_key"))


def match(cache, day, audit):
    logs = pl.read_parquet(source(cache, "onchain_fills", day))
    if logs.select(pl.struct("transactionHash", "_log_index").n_unique()).item() != logs.height:
        raise ValueError("Duplicate log")
    # The exchange-facing summary names the actual aggressor in its maker field.
    agg = keyed(logs.filter(C("taker")==EXCHANGE).select(
        START, C("transactionHash").alias("tx"), C("maker").alias("aggressor"),
        C("timestamp").cast(pl.Int64).alias("block"), C("outcome").str.to_lowercase(),
        C("maker_side").alias("side"), "price", C("token_amount").alias("size")))
    if agg["tx"].n_unique()!=agg.height:
        raise ValueError("Expected one exchange summary per transaction")
    legs = logs.filter(C("taker")!=EXCHANGE).select(
        C("transactionHash").alias("tx"), C("maker").alias("wallet"), C("taker").alias("aggressor"),
        C("token_amount").alias("qty"),
        pl.when(C("outcome")=="Yes").then(C("price")).otherwise(1-C("price")).alias("fill"),
        pl.when((C("outcome")=="Yes")==(C("maker_side")=="BUY")).then(1).otherwise(-1).alias("sign"))
    check = legs.group_by("tx","aggressor").agg(C("qty").sum()).join(agg.select("tx","aggressor","size"),
                                                                  on=["tx","aggressor"])
    if check.height != agg.height or (check["qty"]-check["size"]).abs().max() > 1e-5:
        raise ValueError("Unreconciled fills")
    tape = keyed(pl.read_parquet(source(cache, "trades", day)).select(
        START, C("timestamp").cast(pl.Int64).alias("time"), "outcome", "side", "price", "size"
    ).filter((C("time")>=C("start")*SECOND) & (C("time")<(C("start")+300)*SECOND) & (C("size")>0)))
    # Archive tape lacks tx hash. Require a unique match in BOTH directions.
    pairs = (tape.with_row_index("print").select(*KEY,"print","time")
             .join(agg, on=KEY)
             .filter((C("block")-C("time")).is_between(0, 5*SECOND))
             .filter((pl.len().over("print")==1)&(pl.len().over("tx")==1))
             .with_columns(pl.when(C("outcome")=="yes").then(C("price")).otherwise(1-C("price")).alias("fill"),
                           pl.when((C("outcome")=="yes")==(C("side")=="BUY")).then(1).otherwise(-1).alias("sign"))
             .select("start","tx","aggressor","time","block","size","fill","sign"))
    audit.update(tape=tape.height, matched=pairs.height, median_block_lag_s=(pairs["block"]-pairs["time"]).median()/SECOND)
    return pairs, legs


def attach_quotes(cache, day, pairs):
    if not (cache/f"btc5m-bbo-10ms-v1-{day}.parquet").exists():
        source(cache, "l2", day)
    book = load_books(cache,day,STEP).filter(C("clock")=="exchange")
    # Use one global ordered clock, verifying membership to prevent crossing a market boundary.
    book = book.filter(C("bucket").is_between(C("start")*100,(C("start")+300)*100-1)).sort("bucket")
    clock, start, bid, ask = (book[k].to_numpy() for k in ("bucket","start","bid","ask"))
    time = pairs["time"].to_numpy()
    block = pairs["block"].to_numpy()

    def quote(t):
        b = t//STEP
        i = np.searchsorted(clock,b,side="right")-1
        good = ((i>=0)&(start[i]==pairs["start"].to_numpy())&(b-clock[i]<=100)
                &(bid[i]>0)&(ask[i]<1)&(bid[i]<ask[i]))
        return (np.where(good,(bid[i]+ask[i])/2,np.nan), np.where(good,ask[i]-bid[i],np.nan))

    mid, spread = quote(time-1)
    # Post-identification scenario uses block time + 1s and measures the subsequent five seconds.
    enriched = pairs.with_columns(
        pl.Series("mid",mid), pl.Series("spread_c",spread*100),
        pl.Series("m1",quote(time+SECOND)[0]), pl.Series("m5",quote(time+5*SECOND)[0]),
        pl.Series("post",quote(block+6*SECOND)[0]-quote(block+SECOND)[0]),
        pl.Series("prior",quote(time-SECOND)[0]))
    return enriched.filter(pl.all_horizontal(C(k).is_finite() for k in ["mid","m1","m5","prior","post"]))


def stats(fills, role, day):
    # Compare fills with peers on that day in similar observable conditions.
    f = fills.filter((C("qty")>0)&C("fill").is_between(0,1)).with_columns(
        (C("fill")*100).alias("fill_c"), (100*C("sign")*(C("mid")-C("fill"))).alias("immediate_c"),
        (100*C("sign")*(C("m1")-C("fill"))).alias("m1_c"),
        (100*C("sign")*(C("m5")-C("fill"))).alias("m5_c"),
        (100*C("sign")*(C("y")-C("fill"))).alias("settle_c"),
        (100*C("sign")*C("post")).alias("delayed_c"),
        ((C("time")//SECOND-C("start"))//60).alias("minute"),
        (C("mid")*10).floor().alias("odds"),
        C("spread_c").round().clip(1,3).alias("width"),
        ((C("qty")>=10).cast(pl.Int8)+(C("qty")>=50).cast(pl.Int8)).alias("size_bin"),
        ((C("mid")-C("prior"))*100).round().clip(-1,1).alias("momentum"))
    keys=["minute","odds","width","size_bin","momentum","sign"]
    # Peer means exclude the wallet itself. Shrink sparse cells toward the broader group.
    broad = ["minute","odds","sign"]
    def other(keys):
        total, own = C("m5_c").sum().over(keys), C("m5_c").sum().over([*keys,"wallet"])
        return total-own, pl.len().over(keys)-pl.len().over([*keys,"wallet"])
    total,n = other(keys)
    pooled,count = other(broad)
    peer = (total+25*pooled/count.clip(1,None))/(n+25)
    f = f.with_columns((C("m5_c")-peer).alias("excess_c"))
    return (f.group_by("wallet","start").agg(
        pl.len().alias("fills"), C("qty").sum().alias("shares"),
        *[((C(k)*C("qty")).sum()/C("qty").sum()).alias(k) for k in STATS])
        .with_columns(pl.lit(role).alias("role"), pl.lit(day).alias("day")))


def run_day(cache, day, outcomes):
    audit = {"day":day}
    pairs, legs = match(cache,day,audit)
    fills = attach_quotes(cache,day,pairs).join(outcomes,on="start")
    tx = fills.drop("sign","size","fill").join(legs,on=["tx","aggressor"])
    if tx.join(fills.select("tx",C("sign").alias("other")),on="tx").filter(C("sign")!=-C("other")).height:
        raise ValueError("Inconsistent leg direction")
    clean = tx.filter(C("wallet")==C("aggressor")).select("tx").unique()
    makers = tx.join(clean,on="tx",how="anti")
    takers = fills.join(clean,on="tx",how="anti").rename({"aggressor":"wallet","size":"qty"})
    audit.update(usable=takers.height, markets=takers["start"].n_unique(), maker_legs=makers.height)
    print(audit, flush=True)
    return pl.concat([stats(takers,"taker",day), stats(makers,"maker",day)]), audit


def profile(frame, prefix):
    metrics = [pl.len().alias("markets"), C("day").n_unique().alias("days"),
               C("fills").sum(), C("shares").sum(), C("excess_c").std().alias("sd"),
               *[C(k).mean() for k in STATS],
               ((C("shares")*C("m5_c")).sum()/C("shares").sum()).alias("volume_m5_c")]
    return frame.group_by("role","wallet").agg([m.name.prefix(prefix) for m in metrics])


def evaluate(frame):
    from scipy.stats import t
    train, test = frame.filter(C("day")<DAYS[4]),frame.filter(C("day")>=DAYS[4])
    pool = (profile(train,"train_")
            .filter((C("train_markets")>=80)&(C("train_days")>=3))
            .with_columns((C("train_excess_c")*C("train_markets")/(C("train_markets")+50)).alias("score_c"))
            .sort(["role","score_c","wallet"],descending=[False,True,False])
            .with_columns(C("score_c").rank("ordinal",descending=True).over("role").alias("rank"))
            .with_columns(pl.when(C("rank")<=(pl.len().over("role")/5).ceil()).then(pl.lit("screen"))
                          .otherwise(pl.lit("other")).alias("group")))
    keys=["role","wallet"]
    profiles = pool.join(profile(test,"test_"),on=keys,how="left").sort(["role","rank"])
    profiles.write_csv(OUT/"wallets.csv",float_precision=6)
    profiles.filter(C("group")=="screen").write_csv(OUT/"screen.csv",float_precision=6)
    scored = test.join(pool.select(*keys,"group"),on=keys)
    # This shortlist uses both periods. It must not be evaluated on the same data.
    daily = (scored.group_by(*keys,"day").agg(C("excess_c").mean())
             .group_by(keys).agg((C("excess_c")>0).sum().alias("positive_test_days")))
    shortlist = (profiles.join(daily,on=keys)
                 .filter((C("group")=="screen") & (C("test_markets")>=80)
                         & (C("positive_test_days")>=3) & (C("test_excess_c")>0)
                         & (C("test_m5_c")>0) & (C("test_volume_m5_c")>0))
                 .sort(["role","rank"]))
    shortlist.write_csv(OUT/"research_only.csv",float_precision=6)
    # Try explicitly ranking by price change after the hypothetical address reveal.
    delay_pool = (pool.with_columns((C("train_delayed_c")*C("train_markets")/
                                    (C("train_markets")+50)).alias("late_score"))
                  .sort(["role","late_score","wallet"],descending=[False,True,False])
                  .with_columns(pl.when(C("late_score").rank("ordinal",descending=True).over("role")
                                        <=(pl.len().over("role")/5).ceil()).then(pl.lit("screen"))
                                .otherwise(pl.lit("other")).alias("group")))
    delay_test = test.join(delay_pool.select(*keys,"group"),on=keys)
    (delay_pool.select(*keys,"train_markets","train_days","train_delayed_c","late_score","group")
     .join(profile(test,"test_").select(*keys,"test_markets","test_days","test_delayed_c"),
           on=keys,how="left").sort(["role","late_score"],descending=[False,True])
     .write_csv(OUT/"delayed_ranking.csv",float_precision=6))
    (delay_test.group_by("role","day","group").agg(C("wallet").n_unique().alias("wallets"),
        C("delayed_c").mean(), ((C("shares")*C("delayed_c")).sum()/C("shares").sum()).alias("volume_delay_c"))
     .sort("role","day","group").write_csv(OUT/"delayed_daily.csv",float_precision=6))
    metrics=[C("wallet").n_unique().alias("wallets"),pl.len().alias("wallet_markets"),
             C("start").n_unique().alias("markets"),C("fills").sum(),C("shares").sum(),
             *[C(k).mean() for k in STATS],
             ((C("m5_c")*C("shares")).sum()/C("shares").sum()).alias("volume_m5_c")]
    for groups, filename in [(["role","group"],"holdout"), (["role","day","group"],"daily")]:
        summary=scored.group_by(groups).agg(metrics).sort(groups)
        summary.write_csv(OUT/f"{filename}.csv",float_precision=6)
    diffs=[]
    for ranking, sample in [("excess_c",scored),("delayed_c",delay_test)]:
        for role in ("maker","taker"):
            part=sample.filter(C("role")==role)
            _,hour=np.unique(part["start"].to_numpy()//3600,return_inverse=True)
            n=hour.max()+1
            flag=part["group"].to_numpy()=="screen"
            for k in STATS:
                values=part[k].to_numpy()
                def estimate(mask):
                    mean=values[mask].mean()
                    return mean,np.bincount(hour[mask],weights=values[mask]-mean,minlength=n)/mask.sum()
                a,u=estimate(flag)
                b,v=estimate(~flag)
                half=t.ppf(.975,n-1)*np.linalg.norm(u-v)*np.sqrt(n/(n-1))
                diffs.append(dict(ranking=ranking,role=role,metric=k,screen=a,other=b,diff=a-b,lo=a-b-half,hi=a-b+half))
    write_rows(OUT/"contrasts.csv",diffs,list(diffs[0]))
    print(profiles.group_by("role","group").len())


def main(cache, rebuild):
    OUT.mkdir(parents=True,exist_ok=True)
    outcomes=(pl.read_csv("output/btc5m/transitions/markets.csv")
              .filter(C("winner").is_in(["Up","Down"]))
              .select("start",(C("winner")=="Up").cast(pl.Int8).alias("y")))
    frames, audits=[],[]
    for day in DAYS:
        path=cache/f"wallet-v1-{day}.parquet"
        if rebuild or not path.exists() or not path.with_suffix(".csv").exists():
            data,audit=run_day(cache,day,outcomes)
            data.write_parquet(path)
            write_rows(path.with_suffix(".csv"),[audit],list(audit))
        frames.append(pl.read_parquet(path))
        audits.append(pl.read_csv(path.with_suffix(".csv")))
    pl.concat(audits).write_csv(OUT/"coverage.csv")
    evaluate(pl.concat(frames))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--rebuild",action="store_true")
    args=parser.parse_args()
    main(args.cache,args.rebuild)
