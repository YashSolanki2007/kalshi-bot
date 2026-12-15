"""Do previous move size, run length and pre-close BTC returns predict Up?

Run from the project root with NumPy and SciPy. Inputs are frozen CSV files.
Rates are fractions. Price changes are in basis points. All dates are UTC.
"""
import csv
import numpy as np
from scipy.stats import t, chi2
from analyze_btc5m_transitions import OUT, STEP, epoch, iso, write_rows

DEST = OUT / "signals"
SPLIT = epoch("2026-11-01")
CUTS = [2, 5, 10, 20]
BANDS = ["0-2", "2-5", "5-10", "10-20", "20+"]
WINDOWS = ["ret10", "ret20", "ret30", "gap"]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def features():
    rows = [r for r in read(OUT / "markets.csv") if r["feed"] == "btc-usd-twap-60s-streams"]
    times = [int(r["start"]) for r in rows]
    assert times == sorted(set(times)) and all(r["winner"] in ("Up", "Down") for r in rows)
    data = []
    run, observed = 0, 1
    for a, b in zip(rows, rows[1:]):
        start = int(b["start"])
        # At a break the true length of the first run is unknown. Wait for a flip.
        if start - int(a["start"]) != STEP:
            run, observed = 0, 1
            continue
        move = np.nan
        if a["price_to_beat"] and a["final_price"]:
            move = (float(a["final_price"])/float(a["price_to_beat"])-1)*10000
            assert (move >= 0) == (a["winner"] == "Up")
        data.append(dict(start=start, prev=int(a["winner"]=="Up"), y=int(b["winner"]=="Up"),
                         move=move, run=run, observed=observed))
        observed = observed + 1 if a["winner"] == b["winner"] else 1
        if a["winner"] != b["winner"]:
            run = 1
        elif run:
            run += 1
    inputs = {k: np.array([r[k] for r in data]) for k in data[0]}
    for name in ("binance", "chainlink", "opening_books"):
        path = DEST / f"{name}.csv"
        if not path.exists() and name == "opening_books":
            continue
        rows = read(path)
        by_time = {int(r["start"]): r for r in rows}
        assert len(by_time) == len(rows)
        for key in rows[0]:
            if key != "start":
                inputs[name+"_"+key] = np.array([float(by_time.get(s, {}).get(key, np.nan))
                                                  for s in inputs["start"]])
    return inputs


def cluster(y, days):
    # A daily sum of each observation's contribution to the estimated mean.
    p = y.mean()
    return p, np.bincount(days, weights=y-p, minlength=123)/len(y)


def ci(value, scores, n):
    se = np.linalg.norm(scores)*np.sqrt(n/(n-1))
    half = t.ppf(.975, n-1)*se
    return value-half, value+half, 2*t.sf(abs(value/se), n-1)


def analyze():
    x = features()
    start, y, prev, run, move = [x[k] for k in ("start", "y", "prev", "run", "move")]
    days = (start - epoch("2026-08-14"))//86400
    assert days.min() == 0 and days.max() == 122
    early, late = start < SPLIT, start >= SPLIT
    all_rows = start > 0
    periods = {"all": all_rows, "early": early, "late": late}
    buckets = np.digitize(abs(move), CUTS)
    sizes = [(label, np.isfinite(move) & (buckets == i)) for i, label in enumerate(BANDS)]
    runs = [(str(i), run == i) for i in range(1,6)] + [("6+", run >= 6)]
    at_least = [(str(i)+"+", x["observed"] >= i) for i in range(1,7)]
    out, tests, models, quotes, targets = [], [], [], [], []

    def compare(period, signal, label, mask, feature):
        positive = mask & (feature > 0)
        negative = mask & (feature < 0)
        flat = mask & (feature == 0)
        valid = positive | negative
        n = len(np.unique(days[valid]))
        p, ps = cluster(y[positive], days[positive])
        q, qs = cluster(y[negative], days[negative])
        lo, hi, pv = ci(p-q, ps-qs, n)
        out.append(dict(period=period, signal=signal, bucket=label,
                        n_positive=positive.sum(), up_positive=y[positive].sum(), p_up_positive=p,
                        n_negative=negative.sum(), up_negative=y[negative].sum(), p_up_negative=q,
                        n_flat=flat.sum(), up_flat=y[flat].sum(), diff=p-q, lo=lo, hi=hi, p_value=pv,
                        continuation=(positive[valid]==y[valid]).mean()))

    def joint(period, name, bands, sample):
        # Test equal conditional probabilities across bins within each previous direction.
        delta, score = [], []
        for side in (0,1):
            stats = []
            for _, mask in bands:
                use = sample & mask & (prev == side)
                stats.append(cluster(y[use], days[use]))
            for p, s in stats[1:]:
                delta.append(p-stats[0][0])
                score.append(s-stats[0][1])
        n = len(np.unique(days[sample]))
        cov = np.einsum("ij,kj->ik", score, score) * n/(n-1)
        wald = np.dot(delta, np.linalg.solve(cov, delta))
        tests.append(dict(period=period, signal=name, chi_square=wald, df=len(delta),
                          p_value=chi2.sf(wald, len(delta))))

    for period, sample in periods.items():
        for name, groups in [("move_bp", sizes), ("exact_run", runs), ("at_least", at_least)]:
            for label, mask in groups:
                compare(period, name, label, sample & mask, 2*prev-1)
            if name != "at_least":
                joint(period, name, groups, sample)
        for delay in (0, 2):
            for f in WINDOWS:
                key = f"binance_{f}_lag{delay}"
                v = x[key]
                assert np.isfinite(v).all()
                compare(period, key, "any", sample, v)
                if delay == 0:
                    for label, mask in [("<1", abs(v)<1), ("1-3", (abs(v)>=1)&(abs(v)<3)),
                                        ("3+", abs(v)>=3)]:
                        compare(period, key, label, sample & mask, v)

    for f in WINDOWS:
        v = x[f"binance_{f}_lag0"]
        for month in range(8,13):
            low = epoch(f"2026-{month:02d}-01")
            high = epoch(f"2026-{month+1:02d}-01") if month<12 else epoch("2026-12-15")
            compare(f"2026-{month:02d}", f"binance_{f}_lag0", "any", (start>=low)&(start<high), v)
        if f != "gap":
            oracle = x[f"chainlink_{f}_lag0"]
            compare("oracle", "chainlink_"+f, "any", np.isfinite(oracle), oracle)
            compare("oracle", "binance_"+f, "any", np.isfinite(oracle), v)
        if "opening_books_bid" in x:
            bid, ask = x["opening_books_bid"], x["opening_books_ask"]
            for label, side in (("up", v>0), ("down", v<0)):
                m = np.isfinite(bid) & side
                mid = (bid[m]+ask[m])/2
                quotes.append(dict(signal=f, direction=label, n=m.sum(), bid=bid[m].mean(),
                                   ask=ask[m].mean(), midpoint=mid.mean(), realized=y[m].mean()))

    def fit(group, valid):
        p = np.full(len(y), np.nan)
        for value in np.unique(group[valid]):
            mask = valid & (group == value)
            p[mask] = y[early & mask].mean()
        return p

    def evaluate(name, group, valid, baseline, baseline_name):
        idx = late & valid
        base = fit(baseline, valid)[idx]
        pred = fit(group, valid)[idx]
        assert np.all(np.isfinite(pred+base))
        loss = (pred-y[idx])**2
        delta = (base-y[idx])**2-loss
        improvement, s = cluster(delta, days[idx])
        lo, hi, pv = ci(improvement, s, len(np.unique(days[idx])))
        models.append(dict(model=name, reference=baseline_name, late_n=len(pred), brier=loss.mean(),
                           reference_brier=((base-y[idx])**2).mean(), improvement=improvement,
                           lo=lo, hi=hi, p_value=pv))

    constant = np.zeros_like(prev)
    evaluate("previous_direction", prev, all_rows, constant, "constant")
    evaluate("move_bp", prev*10+buckets, np.isfinite(move), prev, "previous_direction")
    evaluate("exact_run", prev*10+np.minimum(run,6), run>0, prev, "previous_direction")
    evaluate("run_2plus", prev*2+(run>=2), run>0, prev, "previous_direction")
    for f in WINDOWS:
        v = x[f"binance_{f}_lag0"]
        evaluate(f, np.sign(v), all_rows, constant, "constant")
        bands = np.sign(v)*(1+np.digitize(abs(v), [1,3]))
        evaluate(f+"_size", bands, all_rows, np.sign(v), f)
    # Exploratory comparisons. Use the same nonmissing rows for each pair of forecasts.
    gap = np.sign(x["binance_gap_lag0"])
    evaluate("gap", gap, all_rows, np.sign(x["binance_ret30_lag0"]), "ret30")
    # Change the target only, keeping the pre-boundary predictor unchanged.
    # Future prices are used here only to measure the subsequent exchange return.
    spot = {int(r["start"]): float(r["last_close"]) for r in read(DEST/"binance.csv")}
    spot_change = np.array([spot[t+STEP]-spot[t] for t in start])
    for period, sample in periods.items():
        for signal in ("ret30", "gap"):
            v = x[f"binance_{signal}_lag0"]
            for side in (1, -1):
                mask = sample & (np.sign(v) == side)
                targets.append(dict(period=period, signal=signal, side=side, n=mask.sum(),
                                    polymarket_up=y[mask].mean(), spot_up=(spot_change[mask]>0).mean(),
                                    spot_flat=(spot_change[mask]==0).mean()))
    for signal in ("ret30", "gap"):
        direction = np.sign(x[f"binance_{signal}_lag0"])
        # No neutral gap in the later period, and too few early ties for subgroups.
        valid = (run > 0) & (direction != 0)
        evaluate(signal+"_prev", 2*direction+prev, valid, direction, signal)
        evaluate(signal+"_prev_run", 4*direction+2*prev+(run>=2), valid, direction, signal)
        evaluate(signal+"_prev_run", 4*direction+2*prev+(run>=2), valid,
                 2*direction+prev, signal+"_prev")
    for filename, rows in [("conditional", out), ("joint_tests", tests), ("forecast", models),
                           ("quotes", quotes), ("targets", targets)]:
        if rows:
            write_rows(DEST / f"{filename}.csv", rows, list(rows[0]))


if __name__ == "__main__":
    analyze()
