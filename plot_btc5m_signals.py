"""Plot directional contrasts for the current Polymarket BTC five-minute rules."""
from analyze_btc5m_signals import DEST, read
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

lookup = {(r["signal"], r["bucket"]):r for r in read(DEST / "conditional.csv") if r["period"]=="all"}
groups = [
    ("Previous five-minute move", "move_bp", ["0-2", "2-5", "5-10", "10-20", "20+"],
     ["< 0.02%", "0.02–0.05%", "0.05–0.10%", "0.10–0.20%", "≥ 0.20%"]),
    ("Consecutive results", "at_least", ["2+", "3+", "4+", "5+"],
     ["At least two", "At least three", "At least four", "At least five"]),
    ("BTC before the close", None, ["ret10", "ret20", "ret30", "gap"],
     ["Last 10 seconds", "Last 20 seconds", "Last 30 seconds", "Spot vs. 60s average"])
]
ink, muted, teal, amber = "#142B44", "#4D647A", "#007C75", "#AD4A20"
fig = plt.figure(figsize=(10,8.6), facecolor="white")
fig.text(.044,.949,"Which signals predict the next Up result?",weight="bold",fontsize=20,color=ink)
fig.text(.045,.911,"Change in next-market Up probability after a positive vs. negative signal, in percentage points",fontsize=11,color=muted)
ax=fig.add_axes([.315,.121,.546,.744])
ax.set(xlim=(-9,19),ylim=(-.75,17.75))
ax.set_yticks([])
ax.spines[:].set_visible(False)
ax.set_xticks([-5,0,5,10,15])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p: f"{x:+.0f}" if x else "0"))
ax.tick_params(axis="x",length=0,colors=muted,pad=7)
ax.grid(axis="x",color="#E5EBF1",lw=.85)
ax.axvline(0,color=ink,lw=1.15,alpha=.75)
tr=ax.get_yaxis_transform()
y=17
for title,signal,buckets,labels in groups:
    ax.text(-.494,y,title,transform=tr,color=ink,weight="bold",fontsize=11,va="center")
    if y==17:
        ax.text(1.125,y,"Difference",transform=tr,ha="right",color=ink,weight="bold",fontsize=10,va="center")
    y-=1
    for key,label in zip(buckets,labels):
        r=lookup[signal,key] if signal else lookup[f"binance_{key}_lag0","any"]
        d,lo,hi=[float(r[k])*100 for k in ["diff","lo","hi"]]
        color = teal if lo>0 else amber if hi<0 else muted
        ax.text(-.465,y,label,transform=tr,fontsize=10.6,va="center",color=ink)
        ax.plot([lo,hi],[y,y],color=color,lw=2,alpha=.75,solid_capstyle="round")
        ax.scatter(d,y,s=58,color=color,edgecolors="white",linewidths=1,zorder=4)
        ax.text(1.125,y,f"{d:+.2f}",ha="right",va="center",transform=tr,fontsize=11,color=color,weight="bold")
        y-=1
    y-=.5
fig.text(.045,.049,"Lines show 95% confidence intervals clustered by UTC day. Streak thresholds overlap. Flat signals are excluded.",fontsize=9.4,color=muted)
fig.text(.045,.023,"Aug 14 – Dec 14, 2026 UTC   •   Polymarket outcomes and settlement prices   •   Binance BTC/USDT one-second closes",fontsize=9.4,color=muted)
fig.savefig(DEST / "signals.png",dpi=150)
