"""Draw session activity of the August 14–17 maker cohort, sorted by later activity."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

root=Path("output/btc5m/wallets/persistence")
data=np.load(root/"sessions.npz")
with (root/"screen_activity.csv").open() as f:
    wallet_rows={x["wallet"]:x for x in csv.DictReader(f)}
x=data["activity"][:,1152:].astype(int)
assert all(int(wallet_rows[w]["later_markets"])==n for w,n in zip(data["wallets"],x.sum(axis=1)))
order=np.argsort(-x.sum(axis=1))
x=x[order]
x[:,~data["observed"][1152:]]=2
ink, muted, pale, teal, missing="#122D43","#48647A","#EFF3F6","#057B75","#F3C989"
fig=plt.figure(figsize=(12,6.6),facecolor="white")
fig.text(.063,.913,"How often did the same 99 makers return?",fontsize=22,weight="bold",color=ink)
fig.text(.063,.857,"Each row is one address selected on August 14–17. Each column is one five-minute Bitcoin market.",color=muted,fontsize=12)
ax=fig.add_axes([.065,.165,.90,.595])
ax.imshow(x,cmap=ListedColormap([pale,teal,missing]),aspect="auto",interpolation="nearest")
for i in (288,576,864):
    ax.axvline(i-.5,color="white",lw=2)
for j in range(4):
    ax.text((j+.5)/4,1.04,"Aug "+str(18+j),ha='center',transform=ax.transAxes,color=ink,weight="bold",fontsize=12)
ax.set_yticks([0,24,49,74,98],labels=["1","25","50","75","99"])
ax.tick_params(length=0,pad=9,colors=muted)
ax.set_xticks([])
ax.spines[:].set_visible(False)
ax.legend(handles=[Patch(facecolor=c,label=l)for c,l in [(teal,"Maker fill"),(pale,"No maker fill observed"),(missing,"Missing market data")]],
          loc="upper left",bbox_to_anchor=(-.009,-.018),frameon=False,ncol=3,fontsize=11,labelcolor=ink)
fig.text(.064,.038,"Sorted by number of markets with fills. Times are UTC. Source  ·  PMData on-chain fills, August 2026.",color=muted,fontsize=10)
fig.savefig(root/"activity.png",dpi=150)
