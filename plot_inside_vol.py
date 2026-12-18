"""Plot room to quote and profitability, using the same round groups."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from summarize_inside_vol import OUT, read

navy='#18334b'; teal='#087c6d'; coral='#b24426'; grey='#4b6175'
plt.rcParams.update({'text.color':navy,'font.size':10,'xtick.color':grey,'ytick.color':grey,
    'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.left':False})
def sample(ms):
    return [r for r in read('round_summary') if r['period']=='all' and r['signal']=='realized_5m' and int(r['min_rest_ms'])==ms]
x=np.arange(5)
labels=['≤1.82','1.82–3.06','3.06–4.62','4.62–8.82','>8.82']
fig=plt.figure(figsize=(12,5.3),facecolor='white')
fig.text(.045,.906,'Quiet BTC rounds still filled orders, but those fills lost the most',weight='bold',fontsize=17)
fig.text(.045,.84,'August 12–21, 2026 UTC   /   2,825 rounds, 565 per group   /   Inside-spread quotes with 50 ms order delay',color=grey,fontsize=11)
a,b=[fig.add_axes([left,.218,.404,.46]) for left in (.057,.56)]
fig.text(.045,.736,'Room to improve at least one price',weight='bold',fontsize=12)
fig.text(.535,.736,'Settlement P&L per share',weight='bold',fontsize=12)
v=np.array([float(r['room_pct']) for r in sample(0)])
a.bar(x,v,width=.65,color=['#adcbd0','#80b7ba','#52a19f','#248b81',teal])
for i,y in enumerate(v):
    a.text(i,y+.09,f'{y:.2f}%',ha='center',weight='bold')
a.set_ylim(0,4.8);a.set_yticks([])
a.axhline(0,color=grey,lw=.8)
b.axhline(0,color=grey,lw=.7)
for k,(ms,col,label) in enumerate([(0,navy,'Immediate fill eligibility'),(100,coral,'100 ms minimum age')]):
    v=np.array([float(r['cents_per_share']) for r in sample(ms)])
    b.bar(x+(k-.5)*.39,v,width=.36,color=col,label=label)
    for i,y in enumerate(v):
        above=y>=0 or (i==0 and k==0)
        b.text(i+(k-.5)*.39,.06 if i==0 and k==0 else y+(.055 if above else -.06),f'{y:+.2f}¢'.replace('-','−'),ha='center',
              va='bottom' if above else 'top',weight='bold',fontsize=8,color=col)
b.set_ylim(-1.46,1.7);b.set_yticks([])
b.legend(loc='lower right',frameon=False,fontsize=9,ncol=1,borderaxespad=.25)
for ax in [a,b]:
    ax.set_xticks(x,labels)
    ax.tick_params(length=0,pad=7)
    ax.set_xlabel('Five-minute BTC realized volatility (basis points)',labelpad=10,color=grey)
fig.text(.045,.045,'Groups use the completed round. The price-improvement rate counts valid two-sided checks. The replay excludes fees, rebates and market impact.',color=grey,fontsize=9)
fig.savefig(OUT/'results.png',dpi=165)
