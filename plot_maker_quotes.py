"""Draw spread coverage and fill sensitivity from the CSV reports."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from summarize_maker_quotes import OUT,read

rows=list(read('spread_profile'))
def col(k):
    return np.array([float(r[k]) for r in rows])
def money(v):
    return ('−' if v<0 else '+')+f'${abs(v):,.0f}'
x=col('elapsed_s')+15
navy='#132d45'
teal='#087d77'
gold='#aa5305'
muted='#526679'
grid='#dce4e7'
plt.rcParams.update({'text.color':navy,'axes.labelcolor':muted,'font.size':10,
                     'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False})
fig=plt.figure(figsize=(12,6.15),facecolor='white')
fig.text(.055,.911,'Late spreads widened. Queue assumptions changed the result.',fontsize=18,weight='bold')
fig.text(.055,.856,'Polymarket  /  BTC five-minute Up or Down     •     14–21 August 2026 UTC     •     2,115 test rounds',color=muted,fontsize=11)
a=fig.add_axes([.075,.34,.403,.365])
a.set_title('Average spread by time in the round',loc='left',weight='bold',pad=27)
for k,c,l in [('public_c',navy,'All usable books'),('at_fill_c',teal,'At selected fills'),('central_c',gold,'Mid 20–80¢')]:
    a.plot(x,col(k),color=c,lw=2.2,marker='o',ms=4,label=l)
a.set_ylim(.85,3.28)
a.set_yticks([1,1.5,2,2.5,3])
a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}¢'))
a.set_xlim(0,300)
a.set_xticks([])
a.tick_params(length=0)
a.grid(axis='y',color=grid)
a.legend(loc='lower left',bbox_to_anchor=(-.025,1.005),frameon=False,ncol=3,fontsize=9,
         borderaxespad=0,columnspacing=1,handlelength=1.4,handletextpad=.5)
b=fig.add_axes([.075,.183,.403,.115])
b.bar(x,col('usable_fraction')*100,width=24,color='#91b2c6')
b.set_xlim(0,300)
b.set_xticks(np.arange(0,301,60),[f'{i}:00' for i in range(6)])
b.tick_params(length=0)
b.set_yticks([0,100],['0%','100%'])
b.set_xlabel('Elapsed time  /  share of samples with a usable two-sided book',fontsize=9,labelpad=6)
b.text(x[-1],23,'12%',ha='center',weight='bold')
c=fig.add_axes([.661,.24,.288,.443])
fig.text(.559,.767,'Simulated settlement P&L',weight='bold',fontsize=12)
fig.text(.559,.721,'50 ms order delay   •   5 shares per order   •   no rebates',fontsize=9,color=muted)
stats={(r['strategy'],r['fill_rule']):float(r['pnl']) for r in read('summary') if r['delay_ms']=='50'}
for idx,(s,label,color) in enumerate([('depth2','Fixed 2¢ + depth',navy),('improve','Maker curve + skew + improvement',teal)]):
    for j,rule in enumerate(['strict','queue','touch']):
        v=stats[s,rule]
        y=2-j+.17-idx*.34
        c.barh(y,v,height=.28,color=color,label=label if j==0 else None)
        c.text(v+np.sign(v)*350,y,money(v),va='center',ha='left' if v>0 else 'right',fontsize=9,color=color,weight='bold')
c.set_xlim(-19000,16000)
c.set_xticks([])
c.axvline(0,color=muted,lw=.8)
c.set_yticks([2,1,0],['Trade through\nonly','Displayed\nqueue','First in line\n(optimistic)'])
c.tick_params(length=0,pad=6)
c.legend(loc='upper left',bbox_to_anchor=(-.38,-.04),frameon=False,fontsize=9,handlelength=1.4,ncol=2,columnspacing=1)
fig.text(.055,.039,'Source   PMData archive. The spread at selected fills is the public spread just before execution. Individual resting quotes are anonymous.',fontsize=9,color=muted)
fig.savefig(OUT/'maker_quotes.png',dpi=155)
