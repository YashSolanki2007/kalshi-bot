"""Minute-by-minute persistence in observed BTC spot prices."""
from summarize_vol_carry import read, OUT
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rows=[r for r in read('persistence') if r['signal']=='exact' and r['percentile']=='80'
      and r['source']=='binance' and r['minute']!='0']
navy='#122e49'; teal='#037b70'; grey='#526679'; grid='#dce6ea'
plt.rcParams.update({'text.color':navy,'font.size':10,'xtick.color':grey,'ytick.color':grey,
    'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.left':False})
fig=plt.figure(figsize=(10,4.6),facecolor='white')
fig.text(.055,.89,'BTC volatility stayed elevated throughout the next round',weight='bold',fontsize=17)
fig.text(.055,.817,'Binance BTC/USDT   /   Aug 14 – Dec 14, 2026 UTC   /   7,620 high-volatility rounds among 35,134 eligible pairs',color=grey,fontsize=10)
a=fig.add_axes([.075,.22,.855,.49])
x=np.arange(5)
for offset,key,color in [(-.18,'after_high',teal),(.18,'base','#b2c4d3')]:
    y=np.array([float(r[key]) for r in rows])*100
    a.bar(x+offset,y,width=.33,color=color,label='After a high-volatility round' if offset<0 else 'All rounds')
    for j,val in enumerate(y):
        a.text(j+offset,val+2,f'{val:.1f}%',weight='bold',ha='center',color=teal if offset<0 else grey)
a.set_ylim(0,77); a.set_yticks([]);a.set_xticks(x,[f'Minute {i+1}' for i in x])
a.tick_params(length=0,pad=6)
a.legend(loc='lower right',bbox_to_anchor=(1,1.0),ncol=2,handlelength=1.4,frameon=False,fontsize=9)
fig.text(.055,.735,'Chance the minute is high volatility',weight='bold',fontsize=11)
fig.text(.055,.075,'Each minute is compared with the 80th percentile for that minute of the round over the preceding 24 hours.',color=grey)
fig.savefig(OUT/'persistence.png',dpi=160)
