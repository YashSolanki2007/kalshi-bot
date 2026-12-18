"""Chart the test results using only the report CSVs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from summarize_cancellation import read, OUT

navy='#19344b'; teal='#067e71'; red='#ba5433'; muted='#4c6476'; grey='#e1e9eb'
plt.rcParams.update({'text.color':navy,'font.size':10,'xtick.color':muted,'ytick.color':muted,
    'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.left':False})
fig=plt.figure(figsize=(12,5.5),facecolor='white')
fig.text(.045,.898,'Predicting fill quality reduced losses more than predicting price moves',fontsize=16,weight='bold')
fig.text(.045,.838,'BTC five-minute Up/Down     /     826 rounds     /     August 19–21, 2026 UTC     /     50 ms order delay and displayed queue',color=muted)
fig.text(.045,.731,'BTC volatility persisted',fontsize=12,weight='bold')
fig.text(.045,.676,'Next 30 seconds, in basis points',color=muted)
a=fig.add_axes([.063,.23,.265,.38])
z=np.array([float(r['next_rv_bp']) for r in read('clustering')])
a.bar(np.arange(5),z,color=['#b9d6d2','#93c1bc','#60a8a2','#3e918c',teal],width=.72)
for i,v in enumerate(z): a.text(i,v+.13,f'{v:.2f}',ha='center',weight='bold')
a.set_xticks(range(5),['Quiet','2','3','4','Active'])
a.set_yticks([]); a.set_ylim(0,4.85); a.tick_params(length=0,pad=7)
fig.text(.065,.124,'Prior 30-second volatility band',fontsize=10,color=muted)
fig.text(.396,.731,'Loss per filled share',fontsize=12,weight='bold')
fig.text(.396,.676,'Simulated cents lost, lower is better',color=muted)
fig.text(.913,.676,'Volume¹',ha='center',color=muted)
b=fig.add_axes([.603,.17,.264,.46])
rr={r['rule']:r for r in read('summary') if r['delay']=='50' and r['fill']=='queue'}
names=[('baseline','No filter'),('book_cdf_1000','Book + BTC probability'),('full_1000','All features, 1s forecast'),
       ('conditional_pull','Fill model, cancel only'),('conditional','Fill model, both actions'),
       ('conditional_book','Fill model, no BTC'),('conditional_edge','Fill model, six features')]
for i,(name,desc) in enumerate(names):
    r=rr[name]
    loss=-float(r['pnl_c_share'])
    y=len(names)-i-1
    color=red if i==0 else (navy if i<3 else teal)
    b.barh(y,loss,height=.66,color=color)
    b.text(-.04,y,desc,ha='right',va='center')
    b.text(loss-.03,y,f'{loss:.3f}¢',color='white',ha='right',va='center',weight='bold')
    b.text(1.33,y,f"{float(r['retention']):.1%}",ha='center',va='center',color=muted)
b.set_xlim(0,1.13); b.set_ylim(-.5,len(names)-.5); b.set_xticks([]); b.set_yticks([])
fig.text(.045,.035,'¹ Share of baseline filled volume. Both actions means pulling resting quotes and blocking new ones. Simulations exclude fees and rebates.',fontsize=9,color=muted)
fig.savefig(OUT/'results.png',dpi=160)
