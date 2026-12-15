"""Build a standalone sortable report from the cross-market CSVs. No external requests."""
from pathlib import Path
import json
import csv
ROOT=Path('output/btc5m/cross_market')
def read(filename):
    with (ROOT/(filename+'.csv')).open() as f:
        return list(csv.DictReader(f))
rows=read('ranking')
major={r['wallet']:int(r['major_rank']) for r in read('major')}
addresses={r['wallet']:r for r in rows}
for w,r in addresses.items():
    r.update(position=major.get(w),markets=[],days=[0]*6,similar=[])
for r in read('by_series'):
    addresses[r['wallet']]['markets'].append(r)
for r in read('by_day'):
    addresses[r['wallet']]['days'][int(r['day'][-2:])-8]+=float(r['pnl'])
for r in read('similarity'):
    if int(r['minutes'])>=500:
        for side,peer in [('a','b'),('b','a')]:
            addresses[r['wallet_'+side]]['similar'].append([r['wallet_'+peer],r['btc_minutes'],int(r['minutes']),float(r['same_direction'])])
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Maker research | BTC 5m × 15m</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#102939;background:#f4f6f5;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1500px;margin:auto;padding:30px 3%}h1{font-size:32px;line-height:1.15;letter-spacing:-1px;margin:10px 0 12px}p{color:#465e6a;margin:6px 0 16px;max-width:960px}
small,.tag{color:#006958;font-weight:700;letter-spacing:1px;font-size:11px;text-transform:uppercase}
nav,.controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap}nav{justify-content:space-between}
.grid{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(420px,1fr);gap:18px;margin:15px 0;align-items:start}
section,details{background:white;border:1px solid #dce3e4;border-radius:12px;overflow:hidden}
.padded,details{padding:18px}h2{font-size:18px;margin:0 0 8px}h3{font-size:12px;text-transform:uppercase;letter-spacing:1px;color:#536976;margin:18px 0 9px}
button,select,input{font:inherit;padding:8px 12px;border-radius:7px;border:1px solid #cbd6d8;background:white;color:inherit;max-width:100%}button,select,summary{cursor:pointer}
input{flex:1;min-width:145px}button.on{background:#123e42;color:white}button:hover{border-color:#007f6d}.scroll{overflow:auto;max-height:740px}
table{border-collapse:separate;border-spacing:0;font-size:12px;width:100%;white-space:nowrap}td,th{padding:10px 7px;border-bottom:1px solid #e5ecec;text-align:right}
th{background:#f3f7f7;color:#405863;position:sticky;top:0;z-index:1}td:first-child,th:first-child{text-align:left;padding-left:12px}
tbody tr[data-w]{cursor:pointer}tr[data-w]:hover{background:#f0f8f6}tr.active{background:#d9f3eb;box-shadow:inset 4px 0 #00846f}
code{font-size:12px;overflow-wrap:anywhere}.up{color:#007359}.dn{color:#b34432}.muted{color:#607782;font-size:12px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;background:#f3f7f7;border-radius:8px;padding:12px;margin-top:16px}
b{display:block;font-size:18px}aside{font-size:12px;color:#50636b;margin-top:10px}.daily{display:grid;grid-template-columns:repeat(6,1fr);gap:5px}
.daily span{background:#e6f5ef;font-size:11px;text-align:center;border-radius:4px;padding:6px 0}.daily .dn{background:#fceee9}
#count{margin:14px 0 0}details{margin-bottom:20px}summary{font-weight:600}a{color:#006958}
@media(max-width:1090px){.grid{grid-template-columns:1fr}.scroll{max-height:390px}h1{font-size:26px}.cards b{font-size:15px}}
</style>
<main><nav><span class="tag">Polymarket &nbsp; / &nbsp; Maker research</span><span class="muted">08–13 DEC 2026 &nbsp; · &nbsp; UTC</span></nav>
<h1>BTC makers across five and fifteen minutes</h1>
<p>962 wallets filled passive orders in both BTC series. Of those, 161 met the repeat activity criteria and 24 also met the multi-asset size and two-way trading criteria. Select a wallet to inspect its results.</p>
<div class="controls"><button id="big" class="on">24 multi-asset makers</button><button id="all">All 161 repeat makers</button>
<select id="sort" aria-label="Sort wallets"><option value="score_c">Score ↓</option><option value="maker_notional">Maker notional ↓</option><option value="pnl">Settlement P&amp;L ↓</option><option value="maker_pnl">Maker P&amp;L ↓</option><option value="maker_score_c">Maker score ↓</option><option value="active_series">Series count ↓</option><option value="overlap_5m">BTC overlap ↓</option><option value="later_pnl">Dec 11–13 P&amp;L ↓</option><option value="worst">Score ↑</option></select>
<input id="query" type="search" placeholder="Filter by address" aria-label="Filter by address">
<label><input type="checkbox" id="green" style="min-width:0"> Both BTC series profitable</label></div>
<label style="display:block;margin-top:10px"><input type="checkbox" id="steady" style="min-width:0"> Positive maker P&amp;L in both BTC series in each 3-day period</label>
<div id="count" class="muted"></div><div class="grid"><section class="scroll">
<table><thead><tr><th>Rank</th><th>Address</th><th>Series</th><th>Maker $</th><th>P&amp;L</th><th>Score ¢</th><th>Days +</th></tr></thead><tbody id="body"></tbody></table></section>
<section class="padded" id="detail"></section></div>
<details><summary>How to read the rankings and their limits</summary>
<p>Per qualifying series, wallets had maker fills in at least 30 contracts over at least two days. At least half of traded shares were passive and at least 10% of passive shares were in each economic direction. Multi-asset makers also qualified outside BTC, filled at least 100,000 passive shares overall and had both directions filled in at least ten contracts of each BTC duration.</p>
<p>Maker $ is the sum of passive token price × size. P&amp;L uses the payout at settlement less the fill price for buys, reversed for sells, times size, less logged fees. It includes all active and passive fills across the eight series, including those below the activity threshold. The maker column isolates passive fills. Unobserved rebates, transfers, outside hedges and costs are excluded.</p>
<p>Rank is fixed within the selected universe. Score equals P&amp;L per traded share in cents less one standard error estimated by grouping contracts by opening hour UTC. A negative score can reflect variability despite a gain. These are retrospective ranks. A separate first-half test gave a rank correlation of 0.30 with second-half performance. The six days cannot establish durable skill or fund ownership.</p>
<p>Once per minute, at second 30, the analysis adds signed Up-equivalent fills through that block time. Overlap requires at least five net shares in both BTC contracts. Similarity compares directions across addresses with at least 500 joint minutes for the same duration.</p>
<p>Sources include the <a href="https://huggingface.co/datasets/estradax/polymarket-5m-updown">5m</a> and <a href="https://huggingface.co/datasets/estradax/polymarket-15m-updown">15m</a> purplefox archives and <a href="https://docs.polymarket.com/api-reference/events/list-events">Polymarket outcomes</a>.</p></details>
</main><script>
const rows=DATA;
const el=id=>document.getElementById(id), short=w=>w.slice(0,8)+'…'+w.slice(-4), pct=x=>x===''?'—':(x*100).toFixed(1)+'%',num=n=>Math.round(n).toLocaleString('en-US'),money=n=>(n<0?'−':'')+'$'+num(Math.abs(n)),fmt=n=>'<span class="'+(n>=0?'up':'dn')+'">'+money(n)+'</span>';
let only=true,selected=rows.find(r=>r.position===1).wallet;
function draw(){
 let k=el('sort').value;let list=rows.filter(r=>(!only||r.position)&&r.wallet.includes(el('query').value.trim().toLowerCase())&&(!el('green').checked||r.markets.filter(m=>m.series.startsWith('btc')&&+m.pnl>0).length===2));
 if(el('steady').checked) list=list.filter(r=>r.both_halves_passive==='true');
 list.sort((a,b)=>k==='worst'?a.score_c-b.score_c:b[k]-a[k]);
 if(!list.some(r=>r.wallet===selected))selected=list[0]?.wallet;
 el('big').className=only?'on':'';el('all').className=only?'':'on';
 el('count').textContent=list.length+' wallets  ·  Rank uses full-period score  ·  Maker $ measures turnover  ·  P&L includes taker activity';
 el('body').innerHTML=list.map(r=>`<tr tabindex="0" data-w="${r.wallet}" class="${r.wallet===selected?'active':''}"><td>${only?r.position:r.rank}</td><td><code>${short(r.wallet)}</code></td><td>${r.active_series}/8</td><td>${money(r.maker_notional)}</td><td>${fmt(r.pnl)}</td><td>${(+r.score_c).toFixed(2)}</td><td>${r.positive_days}/6</td></tr>`).join('');
 document.querySelectorAll('tr[data-w]').forEach(tr=>{tr.onclick=()=>{selected=tr.dataset.w;draw()};tr.onkeydown=e=>{if(e.key==='Enter')tr.click()}});
 const r=list.find(r=>r.wallet===selected);
 if(!r){el('detail').textContent='No wallets match these filters.';return}
 let peers=r.similar.sort((a,b)=>b[3]-a[3]).slice(0,3);
 el('detail').innerHTML=`<small>Wallet · Rank ${only?r.position:r.rank}</small><h2><code>${r.wallet}</code></h2>
 <div class="cards"><div>All fills<b>${fmt(r.pnl)}</b></div><div>Maker fills<b>${fmt(r.maker_pnl)}</b></div><div>Per share<b>${(+r.all_c).toFixed(2)}¢</b></div></div>
 <h3>Settlement results · USD</h3><div style="overflow:auto"><table><thead><tr><th>Series</th><th>Rounds¹</th><th>Maker $</th><th>Maker P&L</th><th>All P&L</th></tr></thead><tbody>${r.markets.map(m=>`<tr><td>${m.series.slice(0,3).toUpperCase()} ${m.series.slice(3)}${r.series_list.split(' ').includes(m.series)?' •':''}</td><td>${num(m.markets)}</td><td>${money(m.maker_notional)}</td><td>${fmt(m.maker_pnl)}</td><td>${fmt(m.pnl)}</td></tr>`).join('')}</tbody></table></div><aside>¹ Contracts with passive fills. A dot marks a qualifying series.</aside>
 <h3>BTC maker P&L by period</h3><table><tr><th>Series</th><th>Dec 8–10</th><th>Dec 11–13</th></tr>${['btc5m','btc15m'].map(k=>`<tr><td>${k.toUpperCase()}</td><td>${fmt(r[k+'_first_passive'])}</td><td>${fmt(r[k+'_second_passive'])}</td></tr>`).join('')}</table>
 <h3>Daily P&L · December</h3><div class="daily">${r.days.map((v,i)=>`<span class="${v<0?'dn':'up'}">${8+i}<br>${money(v)}</span>`).join('')}</div>
 <h3>Concurrent BTC exposure</h3>${num(r.overlap_5m)} of 1,728 five-minute rounds · ${num(r.both_minutes)} minute samples<br>
 Opposite directions in ${pct(r.all_opposite)} of overlapping observations.
 <aside>Same expiry &nbsp; ${pct(r.same_expiry_opposite)} &nbsp; / &nbsp; Different expiry &nbsp; ${pct(r.other_expiry_opposite)}</aside>
 ${peers.length?'<h3>Most similar positions · multi-asset group</h3>'+peers.map(p=>short(p[0])+' · BTC '+p[1]+'m · '+pct(p[3])+' alike over '+num(p[2])+' min').join('<br>'):''}`;
}
el('big').onclick=()=>{only=true;selected=null;draw()};el('all').onclick=()=>{only=false;selected=null;draw()};
for(let id of ['query','green','sort','steady'])el(id).oninput=()=>{selected=null;draw()};
draw()</script></html>"""
(ROOT/"leaderboard.html").write_text(html.replace("=DATA;",'='+json.dumps(rows,separators=(',',':')).replace('</','<\\/')+';'))
