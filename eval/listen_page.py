"""Builds a local listening page for compare_candidates.sh results: work/candidates/out/index.html.
usage: listen_page.py [out_root]        Open the page in a browser (file://); audio is referenced relatively, nothing
is uploaded. 'Blind' hides and shuffles the system names so you can rank by ear before looking at the scores."""
import csv, html, json, os, sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'work', 'candidates', 'out')
DESC = {
    'original': 'Untouched input',
    'sidon': 'Current: Sidon',
    'sidon_dfn': 'Current: Sidon → DeepFilterNet3 (README chain core)',
    'cvse': 'Current: ClearerVoice MossFormer2 SE 48k',
    'sep_sidon': 'Current: MossFormer2 separation + Sidon per voice',
    'ds2': 'DialogueSidon2 (24 kHz)',
    'ds2_sidon': 'DialogueSidon2 → Sidon per voice',
    'ds2_lavasr': 'DialogueSidon2 → LavaSR',
    'lavasr': 'LavaSR v2 bandwidth extension only',
    'lavasr_dn': 'LavaSR v2 denoise + bandwidth extension',
    'tfrestormer': 'TF-Restormer (offline)',
    'apollo': 'Apollo codec restoration',
    'streamfm_se': 'Stream.FM enhancement (16 kHz)',
    'streamfm_derev': 'Stream.FM de-reverb (16 kHz)',
    'unipase': 'UniPASE',
}
data = []
for ex in sorted(os.listdir(root)):
    d = os.path.join(root, ex)
    f = os.path.join(d, 'scores.csv')
    if not os.path.isfile(f): continue
    rows = list(csv.DictReader(open(f)))
    for r in rows:
        t = os.path.join(d, 'transcripts', r['system'] + '.txt')
        r['text'] = open(t).read().strip() if os.path.exists(t) else ''
        r['audio'] = f"{ex}/{r['system']}.wav"
        r['desc'] = DESC.get(r['system'], r['system'])
    data.append(dict(name=ex, rows=rows))

page = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Candidate Listening Test</title><style>
:root{--bg:#fafafa;--fg:#1d1d1f;--mut:#6e6e73;--card:#fff;--line:#e3e3e8;--acc:#0a66c2;--good:#1a7f37}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#ececf0;--mut:#9a9aa2;--card:#1d1d21;--line:#2e2e34;--acc:#5aa9ff;--good:#4cc66b}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
main{max-width:1200px;margin:0 auto;padding:16px}h1{font-size:22px;margin:8px 0}h2{font-size:18px;margin:28px 0 8px}
.bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;color:var(--mut)}button{font:inherit;padding:6px 12px;border:1px solid var(--line);
border-radius:8px;background:var(--card);color:var(--fg);cursor:pointer}button.on{border-color:var(--acc);color:var(--acc)}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:10px}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
th{font-size:12px;color:var(--mut);cursor:pointer;user-select:none}td.l,th.l{text-align:left}td.best{color:var(--good);font-weight:600}
audio{height:32px;width:240px}details{max-width:420px;white-space:normal;text-align:left}summary{cursor:pointer;color:var(--acc)}
.blind .name,.blind .sc{visibility:hidden}.note{color:var(--mut);font-size:13px;max-width:900px}
</style></head><body><main><h1>Candidate listening test</h1>
<div class="bar"><button id="blind">Blind: off</button><span>Sync position across players:</span><button id="sync" class="on">on</button></div>
<p class="note">Higher is better for SIG/BAK/OVRL/P808/UTMOS/DMOS/conf; lower (more negative) floor = quieter pauses; drift = how much the
transcript differs from the original's (not accuracy: read the transcripts). UTMOS is trained on English/Japanese ratings. Click a column to sort.</p>
<div id="app"></div></main><script>
const DATA=__DATA__;const HIGH={SIG:1,BAK:1,OVRL:1,P808:1,UTMOS:1,DMOS:1,conf:1,bw:1,floor:-1,drift:0};
const app=document.getElementById('app');let blind=false,sync=true;
function render(){app.innerHTML='';for(const ex of DATA){const h=document.createElement('h2');h.textContent=ex.name;app.append(h);
 const cols=Object.keys(ex.rows[0]).filter(c=>!['system','text','audio','desc'].includes(c));
 const best={};for(const c of cols){if(!HIGH[c])continue;const v=ex.rows.filter(r=>r.system!=='original').map(r=>+r[c]);best[c]=HIGH[c]>0?Math.max(...v):Math.min(...v)}
 let rows=[...ex.rows];if(blind)rows.sort(()=>Math.random()-.5);
 const w=document.createElement('div');w.className='wrap';const t=document.createElement('table');if(blind)t.classList.add('blind');
 t.innerHTML='<tr><th class="l">#</th><th class="l">system</th><th class="l">listen</th>'+cols.map(c=>`<th data-c="${c}">${c}</th>`).join('')+'<th class="l">transcript</th></tr>';
 rows.forEach((r,i)=>{const tr=document.createElement('tr');
  tr.innerHTML=`<td class="l">${i+1}</td><td class="l name" title="${r.system}">${r.desc}</td><td class="l"><audio controls preload="none" src="${r.audio}"></audio></td>`+
  cols.map(c=>{const v=+r[c],d=c==='bw'?0:(c==='floor'||c==='drift'?1:2);return `<td class="sc ${r.system!=='original'&&v===best[c]?'best':''}">${isFinite(v)?v.toFixed(d):''}</td>`}).join('')+
  `<td class="l"><details><summary>show</summary>${r.text.replace(/</g,'&lt;')}</details></td>`;t.append(tr)});
 t.querySelectorAll('th[data-c]').forEach(th=>th.onclick=()=>{const c=th.dataset.c;ex.rows.sort((a,b)=>(HIGH[c]||-1)*(b[c]-a[c]));render()});
 w.append(t);app.append(w)}
 document.querySelectorAll('audio').forEach(a=>a.addEventListener('play',e=>{document.querySelectorAll('audio').forEach(o=>{if(o!==a&&!o.paused){
  if(sync&&o.closest('table')===a.closest('table'))try{a.currentTime=o.currentTime}catch(_){} o.pause()}})}))}
document.getElementById('blind').onclick=e=>{blind=!blind;e.target.textContent='Blind: '+(blind?'on':'off');e.target.classList.toggle('on',blind);render()};
document.getElementById('sync').onclick=e=>{sync=!sync;e.target.textContent=sync?'on':'off';e.target.classList.toggle('on',sync)};render();
</script></body></html>"""
out = os.path.join(root, 'index.html')
open(out, 'w').write(page.replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('</', '<\\/')))
print('wrote', os.path.abspath(out))
