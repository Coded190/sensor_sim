"""Build a local, searchable tracker comparing exported registry snapshots."""

import argparse
import csv
import json
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    index = {r["id"]: r for r in rows}
    if not index or len(index) != len(rows):
        raise ValueError("empty or duplicate registry")
    return index


def tracker(paths):
    snapshots = {p.stem: read(p) for p in paths}
    if len(snapshots) != len(paths):
        raise ValueError("duplicate snapshot name")
    return HTML.replace("/*records*/", json.dumps(snapshots, ensure_ascii=False).replace("<", r"\u003c"))


HTML = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>VisionSim-RL parameter tracker</title>
<style>
body{background:#f7f9fb;color:#143152;font:15px system-ui;margin:2rem}
h1{letter-spacing:-1px}input,select{font:inherit;padding:.45rem;margin:4px;border:1px solid #93a7bf;border-radius:.4rem}
table{width:100%;border-collapse:collapse;background:white}th,td{text-align:left;vertical-align:top;padding:.65rem;border-bottom:1px solid #d8e2ec}
th{position:sticky;top:0;background:#143152;color:white}summary{cursor:pointer;color:#006957;font-weight:600}
td{max-width:38em;overflow-wrap:anywhere}dt{font-weight:bold;margin-top:.5em}dd{margin:0}small{color:#526985}p{line-height:1.5}
</style>
<h1>VisionSim-RL parameter tracker</h1>
<p>Choose a snapshot. Open a parameter for its source, constraints, verification evidence and changes from the first snapshot.</p>
<label>Snapshot <select id=s></select></label><label>Status <select id=t></select></label>
<label>Sensor <select id=m></select></label><input type=search id=q placeholder="Search all fields" aria-label="Search">
<p id=count></p><table><thead><tr><th>Parameter</th><th>Default</th><th>Units</th><th>Range</th><th>Verification</th></tr></thead><tbody id=rows></tbody></table>
<script>
const data=/*records*/,base=Object.values(data)[0],all=Object.values(data).flatMap(x=>Object.values(x));
function el(parent,name,txt){let node=document.createElement(name);node.textContent=txt;parent.append(node);return node}
const [s,t,m,q,count,rows]=['s','t','m','q','count','rows'].map(id=>document.getElementById(id));
for(const k of Object.keys(data))s.add(new Option(k,k));
for(const [menu,options] of [[t,all.map(r=>r.status)],[m,all.flatMap(r=>r.sensors.split('; '))]]){
 menu.add(new Option('All',''));for(const k of [...new Set(options)].sort())menu.add(new Option(k,k))}
function show(){rows.replaceChildren();let list=Object.values(data[s.value]);
 for(const r of list){if(t.value&&r.status!=t.value||m.value&&!r.sensors.split('; ').includes(m.value)||!Object.values(r).join(' ').toLowerCase().includes(q.value.toLowerCase()))continue;
 const tr=el(rows,'tr',''),td=el(tr,'td',''),d=el(td,'details',''),old=base[r.id];
 el(d,'summary',r.id);el(td,'small',r.name);const dl=el(d,'dl','');
 if(!old)el(dl,'dt','Added since the first snapshot');
 for(const [k,v] of Object.entries(r)){if(v||old?.[k]){el(dl,'dt',k);el(dl,'dd',v||'—');if(old&&old[k]!=v)el(dl,'small','Originally '+(old[k]||'—'))}}
 for(const k of ['default','units','range','status'])el(tr,'td',r[k]||'—')}
 count.textContent=rows.children.length+' of '+list.length+' parameters · '+list.filter(r=>r.status==='verified').length+' verified in this snapshot'}
for(const e of [s,t,m,q])e.oninput=show;show()
</script>"""
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("snapshots", nargs="+", type=Path)
    a = p.parse_args()
    a.out.write_text(tracker(a.snapshots), encoding="utf-8")
