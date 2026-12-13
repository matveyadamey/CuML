"""Render the searchable, offline catalog from build_features.py output."""
import argparse
import csv
import json
from pathlib import Path


def render(source, output):
    with source.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    output.parent.mkdir(parents=True,exist_ok=True)
    # Escape HTML-sensitive characters in JSON. Rows are rendered via textContent.
    data = json.dumps(rows, ensure_ascii=False).replace("<", r"\u003c")
    output.write_text(PAGE.replace("/*ROWS*/",data), encoding="utf-8")


PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CuML · Каталог признаков</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#152e40;font:16px/1.5 system-ui}
main,header section{max-width:1420px;margin:auto;padding:24px 4%}header{background:#10314a;color:#fff}
h1{font-size:clamp(26px,4vw,42px);line-height:1.2;margin:8px 0}p{max-width:950px}
small{color:#8ce0ce;letter-spacing:2px;font-weight:700}input,select{border:1px solid #b9cbd6;border-radius:6px;padding:11px;font:inherit;background:white;color:#183348}
.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:18px}
input{flex:1;min-width:230px}.scroll{max-height:70vh;overflow:auto;border:1px solid #dae4eb}
table{border-collapse:collapse;width:100%;font-size:14px;background:white;font-variant-numeric:tabular-nums}
td,th{padding:10px 12px;text-align:left;border-bottom:1px solid #e1e9ee}th{background:#20475c;color:white;position:sticky;top:0;z-index:1}
td:first-child{font:13px monospace;color:#075963}td:nth-child(3){min-width:240px}td:nth-child(n+4){text-align:right;white-space:nowrap}
tr:hover{background:#e9f4f6}b{color:#086d68}.poor{color:#a33913}
</style>
<header><section><small>CUML &nbsp; / &nbsp; TRAIN &nbsp; / &nbsp; МОСБИРЖА</small>
<h1>Каталог признаков</h1><p>Одна строка — один вход модели. Доля заполнения показывает, для какой части свечей можно вычислить признак. Высокая доля заполнения сама по себе не доказывает полезность для прогноза.</p></section></header>
<main><div class="controls"><input id="search" type="search" placeholder="Найти имя или описание, например ОФЗ" aria-label="Поиск">
<select id="group" aria-label="Группа"><option value="">Все группы</option></select>
<select id="filter" aria-label="Покрытие"><option value="101">Все уровни заполнения</option><option value="95">Меньше 95%</option><option value="50">Меньше 50%</option></select>
<b id="count" aria-live="polite"></b></div>
<div class="scroll"><table><thead><tr><th>Колонка</th><th>Группа</th><th>Определение</th><th>Заполнено</th><th>Значений</th><th>Мин.</th><th>Макс.</th></tr></thead><tbody id="body"></tbody></table></div>
<p>«Значений» — количество различных непустых значений. Диапазоны округлены только для отображения. ОФЗ и внешние ряды используют окна публикаций, ts — свечи конкретной бумаги. Ключи ticker, begin и observation_time в список входов не входят.</p></main>
<script>
const rows=/*ROWS*/;
const byId=id=>document.getElementById(id);
const group=byId('group'),filter=byId('filter'),search=byId('search');
for(const g of new Set(rows.map(r=>r.group))){
 const opt=document.createElement('option');
 opt.value=g;opt.textContent=g+' · '+rows.filter(r=>r.group===g).length;group.append(opt);
}
function show(){
 const text=search.value.trim().toLowerCase();
 const sel=rows.filter(r=>(!group.value||r.group===group.value)&&Number(r.coverage_pct)<Number(filter.value)&&(r.feature+' '+r.description).toLowerCase().includes(text));
 const frag=document.createDocumentFragment();
 for(const r of sel){
  const tr=document.createElement('tr');
  const fmt=x=>x===''?'—':String(Number(Number(x).toPrecision(5)));
  const items=[r.feature,r.group,r.description,r.coverage_pct+'%',r.distinct,fmt(r.min),fmt(r.max)];
  items.forEach((s,i)=>{const td=document.createElement('td');td.textContent=s;
   if(i===3){const q=Number(r.coverage_pct);td.style.background='linear-gradient(90deg,#d8eee8 '+q+'%,transparent '+q+'%)';if(q<50)td.className='poor';}
   tr.append(td);});
  frag.append(tr);
 }
 byId('body').replaceChildren(frag);
 byId('count').textContent=sel.length+' из '+rows.length;
}
for(const el of [search,filter,group])el.addEventListener('input',show);show();
</script></html>"""

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    render(args.source,args.output)
