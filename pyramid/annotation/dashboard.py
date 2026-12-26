"""Self-contained, file://-compatible reports for immutable annotation runs."""

import json
import re
from base64 import b64encode
from hashlib import sha256
from html import escape
from pathlib import Path


def _e(value):
    return escape(str(value if value is not None else ""), quote=True)


def _path(value):
    parts = str(value).split("/")
    if not all(re.fullmatch(r"[\w][\w.-]*", part) for part in parts):
        raise ValueError("无效报告资源路径")
    return _e(value)


def _payload(value):
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


_LOGO = """<svg width="36" height="36" viewBox="0 0 40 40" aria-hidden="true"><path d="M20 2 32 20 20 26 8 20Z" fill="#3268f4"/><path d="M20 2v24l12-6Z" fill="#1e47b1"/><path d="m7 23 13 6 13-6 5 8-18 8-18-8Z" fill="#11afaa"/><path d="M20 29v10l18-8-5-8Z" fill="#07928d"/></svg>"""
_BASE = """
:root{--ink:#142643;--tone:#65758c;--line:#e1e7f0;--blue:#285bdf;--teal:#087f70;--ochre:#a36306;--bad:#bf4052}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;background:#f3f6fa;font-variant-numeric:tabular-nums}
.wrap{width:min(1330px,93%);margin:auto}
a{text-decoration:none;color:var(--blue)}
h1,h2,h3,p{margin:0}h1{font-size:27px;letter-spacing:-.8px}h2{font-size:17px}h3{font-size:15px}
header,.panel{background:#fff;border:1px solid var(--line)}
.panel{border-radius:15px;padding:20px;margin:18px 0}
header{border-width:0 0 1px}
.bar,.logo,.line,footer{display:flex;align-items:center;gap:12px}
.bar{height:69px}.logo{font-size:23px;font-weight:740;letter-spacing:-1px;gap:9px;color:var(--ink);margin-right:20px}
.line{justify-content:space-between;flex-wrap:wrap}
small,footer,.note{color:var(--tone);font-size:13px}
footer{margin:24px 0 40px;justify-content:space-between}
.heading{margin:26px 0 22px}
p,h1,h2,h3,td,summary{overflow-wrap:anywhere}
"""


def _page(folder, title, body, css="", script="", home="index.html", nav=""):
    script_hash = b64encode(sha256(script.encode("utf-8")).digest()).decode("ascii")
    doc = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{script_hash}'; img-src 'self' file:; media-src 'self' file:; base-uri 'none'; form-action 'none'">
<title>{_e(title)} · Pyramid</title><style>{_BASE}{css}</style></head>
<body><header><div class="wrap bar"><a href="{home}" class="logo">{_LOGO}Pyramid</a>{nav}</div></header>
<main class="wrap">{body}<footer><span>PYRAMID　/　具身数据平台</span><span>离线标注报告</span></footer></main><script>{script}</script></body></html>'''
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile("w", encoding="utf-8", dir=folder, suffix=".tmp", delete=False) as f:
        f.write(doc)
    Path(f.name).replace(Path(folder) / "index.html")


_GRADES = {
    "S": "完整标注",
    "A": "含子任务",
    "B": "含运动测量",
    "C": "仅传感器接触",
    "D": "证据不足",
    "E": "源质检受限",
}
_SOURCE = {
    "robot": "真机机器人",
    "umi": "UMI 手持采集",
    "sim": "仿真机器人",
    "ego": "Ego 第一视角",
}
_STATUS = {"pass": "通过", "review": "待复核", "fail": "未通过", "skip": "未检查"}
_EXPORTS = {
    "all": "处理记录",
    "accepted": "可用片段",
    "quarantine": "隔离记录",
    "measurements": "运动测量",
    "motion_cot": "动作语义",
    "contacts": "传感器接触",
    "spatial_candidates": "空间候选（诊断）",
    "domain_annotations": "域标注策略",
    "goals": "子目标图像",
    "subtasks": "子任务",
}
_BASE += """
html{scroll-padding-top:15px}
button,select,input,.btn{font:inherit;display:inline-flex;align-items:center;justify-content:center;gap:6px;line-height:1.4;border-radius:8px;background:white;border:1px solid #d7dfeb;color:var(--ink);padding:8px 13px}
button,select,.btn,summary{cursor:pointer}
button:hover,select:hover,.btn:hover,button.active{color:var(--blue);background:#f1f6ff;border-color:#adc5f4}
a:hover{text-decoration:underline}
button:disabled{opacity:.45;cursor:default}
:focus-visible{outline:3px solid #8eb4fd;outline-offset:3px}
.bar .label{height:100%;display:flex;align-items:center;font-weight:600;color:var(--blue);border-bottom:3px solid var(--blue);padding:3px 3px 0}
.bar small{margin-left:auto}.bar small:before{content:"";display:inline-block;background:#10ac8b;border-radius:50%;width:7px;height:7px;margin:0 9px 2px;box-shadow:0 0 0 4px #e4f6ef}
.actions,.tags{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.heading p{margin-top:5px}
.primary{color:white;background:var(--blue);border-color:var(--blue)}
.primary:hover{color:white;background:#1848bd}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);padding:20px 0}
.metric{display:flex;gap:15px;align-items:center;padding:0 8%}
.metric+.metric{border-left:1px solid var(--line)}
.metric b{display:block;font-size:26px;font-weight:640;line-height:1.25;letter-spacing:-.6px}
.icon{display:grid;place-items:center;flex-shrink:0;color:var(--blue);background:#ebf2ff;width:43px;height:43px;border-radius:12px}
.metric:nth-child(2) .icon{background:#e2f7f4;color:var(--teal)}.metric:nth-child(3) .icon{background:#e9f6ff;color:#2479b2}.metric:last-child .icon{background:#efeefe;color:#7255cb}
.tag{display:inline-block;font-weight:550;padding:3px 8px;font-size:12px;border-radius:6px;background:#edf1f7;color:#50627a;white-space:nowrap}
.S,.pass,.ok{color:var(--teal);background:#e4f6f1}.A{color:var(--blue);background:#ecf2ff}.B{color:#5060b1;background:#f0f1ff}.D,.review{color:#935700;background:#fff4de}.E,.fail{color:#b1364d;background:#ffecf0}
.warn{color:var(--ochre);font-size:13px;overflow-wrap:anywhere}
summary{font-weight:550}
details[open]>summary{margin-bottom:10px}
.subtle{font-size:12px;font-weight:400;color:var(--tone)}
code{font-size:12px;overflow-wrap:anywhere}
pre{font:12px/1.6 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fb;padding:14px;border-radius:9px}
@media(max-width:840px){.metrics{grid-template-columns:repeat(2,1fr);row-gap:20px}.metric:nth-child(odd){border-left:none}.panel{padding:15px}.metric{padding:0 6%;gap:8px}.metric b{font-size:21px}.icon{width:32px;height:32px;border-radius:8px}.metric small{font-size:12px}.bar small{display:none}.logo{margin-right:5px}.bar{height:58px}.heading{margin:17px 0}h1{font-size:21px}.panel{margin:12px 0}.wrap{width:94%}}
@media(max-width:430px){.metrics{padding-inline:3px}.bar{font-size:13px}.bar .logo{font-size:19px}.logo svg{width:28px}.actions{gap:6px}}
"""


def _metrics(items):
    paths = [
        "m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5",
        "M5 4h14v17H5zM8 9l2 2 5-4M8 15h7",
        "M2 12h4l3-8 5 16 3-8h5",
        "M3 3h18v14H9l-6 4zM7 8h10M7 12h7",
    ]
    result = '<section class="panel metrics">'
    for (name, count), d in zip(items, paths):
        result += f'''<div class="metric"><div class="icon"><svg width="23" height="23" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="{d}"/></svg></div><div><small>{_e(name)}</small><b>{int(count):,}</b></div></div>'''
    return result + "</section>"


def _badge(k, labels):
    css = k if k in labels else ""
    prefix = k + " · " if labels is _GRADES else ""
    return f'<span class="tag {css}">{_e(prefix + labels.get(k, k))}</span>'


def _notes(messages):
    return "".join(
        f'<p class="warn">{_e(m)}</p>' for m in dict.fromkeys(str(x) for x in messages if x)
    )


def _raw(title, value):
    return f"<details><summary>{_e(title)}</summary><pre>{_e(json.dumps(value, ensure_ascii=False, indent=2))}</pre></details>"


_OVERVIEW = """
.filters{margin:15px 0 14px;display:flex;gap:9px;flex-wrap:wrap}
.filters input{flex:1;min-width:min(200px,100%)}
.grade{font-size:13px;padding:5px 10px}
.grade[aria-pressed=true]{color:var(--blue);border-color:#84aaf9;background:#edf3ff}
.grade b{font-size:14px}
.sheet{overflow:auto;margin:14px -20px}
table{border-collapse:collapse;width:100%;text-align:left}
th{font-size:12px;font-weight:500;color:var(--tone);background:#f6f8fb;white-space:nowrap}
td,th{border-bottom:1px solid #eaf0f6;padding:11px 14px}
td:first-child,th:first-child{padding-left:21px}
td:last-child,th:last-child{padding-right:21px}
tbody tr:hover{background:#f8fbff}
td small{display:block;margin-top:2px;max-width:500px;font-size:12px}
td a{font-weight:550}
td:not(:nth-child(2)){white-space:nowrap}
td:nth-child(2){min-width:246px;width:44%}
td:nth-child(n+5),th:nth-child(n+5){text-align:right}
.files{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin-top:16px}
.files a{border:1px solid var(--line);border-radius:10px;padding:12px 15px}
.files a:hover{background:#f6f9ff;text-decoration:none;border-color:#b7cdf6}
.files strong{font-size:17px;color:var(--ink)}
#empty{text-align:center;padding:40px 0;color:var(--tone)}
#pages{display:flex;gap:6px;align-items:center}
#pages button,#pages select{font-size:13px;padding:6px 10px}
@media(max-width:840px){.sheet{margin-inline:-15px}.filters select{min-width:0;max-width:100%}.files{grid-template-columns:1fr 1fr}.files a{min-width:0;overflow-wrap:anywhere;padding:10px}.files span{font-size:13px}}
"""
_TABLE = r"""
'use strict';
const el=id=>document.getElementById(id);
const records=Array.from(el('records').content.querySelectorAll('tr'),node=>({
  node, grade:node.dataset.grade, kind:node.dataset.kind,
  dataset:node.dataset.dataset, key:node.textContent.toLowerCase()
}));
let page=1,grade='',size=30;
const grades=document.querySelectorAll('[data-filter]');
const query=el('query'), kind=el('kind'), dataset=el('dataset'), chooser=el('chooser');
function render(){
  const search=query.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const filtered=records.filter(r=>(!grade||r.grade===grade)&&(!kind.value||kind.value===r.kind)&&
    (!dataset.value||dataset.value===r.dataset)&&search.every(k=>r.key.includes(k)));
  const count=filtered.length, pages=Math.max(1,Math.ceil(count/size));
  page=Math.max(1,Math.min(pages,page));
  const start=(page-1)*size;
  el('result').replaceChildren(...filtered.slice(start,start+size).map(r=>r.node));
  el('stats').textContent=count?'第 '+(start+1)+' – '+Math.min(count,start+size)+' 条，共 '+count+' 条':'共 0 条';
  el('empty').hidden=!!count;
  el('pages').hidden=pages===1;
  el('prev').disabled=page===1;
  el('next').disabled=page===pages;
  if(chooser.options.length!==pages)chooser.replaceChildren(...Array.from({length:pages},(_,i)=>new Option('第 '+(i+1)+' / '+pages+' 页',i+1)));
  chooser.value=String(page);
  grades.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.filter===grade)));
}
function resetPage(){page=1;render()}
function jump(i){page=i;render();el('library').scrollIntoView()}
grades.forEach(b=>b.addEventListener('click',()=>{grade=grade===b.dataset.filter?'':b.dataset.filter;resetPage()}));
query.addEventListener('input',resetPage);
kind.addEventListener('change',resetPage);
dataset.addEventListener('change',resetPage);
el('clear').addEventListener('click',()=>{grade=query.value=kind.value=dataset.value=''; resetPage()});
el('prev').addEventListener('click',()=>jump(page-1));
el('next').addEventListener('click',()=>jump(page+1));
chooser.addEventListener('change',()=>jump(Number(chooser.value)));
render();
"""


def _row(row, prefix):
    id_ = str(row["id"])
    parts = id_.split("/")
    dataset = parts[1] if len(parts) > 2 else ""
    kind = row["kind"]
    c = row["counts"]
    dest = prefix + _path(row["path"]) + "/index.html"
    label = _SOURCE.get(kind, kind)
    return f'''<tr data-grade="{_e(row["grade"])}" data-kind="{_e(kind)}" data-dataset="{_e(dataset)}">
<td>{_badge(row["grade"], _GRADES)}</td>
<td><a href="{dest}">{_e(id_)}</a><small>{_e(row.get("task") or "未提供任务描述")}</small></td>
<td>{_e(label)}</td><td>{_badge(row["source_status"], _STATUS)}</td>
<td>{int(c.get("subtasks", 0))}</td>
<td>{int(c.get("measurements", 0))} <small>/ {int(c.get("motion", 0))} 窗</small></td>
<td>{int(c.get("semantic", 0))}</td><td>{int(c.get("published_goals", 0))}</td></tr>'''


def _options(choices):
    return "".join(f'<option value="{_e(k)}">{_e(label)}</option>' for k, label in choices)


def _coverage(rows):
    groups = []
    for kind, title in _SOURCE.items():
        subset = [r for r in rows if r["kind"] == kind]
        if not subset:
            continue

        def count(key):
            return sum(bool(r.get("counts", {}).get(key)) for r in subset)

        retries = sum(r.get("counts", {}).get("retries", 0) for r in subset)
        values = [
            len(subset),
            sum(r["source_status"] == "pass" for r in subset),
            count("measurements"),
            count("goals"),
            count("subtasks"),
            count("semantic"),
            count("published_goals"),
            retries,
        ]
        cells = "".join(f"<td>{value:,}</td>" for value in values)
        groups.append(f"<tr><td>{title}</td>{cells}</tr>")
    if not groups:
        return ""
    return f"""<details class="panel"><summary>按来源查看标注覆盖</summary>
    <p class="note">统计有相应证据或发布字段的片段数。重试按请求次数统计。视频包括仅用于诊断的片段。</p>
    <div class="sheet"><table><thead><tr><th>来源</th><th>片段</th><th>源通过</th><th>有测量</th>
    <th>有视频</th><th>有子任务</th><th>有动作语义</th><th>有目标图</th><th>重试</th></tr></thead>
    <tbody>{"".join(groups)}</tbody></table></div></details>"""


def write_overview(folder, summary, latest=False):
    rows = summary["rows"]
    token = _path(summary["token"])
    prefix = f"runs/{token}/" if latest else ""
    totals = summary["totals"]
    links = []
    for f, digest in summary["files"].items():
        key = Path(f).stem
        links.append(f'''<a href="{prefix}{_path(f)}" download title="SHA-256　{_e(digest)}"><div class="line"><span>{_e(_EXPORTS.get(key, key))} ↓</span>
<strong>{int(totals.get(key, 0)):,}</strong></div><small>{_e(f)}</small></a>''')
    summary_link = f'<a class="btn" href="{prefix}summary.json">批次记录</a>'
    if latest:
        summary_link = f'<a class="btn" href="{prefix}index.html">固定批次</a>' + summary_link
    source = {
        "current": "当前转换",
        "merged": "合并去重",
        "hifi-part": "HiFi 分批",
    }.get(summary.get("source"), summary.get("source"))
    errors = summary.get("errors", [])
    body = f"""<div class="line heading"><div><h1>标注总览</h1><p class="note">{_e(source)}　·　{_e(summary.get("time"))}　·　{_e(token)}</p></div>
<div class="actions">{summary_link}<a class="btn primary" href="#files">导出清单 ↓</a></div></div>"""
    body += _metrics(
        [
            ("可用片段", totals.get("accepted", 0)),
            ("可发布子任务", totals.get("subtasks", 0)),
            ("可发布测量", totals.get("measurements", 0)),
            ("可发布动作语义", totals.get("motion_cot", 0)),
        ]
    )
    body += _coverage(rows)
    if errors or summary.get("warnings"):
        body += f"""<details class="panel"><summary class="warn">处理失败 {len(errors)} 条，提醒 {len(summary.get("warnings", []))} 条</summary>"""
        body += (
            _notes(
                [str(e["id"]) + "　" + str(e["error"]) for e in errors]
                + summary.get("warnings", [])
            )
            + "</details>"
        )
    kinds = {x["kind"] for x in rows}
    datasets = sorted({r["id"].split("/")[1] for r in rows if r["id"].count("/") >= 2})
    buttons = [f'<button class="grade" data-filter="">全部 <b>{len(rows):,}</b></button>']
    for key, label in _GRADES.items():
        count = sum(x["grade"] == key for x in rows)
        buttons.append(
            f'<button class="grade" data-filter="{key}"><span class="tag {key}">{key}</span>{label} <b>{count:,}</b></button>'
        )
    body += f"""<section id="library" class="panel"><div class="line"><h2>片段目录</h2>
<small>已处理 {len(rows):,} / {int(summary.get("total", len(rows))):,} 条　·　隔离 {int(totals.get("quarantine", 0)):,} 条</small></div>
<div class="filters"><input id="query" type="search" placeholder="搜索片段 ID 或任务描述" aria-label="搜索片段 ID 或任务描述">
<select id="kind" aria-label="数据来源"><option value="">全部来源</option>{_options((k, v) for k, v in _SOURCE.items() if k in kinds)}</select>
<select id="dataset" aria-label="数据集"><option value="">全部数据集</option>{_options((k, k) for k in datasets)}</select>
<button id="clear">清空筛选</button></div>
<div class="tags" aria-label="等级筛选">{"".join(buttons)}</div>
<div class="sheet"><table><thead><tr><th>标注等级</th><th>片段与任务</th><th>来源</th><th>源质检</th><th>子任务</th><th>测量</th><th>语义</th><th>目标图组</th></tr></thead>
<tbody id="result"></tbody></table>
<template id="records"><table><tbody>{"".join(_row(x, prefix) for x in rows)}</tbody></table></template>
<p id="empty" hidden>没有匹配的片段，请调整筛选条件。</p>
<noscript>请启用本页 JavaScript 以筛选片段，导出清单可直接使用。</noscript></div>
<div class="line"><small id="stats" aria-live="polite"></small><div id="pages"><button id="prev">上一页</button><select id="chooser" aria-label="选择页码"></select><button id="next">下一页</button></div></div>
</section>
<section id="files" class="panel"><div class="line"><h2>导出清单</h2><small>按记录行计数　·　JSONL</small></div><div class="files">{"".join(links)}</div></section>
<details class="panel"><summary>运行信息</summary>
<p>输入批次　{_e(summary.get("batch"))}</p><p>生成模型　{_e(summary.get("model") or "未启用")}　·　核验模型　{_e(summary.get("judge") or "未启用")}</p>
<p>用时　{_e(summary.get("elapsed_s"))} 秒　·　提示词版本　{_e(summary.get("prompt_version"))}</p><p>输入清单 SHA-256　<code>{_e(summary.get("manifest_sha256"))}</code></p></details>"""
    nav = (
        '<a class="label" href="#library">标注目录</a><a href="#files">导出清单</a><small>'
        + ("最新批次" if latest else "归档批次")
        + "</small>"
    )
    home = "../index.html" if latest else "../../../index.html"
    if latest:
        nav = '<a class="label" href="../analysis/index.html#annotation">数据分析</a>' + nav
    _page(folder, "标注总览", body, _OVERVIEW, _TABLE, home=home, nav=nav)


_DETAIL = """
.layout{display:grid;grid-template-columns:minmax(0,1.9fr) minmax(295px,1fr);gap:18px;align-items:start}
.layout .panel{margin-top:0;min-width:0}
.timeline{display:flex;gap:2px;height:28px;margin-top:18px}
.timeline button{min-width:1px;padding:0;display:block;background:#dce3ee;border:none;border-radius:4px;position:relative}
.timeline button.measured{background:#8fb2ff}.timeline button.semantic{background:#3fbfab}
.timeline button[aria-current=true]{background:#285bdf;box-shadow:0 0 0 2px white,0 0 0 4px #285bdf;z-index:1}
.timeline button:hover{background:#446ecf}
.rail{padding:14px 0;border-bottom:1px solid var(--line);margin-bottom:14px}
#window{min-width:120px;flex:1}#task{max-width:100%;text-overflow:ellipsis}
.goal{display:grid;gap:9px;grid-template-columns:repeat(auto-fit,minmax(min(165px,100%),1fr));margin-top:9px}
figure{margin:0;min-width:0}figure img{display:block;width:100%;border-radius:9px;background:#182337;max-height:300px;object-fit:contain}
figcaption{font-size:12px;color:var(--tone);margin-top:4px}
.track{border-top:1px solid var(--line);padding-top:13px;margin-top:13px}
.track input{width:100%;padding:0;accent-color:var(--blue)}
.taskbox{background:#f5f8fe;border-radius:10px;padding:15px;margin:10px 0}
.taskbox h3,.taskbox p{margin-top:4px}
.panel p+p,.panel details{margin-top:8px}
article{border-left:3px solid #96b5fb;padding-left:14px;margin:15px 0}
article.vlm{border-color:#27b4a4}
article h3{margin-bottom:6px}
#events{max-height:330px;overflow:auto}
#events p{border-bottom:1px solid var(--line);padding-bottom:7px}
.strap{margin-top:7px}
hr{border:none;border-top:1px solid var(--line);margin:16px 0}
@media(max-width:850px){.layout{grid-template-columns:minmax(0,1fr);gap:0}.timeline{gap:1px}.rail button{padding-inline:9px}}
"""
_INSPECTOR = """
'use strict';
const by=id=>document.getElementById(id);
const data=JSON.parse(by('data').textContent);
const {motions,tasks,events}=data;
const title=(t,i)=>'子任务 '+(i+1)+'　'+(t.goal||'无核验语义')+'　·　帧 '+t.start+' – '+t.end;
const task=by('task'),win=by('window'),rail=by('rail');
function text(id,v){by(id).textContent=v||''}
function frameList(frames){return frames?.length?'证据帧　'+frames.join('、'):''}
function notes(items){return (items||[]).filter(Boolean).join('　·　')}
tasks.forEach((t,i)=>task.add(new Option(title(t,i),t.id)));
motions.forEach((m,i)=>{
  const label=m.id+'　'+m.start_s.toFixed(2)+' – '+m.end_s.toFixed(2)+' 秒';
  win.add(new Option(label,i));
  const b=document.createElement('button');
  b.style.flexGrow=Math.max(.01,m.end_s-m.start_s);
  b.className=m.publish_semantic?'semantic':m.publish_measurement?'measured':'';
  b.title=label;b.setAttribute('aria-label',label);
  b.addEventListener('click',()=>select(i));
  rail.append(b);
});
function select(index){
  if(index<0||index>=motions.length)return;
  win.selectedIndex=index;
  const m=motions[index],v=m.measurement;
  document.querySelectorAll('video').forEach(video=>{
    const seek=()=>{video.pause();video.currentTime=m.start_s};
    if(video.readyState>=1)seek();else video.onloadedmetadata=seek;
  });
  document.querySelectorAll('.track input').forEach((slider,i)=>{
    const items=data.masks[i];
    const index=items.findIndex(item=>item[0]>=m.start);
    slider.value=index<0?items.length-1:index;
    slider.oninput?.();
  });
  task.value=m.subtask_id;
  const t=tasks[task.selectedIndex];
  const status={verified:'已核验',rejected:'核验未通过',unavailable:'无语义'};
  const outcome={unknown:'结果未知',succeeded:'已成功',failed:'未成功'};
  text('taskstatus',[status[t.status],outcome[t.outcome],t.publish?'可发布':'未发布'].join('　·　'));
  text('tasktitle',t.goal||'未生成可核验的子任务目标');
  text('object',notes([t.object&&'对象　'+t.object,t.criterion&&'完成条件　'+t.criterion]));
  text('verify',t.verification);
  text('proof',frameList(t.evidence_frames));
  text('taskwarn',notes(t.issues));
  let hasGoal=false;
  document.querySelectorAll('[data-goal]').forEach(x=>{x.hidden=x.dataset.goal!==t.id;hasGoal ||= !x.hidden});
  by('noGoal').hidden=hasGoal;
  by('back').disabled=index===0;by('forward').disabled=index===motions.length-1;
  Array.from(rail.children).forEach((b,i)=>b.setAttribute('aria-current',String(i===index)));
  text('range','第 '+(index+1)+' / '+motions.length+' 窗　·　动作帧 ['+m.start+', '+m.end+')');
  text('measurement',v.text||'该区间无有效测量');
  text('ref',({episode_right_anchor:'首个有效右手坐标系',source_native:'源坐标系',joint_space:'关节空间',none:'无参考系'}[v.reference_frame]||v.reference_frame)+'　·　'+(m.publish_measurement?'可发布':'未发布'));
  text('mwarn',notes(v.issues));
  text('metrics',JSON.stringify(v.hands,null,2));
  by('numbers').hidden=!v.valid;
  const sem=m.semantic;
  text('semstatus',m.publish_semantic?'可发布':sem?'未发布':'无核验语义');
  text('semproof',frameList(sem?.evidence_frames));
  text('rejection',m.rejection);
  const box=by('sem');box.replaceChildren();
  if(sem)for(const [k,label] of Object.entries({relation:'初始关系',left:'左手',right:'右手',coordination:'协作',effect:'预期变化',contact:'接触'})){
    const p=document.createElement('p'), raw=sem.description[k];
    p.textContent=label+'　'+(k==='contact'?({visible:'画面可见',unknown:'未知',none:'未见接触'}[raw]||raw):raw);
    box.append(p);
  }
  const ev=by('events');ev.replaceChildren();
  const matches=events.filter(e=>m.start<=e.frame&&e.frame<=m.end);
  text('eventcount','区间候选事件　'+matches.length);
  for(const e of matches){
    const p=document.createElement('p');
    p.textContent='帧 '+e.frame+'　'+e.source+'　·　'+e.reason+'　·　权重 '+Number(e.score).toFixed(2);
    ev.append(p);
  }
}
by('back').onclick=()=>select(win.selectedIndex-1);
by('forward').onclick=()=>select(win.selectedIndex+1);
task.onchange=()=>select(motions.findIndex(m=>m.subtask_id===task.value));
win.onchange=()=>select(win.selectedIndex);
if(motions.length)select(0);
document.querySelectorAll('.track').forEach((card,i)=>{
  const slider=card.querySelector('input'), preview=card.querySelector('img'),link=card.querySelector('a');
  function show(){
    const [f,path,area]=data.masks[i][Number(slider.value)];
    preview.src=link.href=path;
    card.querySelector('figcaption').textContent='帧 '+f+'　·　掩码面积 '+area+' 像素';
  }
  slider.oninput=show;show();
});
"""


def _images(r, masks):
    html = '<section class="panel"><h2>子目标图像</h2><p class="note" id="noGoal">该子任务无同步图像</p>'
    for g in r.get("goals", []):
        label = "可发布" if g.get("publish") else "仅终点观测"
        html += f'<div hidden data-goal="{_e(g["subtask_id"])}"><p class="note">帧 {int(g["frame"])}　·　{label}</p><div class="goal">'
        for cam, path in g["images"].items():
            href = _path(path)
            html += f'''<figure><a href="{href}" target="_blank" rel="noopener"><img loading="lazy" alt="{_e(cam)} 终点画面" src="{href}"></a><figcaption>{_e(cam)}</figcaption></figure>'''
        html += "</div></div>"
    html += '</section><section class="panel"><h2>候选掩码</h2><small>拖动滑块查看已观测帧，未确认物体身份。</small>'
    for cam, out in r.get("tracking", {}).items():
        for obj in out.get("tracks", []):
            obs = obj["observations"]
            if not obs:
                continue
            masks.append(
                [
                    [
                        int(x["frame"]),
                        _path("objects/" + cam + "/" + x["mask"]),
                        int(x["area"]),
                    ]
                    for x in obs
                ]
            )
            label = _e(obj["label"])
            html += f'''<div class="track"><h3>{label}　<small>{_e(obj["id"])}</small></h3>
<p class="note">{_e(cam)}　·　{_e(out["backend"])}　·　覆盖 {float(obj["coverage"]):.1%}</p>
<figure class="strap"><a target="_blank" rel="noopener"><img loading="lazy" alt="{label} 候选掩码"></a><figcaption></figcaption></figure>
<input type="range" min="0" max="{len(obs) - 1}" value="0" aria-label="浏览 {label} 掩码帧"></div>'''
    if not masks:
        html += '<p class="note">没有可展示的候选区域</p>'
    return html + "</section>"


def _replay(folder, unit, r):
    if not r["cameras"] or not unit:
        return ""
    from ..storage import VIDEO

    source = Path(folder).resolve().parents[6]
    html = ""
    for camera in r["cameras"]:
        name = VIDEO.format(video_key="observation.images." + camera, chunk_index=0, file_index=0)
        path = _path(unit + "/" + name)
        if not (source / path).is_file():
            continue
        html += f'<video controls muted playsinline preload="metadata" style="width:100%;border-radius:10px;margin-top:10px" src="../../../../../../../{path}"></video><small>{_e(camera)}</small>'
    return (
        '<section class="panel"><h2>源视频</h2><p class="note">选择运动窗口定位片段起点</p>'
        + html
        + "</section>"
        if html
        else ""
    )


def write_detail(folder, r, *, unit=None):
    home = "../../../../index.html"
    title = r["episode_id"]
    c = r["counts"]
    body = f"""<div class="line heading"><div><h1>{_e(title)}</h1><p>{_e(r.get("task") or "未提供任务描述")}</p></div>
<div class="actions"><a class="btn" href="record.json">完整记录</a><a class="btn" href="checksums.json">文件校验</a></div></div>
<div class="line"><div class="tags">{_badge(r["grade"], _GRADES)}<span>源质检</span>{_badge(r["source_status"], _STATUS)}<span class="tag">{_e(r.get("domain_annotation", {}).get("mode", "未分域"))}</span></div>
<small>{int(r["frames"]):,} 帧　·　{float(r["fps"]):g} Hz　·　{len(r["cameras"])} 个视角　·　{_e(r.get("license"))}</small></div>"""
    body += _metrics(
        [
            ("运动窗口", c["motion"]),
            ("可发布子任务", c["subtasks"]),
            ("可发布测量", c["measurements"]),
            ("可发布动作语义", c["semantic"]),
        ]
    )
    masks = []
    right = _replay(folder, unit, r) + _images(r, masks)
    body += """<div class="layout"><div><section class="panel"><div class="line"><h2>子任务与运动时间线</h2><select id="task" aria-label="选择子任务"></select></div>
<div class="taskbox"><small id="taskstatus"></small><h3 id="tasktitle"></h3><p id="object"></p><p id="verify"></p><p class="note" id="proof"></p><p class="warn" id="taskwarn"></p></div>
<div class="line"><small id="range"></small><div class="tags"><span class="tag ok">有语义</span><span class="tag A">有测量</span><span class="tag">未发布</span></div></div>
<div class="timeline" id="rail" role="group" aria-label="按时间选取运动窗口"></div>
<div class="actions rail"><button id="back">上一窗</button><select id="window" aria-label="运动窗口"></select><button id="forward">下一窗</button></div>
<article><div class="line"><h3>运动测量</h3><small id="ref"></small></div><p id="measurement" aria-live="polite"></p><p class="warn" id="mwarn"></p>
<details id="numbers"><summary>按手查看数值</summary><pre id="metrics"></pre></details></article>
<article class="vlm"><div class="line"><h3>动作语义</h3><small id="semstatus"></small></div><div id="sem"></div><p class="note" id="semproof"></p><p class="warn" id="rejection"></p></article>
<hr><details><summary id="eventcount">区间候选事件</summary><div id="events"></div></details></section>"""
    if r.get("inference"):
        labels = {
            "subtask": "子任务提议",
            "motion": "Motion CoT 提议",
            "verify": "视觉核验",
            "verify_goal": "子任务独立核验",
            "review_goal": "子任务补充证据",
            "review_action": "动作补充证据",
            "retry_motion": "运动重试",
            "retry_subtask": "切分重试",
        }
        body += '<details class="panel"><summary>模型提议与核验记录 · 仅供诊断</summary><p class="note">按发生顺序记录。包含未通过的字段，请使用已发布清单训练。</p>'
        for item in r["inference"]:
            frames = item.get("frames", [])
            span = (
                f"帧 {min(frames)} – {max(frames)}" if frames else " · ".join(item.get("ids", []))
            )
            name = labels.get(item["stage"], item["stage"])
            body += _raw(f"{name}　{span}　·　第 {1 + item['attempt']} 次", item)
        body += "</details>"
    contacts = r.get("contacts", [])
    n = sum(x.get("evidence") == "sensor" for x in contacts)
    body += f'<section class="panel"><div class="line"><h2>接触证据</h2><small>传感器 {n} 条　·　候选 {len(contacts) - n} 条</small></div>'
    if not contacts:
        body += '<p class="note">未记录接触证据或夹爪收拢候选</p>'
    for x in contacts:
        source = {
            "sensor": "传感器接触",
            "closure_only": "仅夹爪收拢",
            "projection_candidate": "投影候选",
        }.get(x["evidence"], x["evidence"])
        side = {"left": "左手", "right": "右手", "single": "单臂"}.get(x["side"], x["side"])
        body += _raw(f"帧 {x['frame']}　·　{side}　·　{source}", x)
    body += '</section><section class="panel"><h2>质检与限制</h2>'
    body += _notes(r.get("issues", []) + r.get("source_issues", []))
    body += f'<p class="note">{_e(" · ".join(r.get("checks", [])))}</p></section></div><aside>{right}</aside></div>'
    data = dict(motions=r["motions"], tasks=r["subtasks"], events=r["events"], masks=masks)
    body += f'<script type="application/json" id="data">{_payload(data)}</script>'
    nav = f'<a class="label" href="{home}">← 批次总览</a><small>片段证据</small>'
    _page(folder, title, body, _DETAIL, _INSPECTOR, home, nav)
