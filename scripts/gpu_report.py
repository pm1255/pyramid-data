"""Build an offline replay of a committed annotation run. No model or server required."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from tempfile import NamedTemporaryFile
from pathlib import Path
from urllib.parse import quote


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "workspace"


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or Path(relative).is_absolute():
        raise ValueError(f"文件路径越界 {relative}")
    return path


def check(path, expected):
    with path.open("rb") as fh:
        if hashlib.file_digest(fh, "sha256").hexdigest() != expected:
            raise ValueError(f"文件摘要不符 {path.name}")
    return path


def read(path, expected):
    return json.loads(check(path, expected).read_bytes())


def media(folder, name, expected, output, suffix):
    if Path(name).suffix.lower() != suffix:
        raise ValueError("媒体格式错误")
    path = check(inside(folder, name), expected)
    return quote(os.path.relpath(path, output), safe="/")


def cameras(root, evidence, output, row, record, folder, artifacts):
    unit = inside(root, row["unit"])
    if not unit.as_posix().endswith("/units/" + row["id"]):
        raise ValueError("源片段路径不符")
    checks = read(inside(unit, "checksums.json"), record["source_checksums"])
    quality = read(inside(unit, "quality.json"), record["quality_sha256"])
    if quality["id"] != row["id"] or quality["status"] != record["source_status"]:
        raise ValueError("源质检状态不符")
    extra = {}
    if record.get("sidecar_sha256"):
        saved = read(inside(folder, "evidence.json"), artifacts["evidence.json"])
        original = inside(evidence, row["id"] + ".json")
        if original.exists() and read(original, record["sidecar_sha256"]) != saved:
            raise ValueError("外部证据已改变")
        if saved["episode_id"] != row["id"] or saved["data_sha256"] != record["data_sha256"]:
            raise ValueError("外部证据与源轨迹不符")
        extra = saved.get("cameras", {})
    videos = {}
    for name in record["cameras"]:
        if not re.fullmatch(r"[\w][\w.-]{0,119}", name):
            raise ValueError("相机名无效")
        native = f"videos/observation.images.{name}/chunk-000/file-000.mp4"
        if native in checks and name not in extra:
            videos[name] = media(unit, native, checks[native], output, ".mp4")
        elif name in extra and native not in checks:
            item = extra[name]
            videos[name] = media(evidence, item["file"], item["sha256"], output, ".mp4")
        else:
            raise ValueError(f"相机来源缺失或不唯一 {name}")
    return videos


def publication_index(batch, summary, ids):
    """Match the record against each official JSONL channel, including interval boundaries."""
    channels = {}
    for name in ("subtasks", "motion_cot", "measurements", "goals"):
        file = name + ".jsonl"
        rows = {}
        with check(inside(batch, file), summary["files"][file]).open("rb") as stream:
            for line in stream:
                item = json.loads(line)
                if item["episode_id"] in ids:
                    key = (item["episode_id"], item["subtask_id" if name == "goals" else "id"])
                    if key in rows:
                        raise ValueError("导出项重复")
                    rows[key] = item
        channels[name] = rows
    return channels


def reason(issue):
    """Avoid rendering raw model findings, which may repeat a rejected proposal."""
    if not issue:
        return "没有通过复核的标签"
    if "Connection" in issue or "timeout" in issue.lower() or "中断" in issue:
        return "推理服务中断，未完成核验"
    for fragment, label in (
        ("夹爪", "夹爪开合与动作描述不一致"),
        ("保持静止", "静止描述与动作或实测不符"),
        ("配合", "双手配合缺少动作证据"),
        ("单手操作", "单手操作与双手动作矛盾"),
        ("主导手", "主导手缺少动作证据"),
        ("双手均", "双手动作均缺少依据"),
        ("父任务对象", "相邻阶段的操作对象不一致"),
        ("父任务", "所属子任务未通过核验"),
        ("子任务证据不足", "子任务缺少可核实的视觉证据"),
        ("缺少同步视频", "缺少同步视频"),
        ("重复", "模型重复输出"),
        ("遮挡", "画面遮挡，证据不足"),
        ("枚举", "模型输出不符合动作词表"),
    ):
        if issue.startswith(fragment) or (fragment in issue and len(issue) < 32):
            return label
    return "视觉证据或模型输出未通过核验"


def compact_episode(row, record, exports, videos, folder, artifacts, output):
    isolated = record["source_status"] != "pass"
    allowed = not isolated and record["grade"] in ("S", "A", "B", "C")
    eid = row["id"]

    def published(channel, key, item):
        exported = exports[channel].get((eid, key))
        return (
            allowed and exported is not None
            and exported["data_sha256"] == record["data_sha256"]
            and exported["path"] == row["path"]
            and all(exported.get(field) == value for field, value in item.items())
        )

    tasks = {}
    for t in record["subtasks"]:
        tid = t["id"]
        task = dict(id=tid, a=t["start"], b=t["end"])
        if t["publish"] is True and t["status"] == "verified" and published("subtasks", tid, t):
            task.update({k: t.get(k) for k in ("goal", "object", "criterion", "outcome")})
            task["proof"] = t["evidence_frames"]
        else:
            task["reason"] = "来源隔离" if isolated else reason(next(iter(t.get("issues", [])), ""))
            task["rejected"] = not isolated and t["status"] == "rejected"
        tasks[tid] = task

    for g in record["goals"]:
        tid = g["subtask_id"]
        task = tasks[tid]
        if (
            task.get("outcome") == "succeeded" and g["publish"] is True
            and task["b"] == g["frame"] and published("goals", tid, g)
        ):
            task["images"] = {
                cam: media(folder, path, artifacts[path], output, ".jpg")
                for cam, path in g["images"].items()
            }

    motions = []
    for x in record["motions"]:
        task = tasks[x["subtask_id"]]
        mid = x["id"]
        m = dict(id=mid, a=x["start"], b=x["end"], parent=task["id"])
        measured = {k: x[k] for k in ("id", "start", "end", "measurement")}
        label = {k: x[k] for k in ("id", "start", "end", "semantic", "subtask_id")}
        sem = x["semantic"]
        if (
            task.get("goal") and x["publish_semantic"] is True
            and sem and sem["status"] == "verified" and not x.get("rejection")
            and published("motion_cot", mid, label)
        ):
            m["action"] = {k: sem["description"][k] for k in (
                "relation", "left", "right", "effect", "coordination", "contact"
            )}
            m["proof"] = sem["evidence_frames"]
        elif isolated:
            m["reason"] = "源质检未通过，所有标注均隔离"
        elif x.get("rejection") or "reason" not in task:
            m["reason"] = reason(x.get("rejection"))
        else:
            m["reason"] = task["reason"]
        if not isolated and "action" not in m:
            m["rejected"] = bool(x.get("rejection") or task.get("rejected"))
        if (
            x["publish_measurement"] is True and x["measurement"]["valid"]
            and published("measurements", mid, measured)
        ):
            m["measure"] = x["measurement"]["text"]
        motions.append(m)
    if not motions or not tasks or not (math.isfinite(record["fps"]) and record["fps"] > 0):
        raise ValueError("缺少有效的片段时间轴")
    return dict(
        id=eid, kind=record["kind"], instruction=record["task"], grade=record["grade"],
        isolated=isolated, source=record["source_status"],
        gripper_issue="gripper" in record.get("source_issues", []),
        fps=record["fps"], frames=record["frames"], videos=videos,
        tasks=list(tasks.values()), motions=motions,
    )


def collect(root=DEFAULT_ROOT, token=None):
    root = Path(root).resolve()
    annotations = inside(root, "annotations")
    marker = json.loads(inside(annotations, "current.json").read_bytes()) if token is None else None
    if marker:
        token = marker["token"]
    if not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{7}", token or ""):
        raise ValueError("标注批次号无效")
    batch = inside(annotations, "runs/" + token)
    output = inside(root, "gpu/" + token)
    summary_file = inside(batch, "summary.json")
    summary = read(summary_file, marker["summary_sha256"]) if marker else json.loads(summary_file.read_bytes())
    if summary["token"] != token:
        raise ValueError("标注批次号不符")
    evidence = (root.parent / "evidence").resolve()
    candidates = []
    for row in summary["rows"]:
        # goal_images saves one observed endpoint per subtask, even for rejected clips.
        if not row["counts"]["goals"]:
            continue
        if row["path"] != "units/" + row["id"]:
            raise ValueError("标注片段路径无效")
        folder = inside(batch, row["path"])
        artifacts = read(inside(folder, "checksums.json"), row["checksums"])
        record = read(inside(folder, "record.json"), artifacts["record.json"])
        if (
            record["episode_id"] != row["id"] or record["grade"] != row["grade"]
            or record["source_status"] != row["source_status"] or not record["cameras"]
        ):
            raise ValueError("标注片段与汇总不符")
        candidates.append((row, record, folder, artifacts))
    if not candidates:
        raise ValueError("当前批次没有带视频的片段")
    exports = publication_index(batch, summary, {row["id"] for row, *_ in candidates})
    clips = []
    for row, record, folder, artifacts in candidates:
        videos = cameras(root, evidence, output, row, record, folder, artifacts)
        clips.append(compact_episode(row, record, exports, videos, folder, artifacts, output))
    return dict(
        token=token, preview=marker is None, time=summary["time"],
        model=summary["model"], judge=summary["judge"], prompt=summary["prompt_version"],
        clips=clips,
    )


def build(root=DEFAULT_ROOT, token=None):
    data = collect(root, token)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    html = PAGE.replace("__DATA__", payload.replace("<", "\\u003c"))
    output = inside(Path(root).resolve(), "gpu/" + data["token"])
    output.mkdir(parents=True, exist_ok=True)
    page = output / "index.html"
    with NamedTemporaryFile(mode="w", dir=output, encoding="utf-8", delete=False) as temporary:
        temporary.write(html)
    Path(temporary.name).replace(page)
    return page


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; media-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>具身数据 · 视频标注回放</title>
<style>
:root{--ink:#14283c;--muted:#53677a;--line:#dde5ec;--mint:#007361;--soft:#e1f4ef;--amber:#935206;--peach:#fff1d8;--red:#a22f46;--rose:#fce7ec}
*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
button,input,select{font:inherit;color:inherit}button,select{cursor:pointer}button{border:1px solid var(--line);border-radius:7px;background:white;padding:5px 10px}
button:hover,select:hover{border-color:#5885a0}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #4faeb5;outline-offset:2px}
h1,h2,h3,p{margin:0}h1{font-size:21px;letter-spacing:1px}h2{font-size:17px}h3{font-size:15px}small,.small{font-size:12px;color:var(--muted)}.mono{font-family:ui-monospace,SFMono-Regular,monospace;font-size:12px}
header{background:#12283e;color:white;border-bottom:3px solid #4bceac}
.wrap{width:min(1530px,96vw);margin:auto}.row{display:flex;align-items:center;gap:9px;flex-wrap:wrap}.between{justify-content:space-between}
header .wrap{padding:16px 0}header small{color:#b6cbdc}.icon{display:flex;width:35px;height:35px;align-items:center;justify-content:center;background:#20485c;border-radius:10px;color:#74e7c6}
#models{text-align:right;font-size:12px;color:#dfe9f2}#state{font-size:12px;border-radius:6px;background:#225144;color:#bcfbe8;padding:3px 8px}#state.preview{background:#68411c;color:#ffedcd}
.metrics{display:grid;grid-template-columns:repeat(5,1fr);padding:15px 3px}.metric{border-left:1px solid #d8e1e8;padding:0 1.5vw}
.metric:first-child{border:none;padding:0}.metric span{color:var(--muted);font-size:12px}.metric b{font-weight:670;font-size:25px;line-height:1.2;margin-right:5px}.metric em{font-size:12px;color:var(--muted);font-style:normal}
main{display:grid;grid-template-columns:225px minmax(420px,1.52fr) minmax(320px,1fr);gap:14px;align-items:start}
.panel{background:white;border:1px solid var(--line);border-radius:14px;box-shadow:0 3px 8px #23476a06;overflow:hidden}
.pad{padding:15px}.section{padding:14px 16px}.section+.section{border-top:1px solid var(--line)}
#list{display:grid;padding:0 7px 7px;gap:3px}.episode{display:block;text-align:left;padding:9px 10px;border:1px solid transparent;border-radius:9px;background:#fff}
.episode[aria-current=true]{background:#eaf4f5;border-color:#6fadac;box-shadow:inset 3px 0 #128276}.episode b{font-size:14px;display:block;margin:4px 0 1px}
.badge{font-size:11px;line-height:1.6;display:inline-block;padding:1px 7px;border-radius:5px;background:#edf2f7;color:#41566c;font-weight:600}
.good{background:var(--soft);color:var(--mint)}.bad{background:var(--peach);color:var(--amber)}.isolated{background:var(--rose);color:var(--red)}.blue{background:#e6effe;color:#234d93}
#title{margin:4px 0;line-height:1.35;word-break:break-word}select{padding:4px 7px;border:1px solid var(--line);border-radius:6px;background:white;font-size:12px;max-width:160px}
.screen{position:relative;background:#091725;display:grid;place-items:center}video{display:block;width:100%;height:clamp(280px,41vh,485px);object-fit:contain}
#error{color:#f0f3fa;position:absolute;width:90%;text-align:center;background:#112d45e6;border-radius:12px;padding:12px}#error a{color:#7decdb}
.tools{display:flex;gap:5px;align-items:center;flex-wrap:wrap;padding:11px 13px}.tools button{padding:4px 9px}.tools button:first-child{background:#17394f;color:white;min-width:52px}
#scrub{width:100%;margin:0;accent-color:#128276;cursor:pointer}#frame{border:1px solid var(--line);width:72px;border-radius:5px;padding:4px;line-height:1.2}
#line{border-top:1px solid var(--line);padding:11px 15px 14px}
.lane{display:grid;grid-template-columns:58px 1fr;align-items:center;gap:3px;margin:6px 0}
.track{display:flex;gap:0;height:20px;position:relative;background:#eef2f7;border-radius:5px}
.track button{padding:0;border:0;border-right:1px solid white;border-radius:0;min-width:0;overflow:hidden;height:100%}
.track button:first-child{border-radius:5px 0 0 5px}.track button:last-child{border-radius:0 5px 5px 0}
.track button:hover,.track button.sel{box-shadow:inset 0 0 0 2px #112b45}
.track .good{background:#3eb798}.track .bad{background:#edc27c}.track .isolated{background:#d88899}.track .blue{background:#6c9fdf}.track .empty{background:#dce4eb}
.track:after{content:"";position:absolute;left:var(--pos,0);top:-2px;height:24px;border-left:2px solid #12283e;pointer-events:none}
#ranges{display:flex;gap:4px;overflow:auto;padding:7px 1px 9px}
#ranges button{font-size:12px;flex-shrink:0;padding:5px 8px;border:1px solid transparent;line-height:1.55;text-align:left}
#ranges button[aria-current=true]{border-color:#163e51;box-shadow:inset 0 0 0 1px #163e51}
#isolation{margin-top:9px;padding:8px 11px;border-radius:7px;font-size:13px}
#side{overflow-wrap:anywhere}#side h2{margin:8px 0}#side dl{display:grid;grid-template-columns:62px 1fr;gap:6px;margin:9px 0 0}
dt{color:var(--muted);font-size:13px}dd{margin:0}#side p{margin-top:8px}.jump{padding:2px 6px;font:12px/1.5 ui-monospace,monospace}
#side .row{gap:5px}.hands{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin:10px 0}
.hand{border:1px solid #d7e9e5;border-radius:9px;background:#f6fbfa;padding:8px 10px}.hand b{display:block;font-size:16px;color:#105a51}
.notice{padding:9px 11px;border-radius:7px;font-size:13px;line-height:1.6}.metrictext{font-size:13px;line-height:1.8}
#side img{display:block;max-height:145px;max-width:100%;margin:8px auto 0;border-radius:7px;object-fit:contain}
#breakdown{display:grid;grid-template-columns:repeat(auto-fit,minmax(184px,1fr));gap:10px;margin:14px 0}
#breakdown div{padding:10px 15px;border-radius:10px;border:1px solid var(--line);background:white;font-size:13px}
footer{padding:0 0 24px;font-size:12px;color:var(--muted)}[hidden]{display:none!important}
@media(max-width:1100px){main{grid-template-columns:minmax(0,1.45fr) minmax(290px,1fr)}nav{grid-column:1/-1}nav .pad{display:none}#list{display:flex;overflow:auto;padding:7px}.episode{flex:0 0 180px}}
@media(max-width:740px){.wrap{width:94vw}main{display:flex;flex-direction:column;gap:10px}.panel{width:100%}.metrics{display:flex;flex-wrap:wrap;gap:12px}.metric{padding-left:10px}.metric b{font-size:21px}.metric em{display:block}video{height:33vh}#models{text-align:left}.section{padding:13px}#breakdown{grid-template-columns:1fr}.tools{gap:4px}}
</style></head>
<body><header><div class="wrap row between">
<div class="row"><div class="icon"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"><path d="m3 7 9-5 9 5-9 5zM3 12l9 5 9-5M3 17l9 5 9-5"/></svg></div>
<h1>具身标注回放</h1><span id="state"></span></div><div id="models"></div></div></header>
<div class="wrap">
<div class="metrics" id="metrics"></div>
<main>
<nav class="panel"><div class="row between pad"><h3>视频片段</h3><small>按采集指令</small></div><div id="list"></div></nav>
<article class="panel">
<div class="section">
<div class="row between"><small id="source"></small><select id="cam" aria-label="视频视角"></select></div>
<h2 id="title"></h2><small id="fps"></small><div id="isolation" class="isolated" hidden></div></div>
<div class="screen"><video muted playsinline preload="metadata" id="video"></video><div id="error" hidden>当前浏览器无法解码此视频，可用 Chrome 播放原片。<br><a id="original">打开本地视频</a></div></div>
<div class="tools"><input type="range" id="scrub" min="0" value="0" step="1" aria-label="视频帧位置">
<button id="play">播放</button><button id="back" title="上一帧">−1</button><button id="forward" title="下一帧">+1</button>
<input type="number" id="frame" min="0" step="1" value="0" aria-label="定位到指定帧"><span id="timer" class="mono"></span>
<select id="speed" aria-label="播放速度" style="margin-left:auto"><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="1.5">1.5×</option></select>
<button id="full" title="全屏">全屏</button></div>
<div id="line">
<div class="row between"><h3>区间定位</h3><small>点击色块跳转 · 帧号从 0 开始</small></div>
<div id="lanes"></div><div id="ranges"></div>
<div class="row"><span class="badge good">已发布</span><span class="badge bad">未发布</span><span class="badge blue">实测已发布</span><span class="badge isolated">来源隔离</span><small>灰色表示无可发布测量</small></div>
</div></article>
<aside class="panel" id="side"></aside>
</main>
<div id="breakdown"></div><p id="rejected" class="small"></p>
<footer><div id="batch" class="mono"></div><p>统计仅含本批有视频的片段。子任务、动作语义与实测独立质检，只有已发布的结果可见。视觉接触表示画面判断，不代表力传感器确认。</p></footer>
</div>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id),data=JSON.parse($('data').textContent),clips=data.clips,video=$('video');
const names={umi:'UMI',ego:'Ego',sim:'仿真',robot:'真机'};
const outcomes={unknown:'结果未知',succeeded:'达成',failed:'未达成'};
const contacts={visible:'可见接触',unknown:'不可确定',none:'明确分离'};
const caption={
 'Take the disposable food container out of the microwave.':'从微波炉取出餐盒',
 'Replace and open the tissue box.':'更换并打开纸巾盒',
 'Roll up the towel.':'卷起毛巾',
 'Pick up the disposable food container from the table.':'拿起桌上的餐盒',
 'Push the detergent drawer closed.':'推合洗涤剂抽屉',
 'Pick up the cube with the right arm and transfer it to the left arm.':'双臂交接方块',
 'Home/put misc items into cabinet':'将物品放入柜中',
 'Home/use microwave':'使用微波炉'
};
function el(tag,text='',cls=''){let node=document.createElement(tag);node.className=cls;node.textContent=text;return node}
function row(...nodes){const x=el('div','','row');x.append(...nodes);return x}
function button(label,fn,cls=''){const b=el('button',label,cls);b.onclick=fn;return b}
function badge(text,style=''){return el('span',text,'badge '+style)}
function total(c,key,group='motions'){return c[group].filter(x=>x[key]).length}
function summary(all){
 const sum=k=>all.reduce((n,c)=>n+total(c,k,['goal','images'].includes(k)?'tasks':'motions'),0);
 return {tasks:all.flatMap(c=>c.tasks).length,windows:all.flatMap(c=>c.motions).length,ok:sum('goal'),sem:sum('action'),measure:sum('measure'),goals:sum('images'),isolated:all.filter(c=>c.isolated).length};
}
const totals=summary(clips);
const windows=clips.flatMap(c=>c.motions),rejected=windows.filter(m=>m.rejected).length;
const isolated=clips.filter(c=>c.isolated).flatMap(c=>c.motions).length;
$('rejected').textContent='动作区间共 '+windows.length+' 段　·　已发布 '+totals.sem+'　·　拒绝 '+rejected+'　·　其他未发布 '+(windows.length-totals.sem-rejected-isolated)+'　·　来源隔离 '+isolated;
$('state').textContent=data.preview?'指定批次预览 · 非默认结果':'正式批次';
$('state').classList.toggle('preview',data.preview);
$('models').append(el('div','生成  '+(data.model||'未启用')+'  ·  复核  '+(data.judge||'未启用')),el('small',data.time.slice(0,16).replace('T',' ')+'   /   '+data.prompt));
$('batch').textContent='批次  '+data.token+'   ·   本地视频已核对 SHA-256';
[
 ['视频片段',clips.length,totals.isolated+' 条来源隔离'],
 ['已发布子任务',totals.ok,'/ '+totals.tasks+' 段'],
 ['已发布 Motion CoT',totals.sem,'/ '+totals.windows+' 段'],
 ['已发布运动实测',totals.measure,'段'],
 ['成功目标图',totals.goals,'组']
].forEach(([title,n,unit])=>{
 let box=el('div','','metric');box.append(el('span',title),el('br'),el('b',n),el('em',unit));$('metrics').append(box)
});
for(const kind of new Set(clips.map(c=>c.kind))){
 const group=clips.filter(c=>c.kind===kind),s=summary(group);
 const node=el('div');node.append(el('b',(names[kind]||kind)+' · '+group.length+' 条'),el('span','　子任务 '+s.ok+'/'+s.tasks+'　动作 '+s.sem+'/'+s.windows+'　实测 '+s.measure));
 $('breakdown').append(node)
}
let clip,frame=0,selected,buttons=[],tracks=[],requested=null;
function style(x,key){return clip.isolated?'isolated':x[key]?(key==='measure'?'blue':'good'):(key==='measure'?'empty':'bad')}
function spans(x){return 'F'+x.a+'–'+x.b}
function state(x,key){return clip.isolated?'来源隔离':x[key]?'已发布':key!=='measure'&&x.rejected?'已拒绝':'未发布'}
function frameButton(n){return button('F'+n,()=>seek(n),'jump')}
function section(index,title,x,key){
 const s=el('section','','section'),header=row(el('h3',index+'　'+title),badge(state(x,key),style(x,key)),button(spans(x),()=>seek(x.a),'jump'));
 header.classList.add('between');s.append(header);$('side').append(s);return s
}
function details(parent,fields){
 const dl=el('dl');
 for(const [k,v] of fields)if(v){dl.append(el('dt',k),el('dd',v))}
 parent.append(dl)
}
function evidence(parent,proof){
 const keys=Array.from(new Set([proof[0],proof[Math.floor(proof.length/2)],proof[proof.length-1]]));
 const bar=row(el('small','证据帧'),...keys.map(frameButton));bar.style.marginTop='10px';parent.append(bar)
}
function show(m){
 selected=m;
 const t=clip.tasks.find(x=>x.id===m.parent);
 $('side').replaceChildren();
 let s=section('01','子任务',t,'goal');
 if(t.goal){
   s.append(el('h2',t.goal));
   details(s,[['操作对象',t.object],['完成条件',t.criterion],['实际结果',outcomes[t.outcome]]]);
   evidence(s,t.proof);
   if(t.images&&t.images[$('cam').value]){
     const pic=el('img');pic.src=t.images[$('cam').value];pic.alt='已核验成功的末帧';
     const goal=button('目标图 · F'+t.b,()=>seek(t.b));goal.append(pic);goal.style.marginTop='9px';s.append(goal)
   }
 }else s.append(el('p',t.reason,'notice '+style(t,'goal')));
 s=section('02','Motion CoT',m,'action');
 const a=m.action;
 if(a){
   let hands=el('div','','hands');
   for(const [key,name] of [['left','左手'],['right','右手']]){
     const h=el('div','','hand');h.append(el('small',name),el('b',a[key]));hands.append(h)
   }
   s.append(hands);details(s,[['起始关系',a.relation],['双手配合',a.coordination],['视觉接触',contacts[a.contact]],['预期改变',a.effect]]);evidence(s,m.proof)
 }else s.append(el('p',m.reason,'notice '+style(m,'action')));
 const idx=clip.motions.indexOf(m);
 const controls=row(button('上一段',()=>seek(clip.motions[idx-1].a)),el('small',(idx+1)+' / '+clip.motions.length),button('下一段',()=>seek(clip.motions[idx+1].a)));
 controls.firstChild.disabled=idx===0;controls.lastChild.disabled=idx===clip.motions.length-1;controls.classList.add('between');controls.style.marginTop='12px';s.append(controls);
 s=section('03','运动实测',m,'measure');
 s.append(el('p',m.measure||(clip.isolated?'源质检未通过。':clip.kind==='ego'?'仅有第一视角视频，未推算手部三维轨迹。':'此区间没有通过质检的运动测量。'),'metrictext'));
 buttons.forEach((b,i)=>b.setAttribute('aria-current',i===idx));
 const bar=$('ranges'),item=buttons[idx];
 if(item.offsetLeft-bar.offsetLeft<bar.scrollLeft || item.offsetLeft-bar.offsetLeft+item.offsetWidth>bar.scrollLeft+bar.clientWidth)
   bar.scrollLeft=item.offsetLeft-bar.offsetLeft-bar.clientWidth/2;
 tracks.forEach(([node,x])=>node.classList.toggle('sel',x===m||x===t));
}
function paint(n){
 frame=Math.max(0,Math.min(clip.frames-1,Math.round(n)));
 $('scrub').value=frame;
 if(document.activeElement!==$('frame'))$('frame').value=frame;
 $('timer').textContent='/ '+(clip.frames-1)+'  ·  '+(frame/clip.fps).toFixed(2)+' s';
 $('line').style.setProperty('--pos',(frame/(clip.frames-1)*100)+'%');
 const m=clip.motions.find(x=>x.a<=frame&&frame<x.b)||clip.motions[clip.motions.length-1];
 if(m!==selected)show(m)
}
function seek(n){
 video.pause();paint(n);requested=frame;
 if(video.readyState>=1)video.currentTime=(frame+.1)/clip.fps
}
function camera(){
 requested=frame;video.pause();$('error').hidden=true;
 const src=clip.videos[$('cam').value];$('original').href=src;video.src=src;
 video.playbackRate=Number($('speed').value);if(selected)show(selected);
}
function lane(name,items,key){
 const strip=el('div','','track');
 items.forEach(x=>{
   const b=button('',()=>seek(x.a),style(x,key));b.style.flex=String(x.b-x.a);
   b.title=name+' · '+spans(x)+' · '+state(x,key);b.setAttribute('aria-label',b.title);strip.append(b);tracks.push([b,x])
 });
 const lane=el('div','','lane');lane.append(el('small',name),strip);$('lanes').append(lane)
}
function openClip(i){
 clip=clips[i];selected=null;tracks=[];video.pause();
 Array.from($('list').children).forEach((b,k)=>b.setAttribute('aria-current',i===k));
 $('source').textContent=(names[clip.kind]||clip.kind)+'   /   '+clip.id.split('/').slice(1).join(' · ');
 $('title').textContent='采集指令 · '+(clip.instruction||'未提供');
 $('fps').textContent=clip.frames+' 帧　'+clip.fps+' fps　'+(clip.frames/clip.fps).toFixed(2)+' 秒　'+(clip.isolated?'源质检未通过':'源质检通过')+'　等级 '+clip.grade;
 $('isolation').hidden=!clip.isolated;
 $('isolation').textContent='来源隔离 · '+(clip.gripper_issue?'夹爪数据待复核。':'源数据未通过质检。')+'仅供查看原片，所有标签均未发布。';
 $('cam').replaceChildren(...Object.keys(clip.videos).map(k=>new Option('视角 · '+k,k)));
 $('frame').max=$('scrub').max=clip.frames-1;
 $('lanes').replaceChildren();lane('子任务',clip.tasks,'goal');lane('动作语义',clip.motions,'action');lane('运动实测',clip.motions,'measure');
 buttons=clip.motions.map((m,k)=>{
   const b=button('',()=>seek(m.a),style(m,'action'));
   b.append(el('b',String(k+1).padStart(2,'0')+' · '+state(m,'action')),el('br'),el('span',spans(m),'mono'));return b
 });
 $('ranges').replaceChildren(...buttons);
 const first=clip.motions.find(m=>m.action)||clip.tasks.find(t=>t.goal)||clip.motions[0];
 paint(first.a);camera()
}
clips.forEach((c,i)=>{
 const b=button('',()=>openClip(i),'episode');
 const n=total(c,'action'),ok=total(c,'goal'),status=c.isolated?'隔离':n?'动作':ok?'子任务':total(c,'measure')?'实测':'未发布';
 const meta=row(badge(names[c.kind]||c.kind),el('small',c.id.split('/').pop().slice(-6),'mono'),badge(status,c.isolated?'isolated':n||ok?'good':status==='实测'?'blue':'bad'));
 b.append(meta,el('b',caption[c.instruction]||c.instruction||c.id),el('small','动作 '+n+'/'+c.motions.length+'　子任务 '+ok+'/'+c.tasks.length));
 $('list').append(b)
});
video.onloadedmetadata=()=>{video.currentTime=((requested??frame)+.1)/clip.fps};
video.onseeked=()=>{if(video.seeking)return;requested=null;paint(Math.floor(video.currentTime*clip.fps+.0001))};
video.onerror=()=>{$('error').hidden=false};
video.onplay=()=>{$('play').textContent='暂停';requested=null};
video.onpause=()=>{$('play').textContent='播放'};
video.onended=()=>paint(clip.frames-1);
if(video.requestVideoFrameCallback){
 function next(_,info){
   if(!video.paused&&!video.seeking&&requested===null)paint(Math.round(info.mediaTime*clip.fps));
   video.requestVideoFrameCallback(next)
 }
 video.requestVideoFrameCallback(next)
}else video.ontimeupdate=()=>{if(!video.paused&&!video.seeking)paint(Math.floor(video.currentTime*clip.fps))};
$('play').onclick=()=>video.paused?video.play().catch(e=>{if(e.name!=='AbortError')$('error').hidden=false}):video.pause();
$('frame').onchange=()=>{const n=Number($('frame').value);$('frame').blur();seek(n)};
$('scrub').oninput=()=>seek(Number($('scrub').value));
$('back').onclick=()=>seek(frame-1);$('forward').onclick=()=>seek(frame+1);
$('speed').onchange=()=>video.playbackRate=Number($('speed').value);
$('full').onclick=()=>{if(video.requestFullscreen)video.requestFullscreen();else if(video.webkitEnterFullscreen)video.webkitEnterFullscreen()};
document.addEventListener('fullscreenchange',()=>{video.controls=document.fullscreenElement===video});
$('cam').onchange=camera;
document.addEventListener('keydown',e=>{
 if(['INPUT','SELECT','BUTTON','VIDEO'].includes(e.target.tagName)||e.altKey||e.metaKey||e.ctrlKey)return;
 if(['ArrowLeft','ArrowRight',' '].includes(e.key)){
   e.preventDefault();if(e.key===' ')$('play').click();else seek(frame+(e.key==='ArrowRight'?1:-1))
 }
});
openClip(Math.max(0,clips.findIndex(c=>total(c,'action')>0)));
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description="生成有视频片段的离线标注回放报告")
    parser.add_argument("--workspace", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--token", help="指定批次预览，不切换当前标注批次")
    args = parser.parse_args()
    print(build(args.workspace, args.token))


if __name__ == "__main__":
    main()
