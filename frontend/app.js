'use strict';
const $=s=>document.querySelector(s), rows=batch.rows, kinds=['robot','umi','sim','ego'];
const names={robot:'真机机器人',umi:'UMI 手持采集',sim:'仿真机器人',ego:'Ego 第一视角'};
const info={robot:'实机状态与控制',umi:'双手 / 单手轨迹',sim:'仿真操作与反馈',ego:'人类操作视频'};
const title={home:'数据总览',data:'片段目录',axis:'UMI 坐标架',qa:'质检记录'};
const statuses={pass:'通过',review:'待复核',fail:'未通过',skip:'未检查'};
const colors={robot:'#2846b3',umi:'#3c79ed',sim:'#22aab6',ego:'#65ccae'};
const icons={home:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',data:'M4 6a8 3 0 1 0 16 0a8 3 0 1 0-16 0v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0',axis:'M5 4v15h15M2 7l3-3 3 3m9 9 3 3-3 3M5 19 18 6m-5 0h5v5',qa:'M12 2 3.5 6v6c0 4 4 8 8.5 10 4.5-2 8.5-6 8.5-10V6ZM8 12l3 3 5-6',down:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',plus:'M12 5v14M5 12h14',go:'m9 5 7 7-7 7',time:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2',frame:'M3 4h18v16H3zM7 4v16M17 4v16M3 9h4m-4 6h4m10-6h4m-4 6h4',stack:'m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5',reload:'M3 11a9 9 0 1 1 3 8M3 4v7h7'};
const icon=(k,size=17)=>`<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[k]}"/></svg>`;
const esc=v=>String(v??'').replace(/[<>&"']/g,x=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}[x]));
const fmt=n=>n.toLocaleString('zh-CN'), sum=(rs,k)=>rs.reduce((n,r)=>n+r[k],0), duration=t=>Math.floor(t/60)+' 分 '+String(Math.floor((t+0.00001)%60)).padStart(2,'0')+' 秒';
const pretty=n=>({aloha_sim_transfer_cube_human:'ALOHA · Transfer Cube',real_so101_record_v1:'SO-101 · Real',egotouch:'EgoTouch'}[n]||n);
const nameset=[...new Set(rows.map(r=>r.dataset))];
const badge=k=>`<span class="status ${k}">${statuses[k]}</span>`, point=k=>`<i class="point" style="color:${colors[k]}"></i>`;
const subset=k=>rows.filter(r=>r.kind===k), byStatus=k=>rows.filter(r=>r.status===k);
let page='home',kind='',status='',dataset='',q='',selected=rows,dispose=null,auth='';
const umis=subset('umi'),verified=umis.filter(r=>r.aligned);
const percent=(n,t)=>t?(n*100/t).toFixed(1)+'%':'—';
const platformNames={entry_orchestration:'接入与编排',annotation_publication:'标注与发布',conversion_quality:'转换与质检',domain_annotation:'域标注与多模态监督'};
const platformStatusText=s=>s==='succeeded'?'已完成':s==='succeeded_with_quarantine'?'完成，含隔离':'未完成';
async function mountPlatformStatus(){
 if(!/^https?:$/.test(location.protocol))return;
 const host=$('#platform-status');
 if(!host)return;
 try{
  const response=await fetch('/api/platform-status',{cache:'no-store'});
  if(!response.ok)return;
  const report=await response.json();
  if(!report.layers)return;
  host.hidden=false;
  host.innerHTML=`<div class="platform-head"><div><strong>四层强制流程</strong><span>每个批次必须完成接入、标注、转换质检和域标注</span></div><small>${esc(report.status||'')}</small></div><div class="platform-stages">${Object.entries(report.layers).map(([key,value])=>`<div class="platform-stage ${value.status}"><i></i><div><b>${platformNames[key]||key}</b><span>${platformStatusText(value.status)}</span></div></div>`).join('')}</div>`;
 }catch(_){/* file:// reports do not expose the local API */}
}
function nav(){
 $('#nav').innerHTML=Object.entries(title).map(([k,v])=>`<a href="#${k}" class="${page===k?'active':''}">${icon(k)}${v}</a>`).join('');
 $('#nav').insertAdjacentHTML('beforeend',`<a id="labels" href="${annotationLink()}">${icon('stack')}自动标注</a>`);
 $('#nav').insertAdjacentHTML('beforeend','<a href="'+annotationLink().replace('annotations/','analysis/')+'#tags">'+icon('data')+'数据分析</a>');
 if(!batch.snapshot)$('#labels').onclick=e=>{e.preventDefault();showLabels()};
 if(/^https?:$/.test(location.protocol))$('#nav').insertAdjacentHTML('beforeend',`<a href="/ego2robot">${icon('axis')}Ego2Robot</a>`);
 $('#intro').innerHTML=`<div class="head"><div><h1>${title[page]}</h1><p>${page==='home'?'统一转换与分类型质检':page==='data'?'按数据来源查看轨迹与视频':page==='axis'?'局部轴、动作语义与双手参考系':'查看每条片段的检查依据'} &nbsp; · &nbsp; ${batch.time.slice(0,16).replace('T',' ')}</p></div><div class="actions">
 ${batch.related?`<a class="btn altbatch" href="${esc(batch.related)}">${batch.snapshot?"返回跨类型样例":"HiFi 完整分片"} ${icon("go",14)}</a>`:""}<button id="export">${icon('down')} 导出清单</button><button id="start" class="primary">${icon('plus')} 导入与质检</button></div></div>`;
 if(batch.snapshot){$('#start').remove(); $('#intro h1').textContent+=batch.merged?' · 去重合集':' · HiFi 分片'}else $('#start').onclick=showImport;
 $('#export').onclick=showExport;
 $('#errors').innerHTML=batch.errors.length?`<div class="notice">${batch.errors.length} 个输入导入失败，未进入统计。${batch.errors.map(e=>esc(e.input)+' · '+esc(e.error)).join('<br>')}</div>`:'';
 const old=$('#platform-status'); if(old)old.remove();
 $('#intro').insertAdjacentHTML('afterend','<section id="platform-status" class="platform-status panel" hidden></section>');
 mountPlatformStatus();
}
function metric(key,name,value,unit,c,bg){
 return `<div class="metric"><div class="icon" style="--ic:${c};--icbg:${bg}">${icon(key,23)}</div><div><span>${name}</span><b>${value}<small>${unit}</small></b></div></div>`
}
function pyramid(){
 // An exploded four-tier pyramid. The geometry encodes modality, not volume.
 let svg='<svg class="pyr" viewBox="0 0 292 232" role="group" aria-label="按金字塔层级浏览片段"><defs><pattern id="grid" width="12" height="12" patternUnits="userSpaceOnUse"><circle cx="4" cy="4" r=".7" fill="#dbe5f4"/></pattern></defs><rect width="100%" height="100%" fill="url(#grid)"/>';
 for(let i=3;i>=0;i--){
  const k=kinds[i],w=i*32,b=w+32,y=5+i*50,mid=143;
  const L=(x,y)=>[mid-x,y].join(','),R=(x,y)=>[mid+x,y].join(','),F=(x,y)=>[mid,y+x*.265].join(','),B=(x,y)=>[mid,y-x*.235].join(',');
  const top=[L(w,y),F(w,y),R(w,y),B(w,y)],bot=[L(b,y+38),F(b,y+38),R(b,y+38)];
  const poly=(path,fill,op=1)=>`<polygon points="${path.join(' ')}" fill="${fill}" opacity="${op}"/>`;
  const left=[top[0],top[1],bot[1],bot[0]],right=[top[1],top[2],bot[2],bot[1]];
  const c=colors[k];
  svg+=`<g data-kind="${k}" tabindex="0" role="button" aria-label="${names[k]}"><title>${names[k]}</title>`+poly(top,c)+poly(top,'white',.35)+poly(left,c)+poly(right,c)+poly(right,'#0a304e',.24)+
   `<path d="M${R(w+17,y+21)}h${268-mid-w-17}" stroke="${c}" stroke-opacity=".6" stroke-dasharray="3 3"/><circle cx="270" cy="${y+21}" r="3.1" fill="${c}"/></g>`;
 }
 return svg+'</svg>';
}
function home(){
 let ok=byStatus('pass').length,wait=byStatus('review').length,n=rows.length;
 const masked=umis.filter(r=>r.valid_state_frames!=null&&r.has_action&&(r.valid_state_frames<r.n||r.valid_action_frames<r.n));
 const reminder=masked.length?`<div class="notice">${masked.length} 条 UMI 轨迹含无效帧。状态共排除 ${sum(masked,'n')-sum(masked,'valid_state_frames')} 帧，动作共排除 ${sum(masked,'n')-sum(masked,'valid_action_frames')} 帧。读取时请使用有效标记。</div>`:'';

 return `<div class="panel summary">
 ${metric('data','数据集',nameset.length,'个','#285bdf','#edf2ff')}
 ${metric('stack','采集片段',fmt(n),'条','#6962d6','#f0eefe')}
 ${metric('frame','总帧数',fmt(sum(rows,'n')),'帧','#078e8c','#e5f7f6')}
 ${metric('time','总时长',Math.floor(sum(rows,'seconds')/60)+'<small>分</small> '+Math.floor(sum(rows,'seconds')%60),'秒','#3771bc','#eaf3fe')}
 </div><div class="cards"><div class="panel">
 <div class="section"><h2>具身数据金字塔</h2>${batch.combined?`<a class="link" href="${esc(batch.combined)}">查看去重合集 ${icon('go',14)}</a>`:'<span class="note">按采集方式分层</span>'}</div>
 <div class="hero">${pyramid()}<div class="layers">${kinds.map(k=>`<button class="layer" data-kind="${k}">${point(k)}<span><strong>${names[k]}</strong><small>${info[k]}</small></span><b>${subset(k).length} <small class="mini">条</small></b>${icon('go',15)}</button>`).join('')}</div></div></div>
 <div class="panel"><div class="section"><h2>质检结果</h2><button class="link" data-jump="qa">全部记录 ${icon('go',14)}</button></div>
 <div class="ringarea"><div class="ring" style="background:conic-gradient(#149d87 0 ${ok/n*100}%,#f4b44b 0 ${(ok+wait)/n*100}%,#d4525e 0)"><div><strong>${percent(ok,n)}</strong><span class="note">通过率</span></div></div>
 <div class="legend">${['pass','review','fail'].map((s,i)=>`<button data-status="${s}"><span><i class="point" style="color:${['#149d87','#f4b44b','#d4525e'][i]}"></i>${statuses[s]}</span><b>${byStatus(s).length}</b></button>`).join('')}</div></div>
 <div role="button" tabindex="0" class="attention" data-jump="axis">${icon('axis')} UMI 坐标架已统一 ${verified.length} / ${umis.length} 条 ${icon('go',15)}</div></div></div>${reminder}`
}
function axis(){
 const f=verified[0]?.meta.frame;
 return `<div class="cards"><div class="panel help"><div class="rowhead"><h2>统一位姿约定</h2><span class="mini">米 · xyzw · 左手在前</span></div>
 <p>工具坐标的 +X 指向指尖，+Y 指向设备左侧，+Z 由右手定则确定。双手共用首个有效右手位姿作为片段参考系。</p>
 <pre>T_out(t) = inverse(T_anchor) × T_source(t) × C_tool</pre>
 <span>HiFi 原点在指尖，Hy 保留设备记录点。跨设备的实际指尖偏移、外参和全局位置尚未标定。</span></div>
 <div class="panel help"><div class="rowhead"><h2>坐标核验</h2><b>${verified.length} / ${umis.length}</b></div>
 ${[...new Set(umis.map(x=>x.dataset))].map(d=>`<button class="layer" data-set="${esc(d)}"><i class="point" style="color:#4475e0"></i><strong>${esc(d)}</strong>${verified.some(x=>x.dataset===d)?'<span class="status pass">已统一</span>':'<span class="status review">保留原轴</span>'}${icon('go',14)}</button>`).join('')}</div></div>`
}
function formatDetails(metrics){
 const labels={structure:'目录结构',info_json:'元数据',data_parquet:'帧表',stats_json:'统计量',tasks_parquet:'任务表',episodes_parquet:'片段表',task_refs:'任务引用',cameras:'相机字段',urdf:'关节与 URDF',videos:'视频封装',coverage:'覆盖区间'};
 return '<details><summary>各组结果</summary>'+metrics.groups.map(k=>{
   const failed=metrics.failed_groups.includes(k);
   const reason=k==='urdf'&&metrics.urdf==='absent'?' · 未提供机器人描述文件':'';
   return '<p>'+badge(failed?'fail':'pass')+' '+esc(labels[k]||k)+reason+'</p>';
 }).join('')+'</details>';
}
function qa(){
 const counts=new Map();
 rows.flatMap(r=>r.checks).filter(c=>['fail','review'].includes(c.status)).forEach(c=>counts.set(c.label,(counts.get(c.label)||0)+1));
 return `<div class="panel help" style="margin-bottom:18px"><div class="rowhead"><h2>复核原因</h2><span>同一条片段可命中多个算子</span></div><div class="actions" style="flex-wrap:wrap">${[...counts].sort((a,b)=>b[1]-a[1]).map(([k,n])=>`<button data-issue="${esc(k)}">${esc(k)} <b>${n}</b></button>`).join('')||'无待复核问题'}</div><span>${batch.contract?'已启用格式合规检查。':''}纯视频使用独立规则，跳过动作相关检查。待复核和未通过的片段均排除在默认通过清单之外。</span></div>`
}
function options(o,chosen){return Object.entries(o).map(([k,v])=>`<option value="${esc(k)}" ${k===chosen?'selected':''}>${esc(v)}</option>`).join('')}
function render(){
 nav();
 $('#main').innerHTML=page==='home'?home():page==='axis'?axis():page==='qa'?qa():'';
 $('#list').innerHTML=`<div class="cap"><h2>${page==='home'?'数据集目录':'片段列表'}<span class="count" id="count"></span></h2><div class="actions">
 ${page==='axis'?'':`<select aria-label="采集类型" id="kind"><option value="">全部类型</option>${options(names,kind)}</select>`}
 ${page==='home'?'':`<select id="status" aria-label="质检状态"><option value="">全部状态</option>${options({pass:'通过',review:'待复核',fail:'未通过'},status)}</select>`}
 <input type="search" id="search" aria-label="搜索" placeholder="搜索数据集或任务…" value="${esc(q)}"></div></div>
 ${dataset?`<div style="padding:0 22px 14px"><button id="clear">${esc(pretty(dataset))} ×</button></div>`:''}
 <div class="scroll" id="table"></div>`;
 if($('#kind'))$('#kind').onchange=e=>{kind=e.target.value;dataset='';render()};
 if($('#status'))$('#status').onchange=e=>{status=e.target.value;table()};
 if($('#clear'))$('#clear').onclick=()=>{dataset='';render()};
 $('#search').oninput=e=>{q=e.target.value;table()};
 table()
}
function table(index=0){

 let grouped=page==='home';
 selected=rows.filter(r=>(!kind||r.kind===kind)&&(!status||status===r.status)&&(!dataset||dataset===r.dataset)&&
    [r.task,r.dataset,r.key,pretty(r.dataset),names[r.kind],...r.checks.filter(c=>['fail','review'].includes(c.status)).map(c=>c.label)].join(' ').toLowerCase().includes(q.toLowerCase().trim()));
 const ds=[...new Set(selected.map(r=>r.dataset))];
 $('#count').textContent=grouped?ds.length:selected.length;
 const cols=grouped?['数据集','采集类型','片段数','总帧数','时长','质检结果','']:['数据集 / 片段','采集类型',page==='qa'?'检查结果摘要':'任务','帧数','时长','质检结果',''];
 const step=40,start=index*step,total=grouped?ds.length:selected.length;
 let body=grouped?ds.slice(start,start+step).map(d=>{
  const rs=selected.filter(r=>r.dataset===d),r=rs[0],s=rs.some(x=>x.status==='fail')?'fail':rs.some(x=>x.status==='review')?'review':'pass';
  return `<tr data-set="${esc(d)}"><td><strong>${esc(pretty(d))}</strong></td><td>${point(r.kind)}${names[r.kind]}</td><td>${rs.length}</td><td>${fmt(sum(rs,'n'))}</td><td>${duration(sum(rs,'seconds'))}</td><td>${badge(s)} <small class="mini">${rs.filter(x=>x.status===s).length} 条</small></td><td><button class="link">查看片段 ${icon('go',13)}</button></td></tr>`
 }).join(''):selected.slice(start,start+step).map(r=>{
  let issues=r.checks.filter(x=>['review','fail'].includes(x.status)).map(x=>x.label).join('、')
  let desc=page==='qa'?(issues||'所检项目通过'):(r.task||'未标注');
  return `<tr data-open="${rows.indexOf(r)}"><td><strong>${esc(pretty(r.dataset))}</strong><div class="mini">${esc(r.key)}</div></td><td>${point(r.kind)}${names[r.kind]}</td><td title="${esc(desc)}"><div class="textlabel">${esc(desc)}</div></td><td>${fmt(r.n)}</td><td>${r.seconds.toFixed(1)} 秒</td><td>${badge(r.status)}</td><td><button class="link">详情 ${icon('go',13)}</button></td></tr>`
 }).join('');
 $('#table').innerHTML=body?`<table><thead><tr>${cols.map(v=>'<th>'+v+'</th>').join('')}</tr></thead><tbody>${body}</tbody></table>`:'<div class="empty">没有符合条件的片段　<button class="link" id="reset">清除条件</button></div>';
 if(total>step){
   $('#table').insertAdjacentHTML('beforeend',`<div class="pages"><button id="prev" ${index===0?'disabled':''}>上一页</button><span>${start+1} – ${Math.min(total,start+step)} / ${total}</span><button id="next" ${start+step>=total?'disabled':''}>下一页</button></div>`);
   const move=i=>{table(i);$('#list').scrollIntoView({block:'start'})};
   $('#prev').onclick=()=>move(index-1);$('#next').onclick=()=>move(index+1)
 }
 if($('#reset'))$('#reset').onclick=()=>jump(page)
}
const modal=$('#modal');
function openDialog(name,body){
 modal.innerHTML=`<div class="mhead"><h2>${esc(name)}</h2><button id="close" aria-label="关闭">×</button></div><div class="mbody">${body}</div>`;
 $('#close').onclick=()=>modal.close();
 modal.showModal();
 modal.scrollTop=0;
}
modal.addEventListener('close',()=>{if(dispose){dispose();dispose=null}modal.innerHTML=''});
modal.addEventListener('click',e=>{if(e.target===modal){const r=modal.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)modal.close()}});
function matrix(m){return m.map(row=>row.map(x=>x.toFixed(4).padStart(8)).join(' ')).join('\n')}
function show(r){
 const meta=r.meta,f=meta.frame,p=esc(r.path),unverified=f&&!r.aligned;
 const detail=`<div class="rowhead"><span>${point(r.kind)}${names[r.kind]} &nbsp; · &nbsp; ${r.n} 帧 &nbsp; · &nbsp; ${r.fps.toFixed(2)} Hz &nbsp; · &nbsp; ${r.seconds.toFixed(1)} 秒</span>${badge(r.status)}</div>
 <p>${esc(r.task||'未标注任务')}</p>
 ${r.video.map(v=>`<video controls playsinline preload="metadata" src="${p}/${esc(v)}"></video>`).join('')}
 ${r.valid_state_frames!=null?`<p>有效状态 ${r.valid_state_frames} / ${r.n} 帧　有效动作 ${r.valid_action_frames} / ${r.n} 帧</p>`:''}
 ${unverified?'<div class="notice">尚未核实坐标定义。本条保留源数据，未纳入通过清单。</div>':''}
 ${(r.trace||r.lazy_trace)?'<div id="trace"></div>':''}
 ${meta.unit_assumption?`<div class="notice">${esc(meta.unit_assumption)}</div>`:''}
 ${f?`<h3>坐标架记录</h3><p>${esc(f.axes)} · ${esc(f.quaternion_order)} · ${esc(f.position_unit)}</p>
 <p>原始参考系　${esc(f.reference)}<br>工具原点　${esc(f.origin)}<br>${r.aligned?'统一参考系　'+esc(f.output_reference):esc(f.note)}</p>
 ${r.aligned?`<details><summary>查看换轴与锚点矩阵</summary><div class="matrix"><div><p>局部轴变换 C</p><pre>${matrix(f.C)}</pre></div><div><p>片段系 → 源世界系</p><pre>${matrix(f.world_from_episode)}</pre></div></div></details>`:''}`:''}
 <h3>质检明细</h3>${[...r.checks].sort((a,b)=>['fail','review','pass','skip'].indexOf(a.status)-['fail','review','pass','skip'].indexOf(b.status)).map(c=>`<div class="check">${badge(c.status)}<div><strong>${esc(c.label)}</strong><p>${esc(c.detail)}</p>${c.code==='format'?formatDetails(c.metrics):''}${c.metrics.frames?.length?`<p>相关帧（最多 25 个）　${esc(c.metrics.frames.join(', '))}</p>`:''}</div></div>`).join('')}
 <h3>数据来源与文件</h3><p>${esc(meta.source)} · ${esc(meta.license||'许可未声明')} ${String(meta.url||'').startsWith('https://')?`<a href="${esc(meta.url)}" target="_blank" rel="noopener noreferrer">数据集主页 ↗</a>`:''}</p>
 <p>${r.video.length?'含视频':'仅轨迹，无视频'} · ${esc(r.key)}</p>
 <div class="actions">${[['data/chunk-000/file-000.parquet','帧表'],['meta/info.json','格式说明'],['meta/source.json','来源记录'],['quality.json','质检报告'],...(batch.contract&&r.kind!=='ego'?[['contract.json','格式报告']]:[]),...(r.checks.some(c=>c.code==='format')&&r.checks.some(c=>c.code==='legacy')?[['external-contract.json','附加报告']]:[])].map(([u,s])=>`<a class="btn" download href="${p}/${u}">${s} ↓</a>`).join('')}</div>`;
 openDialog(pretty(r.dataset)+' · '+r.key,detail);
 const target=$('#trace');
 if(r.trace)dispose=window.mountTrace(target,{...r,joint_unit:meta.joint_unit});
 else if(r.lazy_trace){
   const script=document.createElement('script');
   target.textContent='正在读取轨迹…';
   script.onload=()=>{
     if(target.isConnected)dispose=window.mountTrace(target,{...r,trace:script.trace,joint_unit:meta.joint_unit});
     script.remove()
   };
   script.onerror=()=>{target.textContent='轨迹预览文件缺失，可下载帧表。';script.remove()};
   script.src=r.path+'/trace.js';target.append(script)
 }
}
function showExport(){
 const base=batch.merged?'./':'runs/'+batch.token+'/';
 openDialog('导出本批次清单',`<p>以下清单列出片段与文件路径。批次清单内的路径相对该批次目录，视频与轨迹保留在本机。</p>
 <div class="actions"><a class="btn primary" download href="${base}accepted.jsonl">仅通过 · ${byStatus('pass').length} 条 ↓</a><a class="btn" download href="${base}manifest.jsonl">全部 · ${rows.length} 条 ↓</a><a class="btn" download href="${base}quarantine.jsonl">隔离清单 ↓</a></div>
 <h3>当前筛选</h3><p>当前界面包含 ${selected.length} 条片段，导出时包含数据来源、质检结果和路径。</p>
 <div class="actions"><button id="csv">下载筛选结果 CSV</button><a class="btn" download href="${base}audit.json">批次质检报告 JSON ↓</a></div>`);
 $('#csv').onclick=()=>{
  const vals=[['类型','数据集','片段','任务','帧数','时长(秒)','质检结果','坐标架','路径','来源'],...selected.map(r=>[names[r.kind],r.dataset,r.key,r.task,r.n,r.seconds.toFixed(3),statuses[r.status],r.kind==='umi'?(r.aligned?'已统一':'待核'):'',r.path,r.meta.url])];
  const quote=x=>'"'+String(x??'').replace(/^\s*[=+@-]/,"'$&").replaceAll('"','""')+'"';
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob(['\uFEFF'+vals.map(v=>v.map(quote).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
  a.download='Pyramid-'+batch.token+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
 }
}
const scopes = {'current':'当前跨类型批次', 'merged':'去重合集', 'hifi-part':'HiFi 原生分片'};
function annotationLink(){
 return (batch.merged?'../../':batch.snapshot?'../':'')+'annotations/index.html'
}
function labelSummary(s){
 if(s.state==='running')return '自动标注中 · '+(s.total?fmt(s.done)+' / '+fmt(s.total):'准备模型');
 if(s.state==='error')return '任务中断 · '+s.error;
 if(s.state==='complete')return '批次完成 · 可用片段 '+fmt(s.totals.accepted)+' · 隔离 '+fmt(s.totals.quarantine)+' · 异常 '+s.errors;
 return '当前没有运行中的标注任务';
}
async function labelStatus(){
 const response=await fetch('/api/annotation-status',{cache:'no-store'});
 if(!response.ok)throw new Error('无法读取本地标注服务');
 const s=await response.json();
 const tag=$('#online');
 tag.textContent=s.state==='running'?labelSummary(s):s.state==='error'?'标注异常':'本地工作区';
 return s
}
function showLabels(){
 openDialog('自动标注',`<p>按时间轴提取动作与事件。视频证据充足时生成子任务和 Motion CoT，再由独立请求核验。未通过的字段不会导出为训练目标。</p>
 <div id="labelRecent" class="annoStat"><a class="btn" href="${annotationLink()}">查看最近的标注结果 ${icon('go',15)}</a></div>
 ${auth?`<fieldset><legend>新建标注批次</legend>
 <p id="annoMode"></p><div class="actions"><select id="annoSource" aria-label="片段来源"></select>
 <button id="annoRun" class="primary" disabled>${icon('stack')} 开始自动标注</button></div>
 <progress id="annoBar" hidden></progress><div id="annoJob" role="status">正在读取本地任务…</div></fieldset>`:
 '<div class="notice">在服务器运行 python -m pyramid serve --output 工作区目录 后，可通过 SSH 端口转发访问标注服务。</div>'}
 <h3>按证据导出</h3><p>运动数值、子任务、运动语义、子目标图和传感器接触分别导出。只有轨迹的片段保留可测动作，未标定的坐标不参与统一空间训练。源质检隔离优先于标注结果。</p>`);
 if(!auth)return;
 const btn=$('#annoRun'),out=$('#annoJob'),src=$('#annoSource'),bar=$('#annoBar');
 let timer, pending=false;
 dispose=()=>clearTimeout(timer);
 async function refresh(){
  clearTimeout(timer);
  try{
   const s=await labelStatus();
   if(!out.isConnected)return;
   const running=s.state==='running';
   const latest=s.latest;
   $('#labelRecent').innerHTML=latest?
    `<div><strong>${esc(scopes[latest.source])} · 最近结果</strong><p>源批次 ${esc(latest.batch)}${latest.source==='current'&&latest.batch!==batch.token?' · 非当前批次':''}</p></div><a class="btn" href="${annotationLink()}">进入标注中心 ${icon('go',15)}</a>`:'暂无已完成的批次';
   $('#annoMode').textContent=(s.auto?'导入后自动运行。':'按需运行。')+(s.mode==='off'?'仅运行规则与视觉算子':s.model+(s.mode==='auto'?' · 模型不可用时只提取可测字段':' · 需本机模型'))+' · '+s.tracker;
   if(!src.options.length) for(const key of s.sources)src.add(new Option(scopes[key],key));
   if(running)src.value=s.source;
   src.disabled=btn.disabled=running||pending||!s.sources.length;
   bar.hidden=!running;
   if(running&&s.total){bar.max=s.total;bar.value=s.done}else bar.removeAttribute('value');
   out.textContent=labelSummary(s)+(s.episode?' · '+s.episode:'')+(s.warnings?' · '+s.warnings+' 条缺少可用子任务':'');
   if(running)timer=setTimeout(refresh,2400)
  }catch(e){out.textContent=e.message}
 }
 btn.onclick=async()=>{
  pending=btn.disabled=true;
  try{
   const r=await fetch('/api/annotate/'+src.value,{method:'POST',headers:{'X-Pyramid':auth}});
   const result=await r.json();
   if(!r.ok)throw new Error(result.error||'无法启动');
   pending=false;await refresh()
  }catch(e){pending=btn.disabled=false;out.textContent=e.message}
 };
 refresh()
}

function showImport(){
 openDialog('导入与质检',`<p>所有处理均在本机进行。每次运行会生成新批次，原始数据保持不变。</p>
 ${auth?`<fieldset><legend>新增片段</legend><select id="itype"><option value="ego">Ego · 单个 MP4 视频</option><option value="umi">UMI · 单条 source.json</option></select><input type="file" accept=".mp4" id="upload"><p id="limit">支持单路视频，最大 128 MB。默认无任务标注。</p><button class="primary" id="send">导入并运行质检</button></fieldset>
 <h3>重新运行本地数据</h3><p>读取 sources 中的示范数据和 inbox 中的新增片段。</p><div class="actions"><button id="rerun">${icon('reload')} 重新转换与质检</button></div><div id="response" role="status"></div>`:
 `<div class="notice">当前为离线报告。运行 python -m pyramid serve --output 工作区目录 后，可通过 SSH 端口转发访问平台并导入数据。</div>`}
 <h3>批量接入</h3><p>在项目根目录运行。支持 ALOHA v2.1、SO-101 指定布局、HiFi 原生分片、UMI 导出 JSON 及第一视角 MP4。</p>
 <pre>.venv/bin/python -m pyramid run \\
  --input umi sources/umi --input ego sources/ego \\
  --output my_run</pre><p>无坐标依据的 UMI 片段保留原始位姿，自动进入待复核清单。</p>`);
 if(!auth)return;
 $('#itype').onchange=e=>{
  const ego=e.target.value==='ego';$('#upload').value='';$('#upload').accept=ego?'.mp4':'.json';
  $('#limit').textContent=ego?'支持单路视频，最大 128 MB。默认无任务标注。':'支持已登记设备的导出 JSON，最大 32 MB。'
 };
 async function post(url,body){
   const out=$('#response');
   $('#send').disabled=$('#rerun').disabled=true;
   out.textContent='正在转换、回读并质检。完成后页面会自动更新。';
   try{
    const res=await fetch(url,{method:'POST',headers:{'X-Pyramid':auth},body});
    const data=await res.json();
    if(!res.ok||!data.count)throw new Error(data.error||'没有可读取的片段');
    location.reload()
   }catch(e){out.textContent='未完成 · '+e.message;if($('#send'))$('#send').disabled=$('#rerun').disabled=false}
 }
 $('#send').onclick=()=>{const f=$('#upload').files[0];if(!f){$('#response').textContent='请先选择文件';return}post('/api/import/'+$('#itype').value,f)};
 $('#rerun').onclick=()=>post('/api/run')
}
function jump(to,filter={}){
 page=Object.hasOwn(title,to)?to:'home';
 kind=page==='axis'?'umi':filter.kind||'';
 q=filter.q||'';status=filter.status||'';dataset=filter.dataset||'';
 render(); window.scrollTo(0,0);
}
function go(to,opts={}){
 const url=new URLSearchParams(opts);
 const hash='#'+to+(url.size?'?'+url:'');
 if(location.hash===hash)jump(to,opts);else location.hash=hash
}
function route(){const [p,search]=location.hash.slice(1).split('?');jump(p,Object.fromEntries(new URLSearchParams(search)))}
window.addEventListener('hashchange',route);
document.addEventListener('click',e=>{
 const el=e.target.closest('[data-open],[data-set],[data-status],[data-kind],[data-jump],[data-issue]');
 if(!el)return;
 const d=el.dataset;
 if(d.open!=null)show(rows[+d.open]);
 if(d.set)go('data',{dataset:d.set});
 if(d.status)go('qa',{status:d.status});
 if(d.kind)go('data',{kind:d.kind});
 if(d.jump)go(d.jump);
 if(d.issue)go('qa',{q:d.issue})
});
document.addEventListener('keydown',e=>{if(e.key==='Enter'&&e.target.matches('[tabindex][role="button"]'))e.target.dispatchEvent(new MouseEvent('click',{bubbles:true}))});
$('#online').textContent=batch.merged?'只读合集':batch.snapshot?'只读分片':'离线报告';
route();
if(!batch.snapshot&&location.protocol==='http:'&&location.hostname==='127.0.0.1')fetch('/api/info').then(r=>r.json()).then(x=>{if(x.key){auth=x.key;$('#online').classList.add('live');$('#online').textContent='本地工作区';labelStatus().catch(()=>{});setInterval(()=>{if(!document.hidden&&!modal.open)labelStatus().catch(()=>{})},12000)}}).catch(()=>{});
