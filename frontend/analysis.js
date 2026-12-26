'use strict';
const $=id=>document.getElementById(id), D=JSON.parse($('snapshot').textContent);
const rows=D.rows, P=D.proxy, T=D.trajectory, ok=P.status==='ok', web=/^https?:$/.test(location.protocol);
const byId=new Map(rows.map((r,i)=>[r.id,Object.assign(r,{i})]));
const pool=rows.filter(r=>r.trajectory), train=pool.filter(r=>r.score.split==='train');
const colors=['#3169e8','#0aa18d','#886ad9','#eba431','#4e9cda','#dc6783','#7b9d3c','#6b88c9','#bb68a3','#cb7352','#2c849e','#4468b5','#577f6b','#bc9e66'];
const dims={skill:'主技能',object:'首个物体',context:'环境线索',scene:'明确场景',motion:'运动形式',coordination:'双手活动',direction:'主要方向',gripper:'夹爪变化',dataset:'数据集',kind:'数据类型',grade:'标注分级',cluster:'轨迹簇'};
const kind={umi:'UMI',ego:'第一视角',robot:'真机',sim:'仿真'}, phases={train:'训练',validation:'验证',test:'测试',excluded:'未纳入'};
const sections=[
 ['source','数据来源','数据来源','查看采集类型、片段规模与数据集中度。'],
 ['align','格式与对齐','格式与坐标对齐','按来源核对采样率、动作类型、参考系和有效帧。'],
 ['qa','质量控制','数据质量控制','源数据质检与标注发布分别统计。点击异常项查看原始记录。'],
 ['annotation','自动标注','自动标注与证据','只汇总正式发布的字段。运动测量、语义核验和接触各有独立的证据要求。'],
 ['robot','机器人合成','跨本体回放与合成','查看隔离仿真、逐帧跟踪误差和合成画面。'],
 ['tags','离散标签','离散标签与覆盖度','从指令、运动轨迹与视觉证据中分别提取标签。点击图表可查看对应片段。'],
 ['diversity','多样性指标','标签多样性与有效覆盖','用熵、有效类别数、覆盖率和缺失率衡量离散域分布。'],
 ['trajectory','轨迹聚类','双臂轨迹聚类','每个点代表一段实测轨迹。点击查看双手速度、最近邻和相似候选。'],
 ['gradient','样本梯度','样本梯度与冲突','用小型位移预测模型计算每段训练轨迹的梯度，比较它与验证目标的方向。'],
 ['domainmix','域级配比','loss、成功率与梯度配比','将真机和仿真 benchmark 的域级反馈转成有上限的比例更新。'],
 ['mix','数据配比','训练数据配比','比较采样配方，调整技能和数据源的权重，导出可复跑的采样概率。'],
 ['feedback','实验反馈','配比实验与补采线索','用验证集选择配方，单独报告留出测试集表现。下方按技能列出优先排查的样本。']
];
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const n=v=>Number.isFinite(v)?v.toLocaleString('zh-CN',{maximumFractionDigits:3}):'—', f=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):'—';
const pct=(a,b=1,d=1)=>b?f(100*a/b,d)+'%':'—', add=(xs,fn)=>xs.reduce((s,x,i)=>s+fn(x,i),0);
const unique=xs=>[...new Set(xs)], val=(r,k)=>k==='kind'?kind[r.kind]:(r[k]??'未知');
const pretty=x=>({aloha_sim_transfer_cube_human:'ALOHA Sim',real_so101_record_v1:'SO-101',egotouch:'EgoTouch'}[x]??x);
function groups(xs,fn){
 const m=new Map();
 for(const r of xs){const key=fn(r);if(!m.has(key))m.set(key,[]);m.get(key).push(r)}
 return [...m].sort((a,b)=>b[1].length-a[1].length);
}
const group=(xs,k)=>groups(xs,r=>val(r,k)), file=name=>'runs/'+D.run+'/'+name;
const link=(path,t,cls='')=>`<a class="btn ${cls}" href="${esc(path)}">${esc(t)}</a>`;
const download=(name,label)=>`<a class="btn" href="${file(name)}" download>↓　${esc(label)}</a>`;
const badge=(t,c='')=>`<span class="badge ${c}">${esc(t)}</span>`;
const small=t=>`<small>${esc(t)}</small>`;
const blank=t=>`<div class="emptyState">${esc(t)}</div>`;
const soft=t=>`<div class="soft">${esc(t)}</div>`;
const head=(title,note='',buttons='')=>`<div class="sectionHead"><div><h2>${esc(title)}</h2><p>${esc(note)}</p></div><div class="actions">${buttons}</div></div>`;
const panel=(title,msg,body,buttons='')=>`<section class="panel">${head(title,msg,buttons)}${body}</section>`;
const grid=(a,b,equal=false)=>`<div class="grid ${equal?'equal':''}">${a}${b}</div>`;
const cards=(...xs)=>'<div class="kpis">'+xs.map(([name,v,note,unit=''])=>`<div class="kpi"><label>${esc(name)}</label><b>${esc(v)}<em>${esc(unit)}</em></b>${small(note)}</div>`).join('')+'</div>';
const table=(titles,body)=>`<div class="scroll"><table><thead><tr>${titles.map(t=>'<th>'+esc(t)+'</th>').join('')}</tr></thead><tbody>${body.join('')}</tbody></table></div>`;
const tr=(cols,action='')=>`<tr ${action}>${cols.map(v=>'<td>'+v+'</td>').join('')}</tr>`;
const key=(name,color)=>`<span class="key"><i style="--mark:${color}"></i>${esc(name)}</span>`;
const legend=xs=>'<div class="legend">'+xs.map(([t,c])=>key(t,c)).join('')+'</div>';
const choose=(id,options,selected,label)=>`<select aria-label="${esc(label)}" id="${id}">${options.map(([v,t])=>`<option value="${esc(v)}" ${v===selected?'selected':''}>${esc(t)}</option>`).join('')}</select>`;
const switcher=(action,opts,v)=>'<div class="seg">'+opts.map(([k,t])=>`<button data-do="${action}" data-v="${esc(k)}" aria-pressed="${v===k}" class="${v===k?'on':''}">${esc(t)}</button>`).join('')+'</div>';
const dot=(id,text,kind='')=>`<button class="${kind}" data-do="${id}">${esc(text)}</button>`;
const rowAction=i=>`data-do="detail" data-v="${i}"`;
const cross=p=>byId.get(p.a).score.split!==byId.get(p.b).score.split;
const splitNote=()=>['validation','test'].map(k=>phases[k]+'集 · '+Object.entries(P.splits[k].datasets).map(([id,m])=>pretty(id)+' '+m+' 条').join('、')).join('　');
let stage,scope,scopeName,page=0,query='',actions=[],listOrder='default',tagRow='skill',tagCol='coordination',tagDim='skills',tagScope='all',matrixKind='skills',customGroup='skill',recipe=ok?'baseline':null,adjust=new Map(),live=false,analysisBusy=false,robotIdx=0;
function filterAction(label,items){
 const id=actions.push({label,items})-1;
 return `data-do="filter" data-v="${id}"`;
}
function bars(entries,opts={}){
 const get=opts.get||((k,xs)=>xs.length),items=entries.map(([k,xs])=>[k,xs,get(k,xs)]),max=opts.max||Math.max(...items.map(x=>x[2]),1e-10);
 if(!items.length)return blank('暂无符合条件的记录');
 return items.map(([label,xs,value],i)=>{
  const text=opts.text?opts.text(value,xs):n(value);
  return `<button class="barRow" ${filterAction(label,xs)} title="${esc(label+' · '+text)}"><span>${esc(pretty(label))}</span><span class="track"><span class="bar" style="--mark:${opts.color||colors[i%colors.length]};width:${Math.max(0,value/max)*100}%"></span></span><strong>${esc(text)}</strong></button>`
 }).join('')
}
function lines(curves,names,options={}){
 const W=660,H=options.height||240,L=47,B=28,T=12,R=15,all=curves.flat().filter(Number.isFinite);
 if(!all.length)return blank('无有效数值');
 const lo=options.zero?0:Math.min(...all),hi=Math.max(...all,options.threshold||0),delta=hi-lo||1;
 const x=i=>L+(W-L-R)*i/Math.max(1,curves[0].length-1),y=v=>T+(hi-v)/delta*(H-T-B);
 let body='';
 for(let i=0;i<=4;i++){
  const v=hi-delta*i/4,px=L+(W-R-L)*i/4;
  body+=`<line stroke="#e2eaf3" x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}"/><text y="${y(v)+4}" text-anchor="end" x="${L-8}">${f(v,hi<2?2:1)}</text><text x="${px}" y="${H-6}" text-anchor="middle">${Math.round((options.range??curves[0].length-1)*i/4)}</text>`
 }
 if(options.threshold)body+=`<line x1="${L}" x2="${W-R}" y1="${y(options.threshold)}" y2="${y(options.threshold)}" stroke="#dc6a43" stroke-width="1.5" stroke-dasharray="5 4"/>`;
 curves.forEach((values,j)=>{
  body+=`<polyline fill="none" stroke="${colors[j]}" stroke-width="2.45" stroke-linejoin="round" points="${values.map((v,i)=>x(i)+','+y(v)).join(' ')}"/>`;
  if(values.length<45)body+=values.map((v,i)=>`<circle cx="${x(i)}" cy="${y(v)}" r="3.3" fill="${colors[j]}" stroke="white"><title>${esc(names[j])} · ${f(v,4)}</title></circle>`).join('');
 })
 return `<svg class="chart" viewBox="0 0 ${W} ${H}" aria-label="${esc(names.join('、'))}">${body}</svg>`+legend(names.map((k,i)=>[k,colors[i]]));
}
function matrix(ys,xs,values,sets,signed=false){
 const max=Math.max(1,...values.flat().filter(Number.isFinite));
 let html=`<div class="scroll"><div class="matrix" style="grid-template-columns:86px repeat(${xs.length},minmax(${signed?42:63}px,1fr));min-width:${90+xs.length*(signed?46:67)}px"><span></span>`;
 for(const name of xs)html+=`<span class="lbl x">${esc(pretty(name))}</span>`;
 ys.forEach((a,i)=>{
  html+=`<span class="lbl y" title="${esc(a)}">${esc(pretty(a))}</span>`;
  xs.forEach((b,j)=>{
   const z=values[i][j],level=signed?Math.abs(z):Math.sqrt(z/max),label=a+' × '+b;
   const color=signed?(z>=0?'0,134,122':'201,75,97'):'37,98,227';
   if(!Number.isFinite(z)||(!signed&&!z)){html+='<span class="cell empty">—</span>';return}
   const text=signed?f(z,2):n(z);
   html+=`<button class="cell" title="${esc(label+' · '+text)}" style="background:rgba(${color},${.09+.9*level});color:${level>.57?'white':'#193050'}" ${filterAction(label,sets(i,j))}>${text}</button>`
  })
 })
 return html+'</div></div><div class="legend">'+(signed?'冲突 −1 <span class="ramp diverge"></span> 同向 +1':'少 <span class="ramp"></span> 多')+'　点击色块查看组成片段</div>'
}

function source(){
 const datasets=group(rows,'dataset'),largest=datasets[0],time=add(rows,r=>r.seconds),frames=add(rows,r=>r.n);
 return cards(['片段总量',n(rows.length),datasets.length+' 个数据集'],['总时长',f(time/3600),n(frames)+' 帧','小时'],['指令文本',n(unique(rows.map(r=>r.task)).length),'按原始文本去重'],['含视频证据',n(rows.filter(r=>r.video).length),'含后补并核验的主视角'])
 +grid(panel('数据集规模','按片段数量降序 · 点选查看样本',bars(datasets,{color:colors[0]})),
 panel('来源集中度','按片段计数',`<div style="display:flex;align-items:center;gap:18px;flex-wrap:wrap"><div style="display:grid;place-items:center;width:130px;height:130px;border-radius:50%;background:conic-gradient(${colors[0]} ${pct(largest[1].length,rows.length,3)},#c1dafc 0)"><b style="border-radius:50%;background:white;display:grid;place-items:center;width:103px;height:103px;font-size:22px">${pct(largest[1].length,rows.length)}</b></div><div><b>${esc(pretty(largest[0]))}</b><p>${n(largest[1].length)} 条 / 全部 ${n(rows.length)} 条</p></div></div>`+soft('片段数、时长和有效动作数分别统计。数据集规模占比不等于训练采样概率。')))
 +panel('来源明细','视频证据含附加相机。仅有视频时不会补造动作。',table(['来源','类型','片段','帧','分钟','有视频','有动作'],datasets.map(([k,rs])=>tr([esc(pretty(k)),kind[rs[0].kind],n(rs.length),n(add(rs,r=>r.n)),f(add(rs,r=>r.seconds)/60,1),n(rs.filter(r=>r.video).length),n(rs.filter(r=>r.has_action).length)],filterAction(k,rs)))))
}
function align(){
 const u=rows.filter(r=>r.kind==='umi'),aligned=u.filter(r=>r.aligned);
 const axis=r=>!r.has_action?'仅视频':r.kind==='umi'?(r.aligned?'UMI 已对齐':'UMI 待核对'):'关节空间';
 return cards(['采样率',unique(rows.map(r=>r.fps)).length,'原始时间轴保留','种'],['有动作',n(rows.filter(r=>r.has_action).length),'含待复核片段'],['UMI 已对齐',n(aligned.length),'共 '+n(u.length)+' 条 UMI'],['待核对坐标',n(u.length-aligned.length),'未计入代理训练'])
 +grid(panel('动作表达','按源数据中的动作空间统计',bars(groups(rows,axis))),panel('采样率分布','按帧率分类，保留原始时钟',bars(groups(rows,r=>n(r.fps)+' fps'),{color:colors[1]})),true)
 +panel('坐标与有效动作帧','UMI 使用片段起始右手锚点。设备记录点、夹爪量纲与跨采集站世界系仍有差异。',table(['数据集','动作空间','参考系','工具记录点','有效动作帧'],group(rows,'dataset').map(([k,rs])=>tr([esc(pretty(k)),esc(rs[0].action_space||'无'),esc(unique(rs.map(axis)).join(' / ')),esc(rs[0].hand_origin||'—'),rs.some(r=>r.valid_action_frames!=null)?n(add(rs,r=>r.valid_action_frames||0)):'—'],filterAction(k,rs)))))
}
function qa(){
 const pass=rows.filter(r=>r.status==='pass'),blocked=rows.filter(r=>!r.published);
 const reasons={joint:'关节单位',freeze:'指令冻结',jumps:'关节跳变',basis:'坐标依据',gripper:'夹爪范围'};
 const issues=unique(rows.flatMap(r=>r.issues||[])).map(k=>[reasons[k]||k,rows.filter(r=>r.issues?.includes(k))]).sort((a,b)=>b[1].length-a[1].length)
 return cards(['源质检通过',n(pass.length),pct(pass.length,rows.length)+' 通过率'],['源复核或失败',n(rows.length-pass.length),'原始值完整保留'],['有可发布字段',n(D.totals.accepted),'包括仅有测量的片段'],['标注隔离',n(blocked.length),'含源限制和证据不足'])
 +grid(panel('质量筛查','点击阶段查看该阶段保留的片段',bars([['输入片段',rows],['源质检通过',pass],['有发布字段',rows.filter(r=>r.published)],['有核验语义',rows.filter(r=>r.tags.verified.length)]],{max:rows.length})),
 panel('源检查问题','同一片段可命中多个问题',bars(issues,{color:'#d98438'})),true)
 +panel('隔离构成','隔离片段保持零训练权重',bars(groups(blocked,r=>r.status==='pass'?'证据不足':pretty(r.dataset)),{color:colors[5]}))
}
function annotation(){
 const m=D.totals,semantic=rows.filter(r=>r.tags.verified.length), grades={S:'语义与测量完整',A:'有子任务',B:'运动测量',C:'传感器接触',D:'证据不足',E:'受源质检限制'};
 const records=semantic.flatMap(r=>r.tags.verified.map(x=>tr([esc(pretty(r.dataset)),badge(x.type,'good'),'F'+x.start+' – '+x.end,esc(x.value),n(x.evidence_frames.length)],rowAction(r.i))));
 return cards(['运动测量',n(m.measurements),'有轨迹依据的窗口'],['核验子任务',n(m.subtasks),'跨 '+semantic.length+' 个片段'],['Motion CoT',n(m.motion_cot),'带核验记录的动作窗'],['传感器接触',n(m.contacts),n(m.spatial_candidates)+' 条空间候选'])
 +grid(panel('可用证据分级','分级描述可用字段，不代表模型准确率。',bars(group(rows,'grade').map(([k,v])=>[k+' · '+grades[k],v]))),
 panel('标注范围','以下三组互斥，按片段统计',bars([['有核验语义',semantic],['仅其他字段',rows.filter(r=>r.published&&!r.tags.verified.length)],['隔离',rows.filter(r=>!r.published)]])+soft('生成与核验模型　'+(D.models.filter(Boolean).join(' / ')||'无视觉模型'))),true)
 +panel('核验记录','点击一行查看指令、运动标签与原始证据。',records.length?table(['来源','类型','源帧区间','核验内容','证据帧'],records):blank('尚无核验语义'),link('../annotations/runs/'+D.identity.token+'/index.html','标注详情 ↗'))
}
function robot(){
 const clips=D.clips,over=clips.filter(x=>x.mode==='overlay');
 if(!clips.length)return panel('机器人回放','',blank('没有关联本次标注批次的回放。可先前往 Ego2Robot 同步回放，再更新分析。'))
 const x=over[robotIdx],total=add(clips,r=>r.frames),types={hands:'手部重定向',umi:'UMI 实测',overlay:'合成回流',isolated:'仿真隔离',video:'原始视频'};
 let body=cards(['回放条目',clips.length,'含原片和派生结果'],['回放帧数',n(total),'不计入源样本量'],['合成视频',over.length,'合成结果独立隔离'],['训练权重','0','未进入代理配比']);
 if(x){
  const movie=web?`<video class="cover" id="preview" controls muted playsinline preload="metadata" src="/ego2robot/files/${x.token}/${x.index}.mp4"></video><p id="movieError" hidden>该回放版本已更新，请重新生成分析。</p>`:soft('请通过本地 HTTP 服务打开视频。');
  body+=grid(panel(x.title,'估计相机 · 隔离仿真 · '+x.frames+' 帧',movie,(over.length>1?choose('robotSelect',over.map((o,i)=>[String(i),o.title]),String(robotIdx),'合成片'):'')+(web?link('/ego2robot#'+x.index,'原片对照 ↗'):'')),
   panel('跟踪误差','每帧取可用机械臂最大位置偏差 · mm',x.errors?lines([x.errors],['末端偏差'],{threshold:10,zero:true})+soft('虚线为 10 mm 提醒线，共 '+x.warnings+' 帧超过。有效状态 '+x.valid.valid_states+' 个，有效动作 '+x.valid.valid_actions+' 个。仿真未验证真实物体接触。'):blank('无跟踪误差')),true)
 }
 return body+panel('回放清单','同一来源可包含多种派生回放。',table(['名称','类型','时长','帧数',''],clips.map(c=>tr([esc(c.title),badge(types[c.mode]),f(c.frames/c.fps)+' s',n(c.frames),web?link('/ego2robot#'+c.index,'回放 ↗'):'—']))))
}
function tags(){
 const rs=rows.filter(r=>tagScope==='all'||(tagScope==='published'?r.published:r.kind===tagScope));
 scope=rs;
 const ctrl=choose('tagScope',[['all','全部片段'],['published','有发布字段'],...Object.entries(kind)],tagScope,'来源范围');
 const opts=Object.entries(dims),sets=(k)=>unique(rs.flatMap(r=>r.tags[k]||[])).length;
 const content=cards(['当前片段',n(rs.length),'共 '+n(rows.length)+' 条'],['技能候选',sets('skills'),group(rs,'skill').filter(x=>x[0]!=='未知').length+' 种主技能'],['物体候选',sets('objects'),'按指令多标签去重'],['核验语义',n(rs.filter(r=>r.tags.verified.length).length),'来自已发布标注','条']);
 const ys=group(rs,tagRow),xs=group(rs,tagCol);
 const buckets=ys.map(([,z])=>xs.map(([k])=>z.filter(r=>val(r,tagCol)===k)));
 const heat=ys.length?matrix(ys.map(x=>x[0]),xs.map(x=>x[0]),buckets.map(row=>row.map(z=>z.length)),(i,j)=>buckets[i][j]):blank('没有匹配片段');
 const top=panel('标签交叉分布','单值主标签 · 片段数 · 共 '+ys.length+' 行与 '+xs.length+' 列','<div class="tagGrid">'+heat+'</div>',
 choose('tagRow',opts,tagRow,'行维度')+' × '+choose('tagCol',opts,tagCol,'列维度'));
 const multi=['skills','objects','contexts','scenes'].includes(tagDim);
 const dist=multi?groups(rs.flatMap(r=>unique(r.tags[tagDim]||[]).map(k=>({k,r}))),item=>item.k).map(([k,items])=>[k,items.map(item=>item.r)]):group(rs,tagDim);
 const distOpts=[['skills','全部技能候选'],['objects','全部物体候选'],['contexts','全部环境线索'],['scenes','全部场景候选'],...opts];
 const bar=panel('类别频次',multi?'同一片段可命中多个类别，每类最多计一次。':'每片段只计一次，可点击筛选',`<div style="max-height:437px;overflow:auto">${bars(dist,{color:colors[0]})}</div>`,choose('tagDim',distOpts,tagDim,'分布维度'));
 const diversity=D.diversity?.dimensions||{};
 const diversityFields=[['skill','技能'],['object','物体'],['context','环境线索'],['scene','场景'],['cluster','轨迹簇']];
 const diversityRows=diversityFields.filter(([k])=>diversity[k]).map(([k,label])=>{
  const d=diversity[k];
  return tr([esc(label),n(d.known_category_count??d.category_count),f(d.entropy_nats,3),f(d.effective_number,2),pct(d.coverage),pct(d.missing_share)],filterAction(label,rs.filter(r=>r[k]&&r[k]!=='未知')));
 });
 const diversityPanel=panel('多样性指标','熵衡量分布展开程度，有效类别数为 exp(熵)，缺失率单独列出。',diversityRows.length?table(['维度','已知类别','熵（nats）','有效类别数','词典覆盖','未知比例'],diversityRows):blank('暂无多样性统计'));
 return `<div class="row" style="justify-content:space-between;margin-bottom:13px;flex-wrap:wrap"><div class="slots">${badge('指令候选','blue')}${badge('轨迹测量','good')}${badge('视觉核验','orange')}${small(D.tag_version)}</div>${ctrl}</div>`+content+diversityPanel+grid(top,bar)
 +panel('证据覆盖率','场景仅在指令明确写出地点时识别。夹爪和运动形式取自测量，均不推断任务已成功。',
 table(['维度','依据','有标签','未知','覆盖率'],Object.keys(dims).slice(0,8).map((k,i)=>{
  const known=rs.filter(r=>r[k]!=='未知');
  return tr([dims[k],badge(i<4?'指令候选':'轨迹测量',i<4?'blue':'good'),n(known.length),n(rs.length-known.length),pct(known.length,rs.length)],filterAction(dims[k],known))
 })),download('windows.jsonl','逐窗标签'))
}
function scatter(rs,metric){
 const points=rs.map(r=>[...(metric?[r.score.cosine,r.score.norm]:[r.trajectory.x,r.trajectory.y]),r]).filter(p=>Number.isFinite(p[0])&&Number.isFinite(p[1]));
 if(!points.length)return blank('没有可比较的样本');
 const width=680,height=344,mx=56,my=20;
 const vx=points.map(p=>p[0]),vy=points.map(p=>p[1]);
 const minX=metric?-1:Math.min(...vx),maxX=metric?1:Math.max(...vx), minY=metric?0:Math.min(...vy),maxY=Math.max(...vy);
 const x=v=>mx+(width-mx-22)*(v-minX)/(maxX-minX||1),y=v=>height-42-(height-my-42)*(v-minY)/(maxY-minY||1);
 const palette=new Map(T.clusters.map((c,i)=>[c.id,colors[i%colors.length]]));
 let h=`<svg class="chart" viewBox="0 0 ${width} ${height}" aria-label="${metric?'梯度方向和范数':'轨迹投影'}">`;
 for(let i=0;i<5;i++){
  const a=minX+i*(maxX-minX)/4,b=minY+i*(maxY-minY)/4;
  h+=`<path stroke="${metric&&i===2?'#c49574':'#e5ebf3'}" stroke-dasharray="${metric&&i===2?'4 4':'none'}" d="M${x(a)} 12V${height-37}"/><path stroke="#e5ebf3" d="M${mx-10} ${y(b)}H${width-15}"/><text x="${x(a)}" y="${height-20}" text-anchor="middle">${f(a,1)}</text><text text-anchor="end" x="${mx-13}" y="${y(b)+4}">${f(b,1)}</text>`;
 }
 h+=points.map(([a,b,r])=>{
  const col=metric?(a<0?'#da6a4d':colors[0]):palette.get(r.cluster);
  return `<circle cx="${f(x(a))}" cy="${f(y(b))}" r="${metric&&a<0?5:3.3}" fill="${col}" fill-opacity=".77" ${rowAction(r.i)}><title>${esc(r.id+' · '+r.skill+' · '+(metric?'余弦 '+f(a,3)+' / 范数 '+f(b,2):r.cluster))}</title></circle>`
 }).join('');
 return h+'</svg>';
}
function trajectory(){
 scope=pool;
 if(!pool.length)return blank('本批没有对齐且含连续双手测量的 UMI 轨迹。');
 const pairs=T.pairs,ratio=add(T.meta.explained_ratio,x=>x),crossCount=pairs.filter(cross).length;
 const recs=pairs.slice().sort((x,y)=>Number(cross(y))-Number(cross(x))).map(pair=>{
  const a=byId.get(pair.a),b=byId.get(pair.b);
  return tr([esc(a.skill),`<button class="flat" ${rowAction(a.i)}>${esc(a.id.split('/').pop())}</button>`,`<button class="flat" ${rowAction(b.i)}>${esc(b.id.split('/').pop())}</button>`,
   badge(phases[a.score.split]+' / '+phases[b.score.split],cross(pair)?'orange':''),f(pair.similarity,4)])
 });
 return cards(['有效轨迹',n(pool.length),'仅对齐 UMI'],['运动簇',T.clusters.length,n(T.meta.fit_count)+' 条训练拟合'],['互近候选',pairs.length,'不自动删除'],['跨划分候选',crossCount,'优先排查相似样本'])
 +grid(panel('轨迹投影','横轴 PC1 · 纵轴 PC2 · 共解释 '+pct(ratio)+' 的方差。点击点查看速度曲线。',scatter(pool,false)+soft('按 '+T.meta.bins+' 段重采样。聚类与近邻比较基于全部 '+T.meta.feature_count+' 维特征，二维投影只用于展示。')),
 panel('轨迹簇','全量片段数 · 标签为训练簇概况',`<div style="max-height:365px;overflow:auto">${bars(T.clusters.map(c=>[c.id,pool.filter(r=>r.cluster===c.id)]))}</div>`))
 +panel('代表轨迹','点击行查看代表片段。速度与路径均来自测量窗。',table(['簇','运动特征','全量','用于拟合','代表片段'],T.clusters.map((c,i)=>tr([key(c.id,colors[i%colors.length]),esc(c.label),c.count,c.fit_count,esc(c.representative_id.split('/').pop())],rowAction(byId.get(c.representative_id).i)))))
 +panel('相似候选','互为近邻且相似度、时长、路程均满足筛查条件。跨划分候选优先，不能仅凭相似判定泄漏。',recs.length?`<div style="max-height:360px;overflow:auto">${table(['主技能','片段 A','片段 B','数据划分','相似度'],recs)}</div>`:blank('无互近候选'),dot('pairs','导出候选'))
}
function gradient(){
 if(!ok)return blank(P.reason);
 scope=train;listOrder='cosine';
 const neg=train.filter(r=>r.score.cosine<0),pos=train.filter(r=>r.score.cosine>=0&&r.score.cosine!==null),names=P[matrixKind],M=matrixKind==='skills'?P.matrix:P.dataset_matrix;
 const dim=matrixKind==='skills'?'skill':'dataset';
 const conflict=matrix(names,names,M,(i,j)=>train.filter(r=>[names[i],names[j]].includes(r[dim])),true);
 const size=P.splits.train.pairs;
 const bins=[['负方向',neg],['0 至 0.25',pos.filter(r=>r.score.cosine<.25)],['0.25 至 0.5',pos.filter(r=>r.score.cosine>=.25&&r.score.cosine<.5)],['0.5 至 1',pos.filter(r=>r.score.cosine>=.5)]];
 return cards(['梯度样本',n(train.length),n(size)+' 个训练窗对'],['同向或正交',n(pos.length),'余弦 ≥ 0'],['反向',n(neg.length),'先复核，不自动删除'],['未定义',train.length-pos.length-neg.length,'零范数无法比较'])
 +grid(panel('样本影响分布','横轴为相对验证梯度的余弦，纵轴为梯度 L2 范数。点选查看单条记录。',scatter(train,true)+legend([['同向或正交',colors[0]],['反向','#da6a4d']])),
 panel('梯度方向','点击筛选，按片段平均损失计算梯度',bars(bins)+soft('范数衡量当前模型对样本的敏感程度。余弦衡量更新方向与验证目标的一致性，负值不等同于坏数据。')+`<p class="sub">${esc(P.model)} · 预热 ${P.budget.warmup} 步</p>`))
 +panel('梯度冲突矩阵','每组按窗对数加权平均梯度。正值表示方向一致，负值表示存在局部冲突。',conflict+soft(group(train,dim).map(([k,rs])=>pretty(k)+' '+rs.length+' 条').join('　')),switcher('matrix',[['skills','按主技能'],['datasets','按数据源']],matrixKind))
 +soft(P.target+'。仅训练片段参与赋权。'+splitNote()+'。结果反映代理模型的局部梯度，不代表 VLA 训练收益。')
}
function domainmix(){
 const M=D.domain_mix||{};
 if(M.status!=='ok')return panel('域级配比','当前批次没有合格的域级 loss、成功率和梯度输入。',
  cards(['状态','返回第一层','需要重新接入或补充 benchmark'],['原因',M.reason||M.request?.reason||'未提供','不生成比例'],['当前配比','—','保留原有方案'])+
  soft('需要的字段　domain、loss、gradient、sample_count。仿真可额外提供 success_rate。')+
  (M.request?soft('返回目标　'+M.request.target_layer+' · '+(M.request.message||'补充域级指标')):''));
 const ranked=M.ranked_domains||[], curve=M.autoregressive_curve||[], names=ranked.map(x=>x.domain);
 const lossCurve=curve.map(x=>names.map(k=>x.proxy_loss)), successCurve=curve.map(x=>names.map(k=>x.proxy_success_rate));
 return cards(['有效域',n(ranked.length),'参与比例更新'],['首选域',ranked[0]?.domain||'—','由梯度、loss、成功率共同决定'],['迭代步数',n(curve.length-1),'自回归规划曲线'],['最大放大',f(M.config?.max_ratio??3,2)+'×','相对基础比例'])+
 panel('域级排序','梯度越接近 benchmark、loss 越高或仿真成功率越低，优先级越高。',table(['域','梯度余弦','loss','成功率','基础比例','建议比例'],ranked.map(x=>tr([esc(x.domain),f(x.gradient_cosine,3),f(x.loss,3),x.success_rate==null?'—':pct(x.success_rate),pct(x.base_proportion),pct(x.recommended_proportion)]))))+
 grid(panel('自回归 loss 曲线','这是基于域级统计的规划曲线，真实 benchmark 反馈后再更新。',curve.length?lines([curve.map(x=>x.proxy_loss)],['加权 proxy loss'],{range:curve.length-1}):blank('无曲线')),
  panel('自回归成功率曲线','缺少成功率的域不参与该曲线。',curve.some(x=>x.proxy_success_rate!=null)?lines([curve.map(x=>x.proxy_success_rate)],['加权仿真成功率'],{range:curve.length-1,zero:true}):blank('当前没有成功率输入')),true)+
 soft('下一轮将实际训练 loss、仿真成功率和梯度写回同一 metrics JSON，再生成新的比例曲线。');
}
function mixtureWeights(samples,name,multipliers){
 const original=samples.map(r=>r.score.probabilities[name]);
 const raw=original.map((p,i)=>p*['dataset','skill','cluster'].reduce((a,k)=>a*(multipliers.get(k+'|'+samples[i][k])??1),1));
 const cap=samples.map(r=>3*r.score.probabilities.baseline);
 const values=raw.map(()=>0);
 let pending=raw.map((q,i)=>i).filter(i=>raw[i]>0),remaining=1;
 if(add(pending,i=>cap[i])<1-1e-11)return null;
 while(pending.length&&remaining>1e-13){
  const s=add(pending,i=>raw[i]),saturated=pending.filter(i=>remaining*raw[i]/s>=cap[i]);
  if(!saturated.length){for(const i of pending)values[i]=remaining*raw[i]/s;break}
  for(const i of saturated){values[i]=cap[i];remaining-=cap[i]}
  const full=new Set(saturated);pending=pending.filter(i=>!full.has(i))
 }
 return values
}
function payload(){
 const probs=mixtureWeights(train,recipe,adjust);
 if(!probs)return null;
 return {...D.identity,recipe,probabilities:Object.fromEntries(train.map((r,i)=>[r.id,probs[i]]))}
}
function mix(){
 if(!ok)return blank(P.reason);
 scope=train;listOrder='weight';
 const sliders=group(train,customGroup).map(([k,rs],i)=>{
  const field=customGroup+'|'+k;
  return `<label class="slider"><b class="ellipsis" title="${esc(k)}">${esc(pretty(k))}</b><input type="range" min="0" max="3" step="0.05" data-key="${esc(field)}" value="${adjust.get(field)??1}" aria-label="${esc(k)} 相对权重"><span id="m${i}"></span><span>${pct(add(rs,r=>r.score.probabilities.baseline),1,2)}</span><span id="p${i}"></span></label>`
 }).join('');
 return `<div id="mixNumbers"></div>`
 +panel('选择起始配方','先选一组已实跑配方，再用下方滑块微调。',switcher('recipe',P.recipes.map(o=>[o.id,o.label]),recipe)+`<div id="mixInfo" class="soft"></div>`,link('#feedback','比较实验 →'))
 +panel('调整采样权重','多个维度的倍率相乘后归一化，单窗对的概率上限为均匀基线的 3 倍。',`<div class="scroll"><div class="sliders"><div class="slider heads"><b>分组</b><b>相对权重</b><span>倍率</span><span>均匀占比</span><span>调整后</span></div>${sliders}</div></div><div id="mixWarnings"></div>`,
 choose('customGroup',[['skill','按主技能'],['dataset','按数据集'],['cluster','按轨迹簇']],customGroup,'调整维度')+dot('reset','重置倍率'))
 +grid(panel('采样去向','按当前概率汇总 · 点击查看训练片段','<div id="shares"></div>'),
 panel('试算抽样','有放回、按有效窗对采样。只含训练集。',`<div class="slots">${choose('drawCount',['128','1024','4096','16384'].map(k=>[k,k+' 个窗对']),'4096','抽样数')}${dot('simulate','模拟抽样')}</div><div id="drawResult"></div><div class="sub">导出概率可由分析命令重新训练。浏览器试训从同一预热模型开始，单轮训练只评估验证集。</div><div class="slots" style="margin-top:14px">${dot('saveRecipe','下载配比','primary')}${dot('trial','浏览器试训')}${dot('experiment','保存并重跑')}</div><p id="rerunHelp" class="sub"></p>`),true)+'<div id="localResult" aria-live="polite"></div>'
}
function updateMix(){
 actions=[];
 $('localResult').innerHTML='';lastTrial=null;
 const obj=payload(),g=group(train,customGroup), id=recipe,base=P.recipes.find(r=>r.id===id);
 document.querySelector('[data-do="experiment"]').hidden=!live;
 document.querySelector('[data-do="trial"]').disabled=!D.browser||!obj;
 const b=P.splits.train.pairs;
 for(const name of ['simulate','saveRecipe','experiment'])document.querySelector('[data-do="'+name+'"]').disabled=!obj||(name==='experiment'&&(!live||analysisBusy));
 $('drawResult').innerHTML='';$('shares').innerHTML='';
 $('mixWarnings').innerHTML=obj?'':soft('剩余片段不足以满足 3 倍上限，请恢复部分权重。');
 $('mixInfo').textContent=adjust.size?'自定义试算 · 已调整 '+adjust.size+' 项倍率，尚未训练。各维度修改会保留，切换起始配方会清空。':'起始配方验证 MSE 为 '+f(base.validation_loss,4)+' cm²。倍率 1.00 表示保持当前配方。';
 $('rerunHelp').textContent=live?'运行会保留既有清单，并更新本页实验快照。':'离线复跑命令　.venv/bin/python -m pyramid analyze --recipe <配比.json>';
 for(const [i,[k,rs]] of g.entries()){
  $('m'+i).textContent=f(adjust.get(customGroup+'|'+k)??1)+'×';
  $('p'+i).textContent=obj?pct(add(rs,r=>obj.probabilities[r.id]),1,2):'—'
 }
 const ess=obj?1/add(train,r=>obj.probabilities[r.id]**2/r.score.pairs):null;
 $('mixNumbers').innerHTML=cards(['训练片段',n(train.length),'来源分组后划分'],['可抽窗对',n(b),'相邻双手测量窗'],['有效样本量',obj?n(Math.round(ess)):'—','按窗对的逆概率平方和'],['分布效率',obj?pct(ess,b):'—','有效样本量 / 可抽窗对']);
 if(obj){
  $('shares').innerHTML=bars(g,{get:(k,rs)=>add(rs,r=>obj.probabilities[r.id]),text:x=>pct(x,1,2),color:colors[1]});
  simulate(obj)
 }
}
let lastTrial=null;
function localTrial(){
 const obj=payload(),host=$('localResult'),btn=document.querySelector('[data-do="trial"]');
 if(!obj||!D.browser||btn.disabled)return;
 btn.disabled=true;host.innerHTML=soft('正在本机训练位移预测模型…');
 requestAnimationFrame(()=>setTimeout(()=>{
  if(!host.isConnected||JSON.stringify(payload())!==JSON.stringify(obj))return;
  try{
   const result=runTrial(D.browser,obj.probabilities);
   const base=P.recipes[0],delta=result.validation_loss/base.validation_loss-1;
   lastTrial={identity:D.identity,recipe:obj,validation_loss:result.validation_loss,curve:result.curve,baseline:base.validation_loss};
   $('mixInfo').textContent='已完成本地试训 · 末步验证 MSE '+f(result.validation_loss,4)+' cm²。更改倍率后请重新试训。';
   host.innerHTML=panel('本地试训结果','同一训练划分、预热模型与采样随机数 · '+P.budget.steps+' 步 · 无测试集输入',
    '<div class="heroLine"><b>'+f(result.validation_loss,4)+' cm²</b><span>相对逐窗均匀 '+(delta>0?'+':'')+pct(delta,1,3)+'</span></div>'+
     lines([base.curve,result.curve],['均匀基线','当前配比'],{range:P.budget.steps}),dot('trialExport','导出本轮记录'));
   host.scrollIntoView({behavior:'smooth',block:'nearest'});
  }catch(err){host.innerHTML=soft('未能完成试训 · '+err.message)}
  finally{btn.disabled=false}
 },0))
}
function simulate(obj){
 const count=Number($('drawCount').value),p=obj.probabilities;
 let seed=D.identity.seed>>>0,acc=0;
 const cdf=train.map(r=>acc+=p[r.id]),freq=new Map();
 for(let i=0;i<count;i++){
  seed=(Math.imul(seed,1664525)+1013904223)>>>0;
  const q=seed/4294967296;
  let l=0,h=cdf.length-1;
  while(l<h){const m=(l+h)>>>1;if(cdf[m]>q)h=m;else l=m+1}
  const k=train[l].dataset;freq.set(k,(freq.get(k)||0)+1)
 }
 $('drawResult').innerHTML=table(['数据源','预期占比','模拟次数'],group(train,'dataset').map(([k,rs])=>tr([esc(pretty(k)),pct(add(rs,r=>p[r.id]),1,2),n(freq.get(k)||0)])))+small('预览种子 '+D.identity.seed+' · 实验使用独立采样序列')
}
function feedback(){
 if(!ok)return blank(P.reason);
 const best=P.recipes.find(r=>r.id===P.selected),base=P.recipes[0],change=P.test_loss/P.baseline_test_loss-1;
 const stability=P.stability?.recipes||[];
 const repeat=P.stability?.runs;
 const weakest=P.validation_by_skill;
 const holdout=pool.filter(r=>r.score.split==='validation');
 scope=holdout;
 const crossCount=T.pairs.filter(cross).length;
 return cards(['主实验验证优选',best.label,'末步验证误差最小'],['验证误差',f(best.validation_loss,4),'均匀基线 '+f(base.validation_loss,4),'cm²'],['测试误差',f(P.test_loss,4),'均匀基线 '+f(P.baseline_test_loss,4),'cm²'],['测试相对变化',(change>0?'+':'')+pct(change,1,3),'负值代表误差降低'])
 +`<div class="hint ${change>=0?'warn':''}">${change>=0?'该次测试未显示优选配方优于均匀基线。保留均匀方案作对照。':'该次测试误差低于基线，仍需独立复核。'} ${esc(splitNote())}。${crossCount} 对互近候选跨划分，仅作为复核线索。</div>`
 +grid(panel('验证损失曲线','横轴为训练步数，纵轴为每轴位移 MSE（cm²），越低越好',lines(P.recipes.map(r=>r.curve),P.recipes.map(r=>r.label),{range:P.budget.steps})),
 panel('数据划分','同一源记录不可跨集合，归一化与聚类仅拟合训练集。',table(['用途','片段','相邻窗对'],Object.entries(P.splits).map(([k,s])=>tr([phases[k],n(s.episodes),n(s.pairs)],filterAction(phases[k]+'集',pool.filter(r=>r.score.split===k)))))+soft(P.model+'。'+P.target+'。预热 '+P.budget.warmup+' 步，每组再训练 '+P.budget.steps+' 步，每步 '+P.budget.batch_size+' 个窗对。'+(repeat?'固定划分与配比，改变初始化和抽样重复 '+repeat+' 次。':''))))
 +panel('配方比较','主实验按验证误差选取，测试集只比较基线与优选配方。重复实验只报告验证结果。',table(['采样方案','主实验验证 MSE','有效窗对数','重复验证均值 ± 标准差','胜出','配比文件'],P.recipes.map(r=>{
  const rep=stability.find(o=>o.id===r.id);
  return tr([esc(r.label)+' '+(r===best?badge('验证优选','good'):''),f(r.validation_loss,4),n(Math.round(r.ess)),rep?f(rep.mean,4)+' ± '+f(rep.std,4):'—',rep?n(rep.wins)+' / '+repeat:'—',download(r.id+'.json','JSON')])
 })),link('#mix','调整配比 →'))
 +panel('按主技能排查验证误差','按验证 MSE 从高到低。样本少或误差高时，先复核轨迹、标签和设备偏差，再判断是否补采。',table(['技能','训练片段','验证窗对','验证误差 · cm²','相对水平','检查入口'],weakest.map(w=>{
 const rs=holdout.filter(r=>r.skill===w.skill);
 return tr([esc(w.skill),n(train.filter(r=>r.skill===w.skill).length),n(w.pairs),f(w.loss,3),`<span class="track" style="min-width:100px"><span class="bar" style="--mark:#dc9252;width:${pct(w.loss,weakest[0].loss||1)}"></span></span>`,`<button class="flat" ${filterAction('验证 · '+w.skill,rs)}>查看样本</button>`])
 })),dot('priorities','导出排查表'))
}
function diversity(){
 const dims=D.diversity?.dimensions||{};
 const entries=Object.entries(dims);
 if(!entries.length)return blank('当前分析运行没有多样性指标。');
 const label={dataset:'数据集',kind:'数据类型',skill:'技能',object:'物体',scene:'场景',context:'环境',cluster:'轨迹簇'};
 const cluster=dims.cluster||{}, missing=entries.reduce((s,[,m])=>s+(m.missing_count||0),0), total=entries.reduce((s,[,m])=>s+(m.count||0),0);
 return cards(['统计片段',n(dims.dataset?.count||0),'同一分析批次'],['标签维度',n(entries.length),'离散标签与轨迹簇'],['轨迹有效类别',n(cluster.effective_number||0),'exp(熵)'],['缺失标签',pct(missing,total),'跨维度合计'])
  +panel('离散域多样性','熵越高表示分布越均衡，有效类别数为 exp(Shannon entropy)，覆盖率按词表或已拟合簇数计算。',table(['维度','类别数','熵 · nats','有效类别数','覆盖率','缺失率','最大占比'],entries.map(([key,m])=>tr([label[key]||key,n(m.category_count),f(m.entropy_nats,3),f(m.effective_number,2),pct(m.coverage),pct(m.missing_share),pct(m.top_share)]))))
  +panel('主要类别','点击此处查看原始计数，缺失标签保持为“未知”。',entries.map(([key,m])=>`<div class="soft"><b>${esc(label[key]||key)}</b>　${Object.entries(m.counts||{}).slice(0,8).map(([k,v])=>esc(k)+' '+n(v)).join('　·　')}</div>`).join(''));
}
const pages={source,align,qa,annotation,robot,tags,diversity,trajectory,gradient,domainmix,mix,feedback};
const stageFile={tags:['tags.jsonl','片段标签'],diversity:['diversity.json','多样性指标'],trajectory:['trajectories.jsonl','轨迹特征'],gradient:['scores.jsonl','梯度与权重'],domainmix:['domain_mix.json','域级配比'],mix:['train.jsonl','验证优选清单'],feedback:['draws.jsonl','验证优选抽样']};
function library(reset=false){
 if(reset){page=0;query=''}
 const holder=$('library');
 if(stage==='robot'||(!ok&&['gradient','mix','feedback'].includes(stage))){holder.innerHTML='';return}
 if(reset)holder.innerHTML=`<section class="panel" style="margin-top:16px">${head('样本明细',scopeName,`<input id="query" type="search" aria-label="搜索片段" placeholder="搜索 ID、指令或标签">${dot('all','清除筛选','flat')}${dot('export','导出筛选') }`)}<div id="results"></div></section>`;
 const found=filterRows();
 const pages=Math.max(1,Math.ceil(found.length/10));
 page=Math.max(0,Math.min(pages-1,page));
 const mode=stage==='mix'||stage==='gradient',mass=stage==='mix'?payload()?.probabilities:null;
 if(listOrder==='cosine')found.sort((a,b)=>(a.score?.cosine??2)-(b.score?.cosine??2));
 if(mass)found.sort((a,b)=>(mass[b.id]||0)-(mass[a.id]||0));
 const optional=stage==='mix'?['窗对','片段概率','每对倍率']:stage==='gradient'?['MSE','梯度范数','余弦']:['物体候选','双手活动','分级'];
 $('results').innerHTML=(!found.length?blank('没有匹配片段，试试更短的关键词。'):table(['原始指令与 ID','数据集','主技能',...optional,''],found.slice(10*page,10*page+10).map(r=>{
  const m=r.score;
  const info=mode?stage==='mix'?[n(m?.pairs),mass?pct(mass[r.id],1,4):'—',mass?f(mass[r.id]/m.probabilities.baseline,3)+'×':'—']:[f(m?.loss),f(m?.norm),`<span class="${m?.cosine<0?'danger':'ok'}">${f(m?.cosine,4)}</span>`]:[esc(r.object),esc(r.coordination),badge(r.grade,r.published?'good':'orange')];
  return tr([`<b class="ellipsis" title="${esc(r.task)}">${esc(r.task||'无任务文本')}</b><small class="ellipsis">${esc(r.id)}</small>`,esc(pretty(r.dataset)),esc(r.skill),...info,'<button class="flat">详情 ›</button>'],rowAction(r.i))
 })))+`<div class="pagenav">${small('共 '+n(found.length)+' 条')}<button data-do="prev" ${!page?'disabled':''}>上一页</button>${page+1} / ${pages}<button data-do="next" ${page===pages-1?'disabled':''}>下一页</button></div>`;
}
function filterRows(){
 const q=query.trim().toLowerCase();
 return scope.filter(r=>!q||[r.id,r.task,r.dataset,...r.tags.skills,...r.tags.objects,r.cluster,r.context,r.motion,r.coordination].join(' ').toLowerCase().includes(q))
}
function detail(i){
 const r=rows[i],s=r.score,t=r.trajectory;
 const match=Object.entries(r.tags.matches).flatMap(([k,a])=>a.map(o=>esc(o.text)+' → '+esc(o.label))).join('　·　');
 const evidence=r.tags.verified.map(v=>tr([esc(v.type),'F'+v.start+'–'+v.end,esc(v.value)]) );
 const next=t&&byId.get(t.nearest_id);
 const path='../annotations/runs/'+D.identity.token+'/units/'+r.id.split('/').map(encodeURIComponent).join('/')+'/index.html';
 $('detail').innerHTML=head('片段证据',r.id,dot('close','关闭'))+`<h2>${esc(r.task||'未提供指令')}</h2><div class="slots" style="margin-top:11px">${badge(pretty(r.dataset))}${badge(r.grade+' 级',r.published?'good':'orange')}${badge(r.n+' 帧 · '+r.fps+' fps')}${badge(s?phases[s.split]+'集':'未进入代理训练')}</div>`
 +'<h3>指令候选</h3>'+soft(match||'没有命中受控词表。')
 +'<h3>轨迹测量</h3>'+table(['形式','活动','方向','夹爪','窗口数'],[tr([esc(r.motion),esc(r.coordination),esc(r.direction),esc(r.gripper),n(r.counts.measurements)])])
 +(t?lines([0,1].map(j=>t.speed_mps.map(v=>v[j])),['左手速度 · m/s','右手速度 · m/s'],{zero:true,height:184})+soft(r.cluster+' · 测量覆盖 '+f(t.duration_s)+' s · 双手总路程 '+f(t.path_m)+' m')+(next?`<button class="flat" ${rowAction(next.i)}>最近邻 ${esc(next.id.split('/').pop())} · 相似度 ${f(t.similarity,3)} ↗</button>`:''):'')
 +'<h3>核验语义</h3>'+(evidence.length?table(['层级','区间','内容'],evidence):small('没有通过核验的视觉语义。'))
 +(s?.split==='train'&&ok?'<h3>样本梯度</h3>'+soft('预热 MSE '+f(s.loss,4)+' cm² · 梯度范数 '+f(s.norm,4)+' · 验证方向余弦 '+f(s.cosine,4))+table(['配方','片段概率','单窗对概率'],P.recipes.map(o=>tr([esc(o.label),pct(s.probabilities[o.id],1,5),pct(s.pair_weights[o.id],1,7)]))):'')
 +(r.reasons?.length?'<h3>核验记录</h3>'+soft(r.reasons.join(' · ')):'')+link(path,'打开原始标注证据 ↗','primary');
 if(!$('detail').open)$('detail').showModal();$('detail').scrollTop=0
}
function render(){
 const idx=sections.findIndex(x=>x[0]===stage),[,short,title,sub]=sections[idx];
 document.title=short+' · Pyramid';
 actions=[];scope=rows;scopeName='当前层全部片段';listOrder='default';
 $('layers').innerHTML=sections.map(([id,name],i)=>(i===0?'<small>数据处理</small>':i===5?'<small>分布与采样</small>':'')+`<a href="#${id}" ${id===stage?'aria-current="page"':''}><b>${String(i+1).padStart(2,'0')}</b>${name}</a>`).join('');
 const output=stageFile[stage];
 const button=output&&(ok||!['mix','feedback'].includes(stage))?download(...output):download('summary.json','分析摘要');
 $('page').innerHTML=`<div class="head"><div><h1>${title}</h1><p>${esc(sub)}</p></div><div class="actions">${button}<button data-do="rebuild" class="primary" ${!live?'hidden':''} ${analysisBusy?'disabled':''}>更新分析</button></div></div>`+pages[stage]();
 if(stage==='mix'&&ok)updateMix();
 if(stage==='robot'&&$('preview'))$('preview').onerror=()=>{$('movieError').hidden=false};
 library(true);
 $('tail').innerHTML=small('离线快照 · '+D.created.slice(0,16).replace('T',' ')+' · 种子 '+D.identity.seed)+link('#'+sections[(idx+1)%sections.length][0],(idx===9?'回到':'下一层 · ')+sections[(idx+1)%sections.length][1]+' →');
 const item=$('layers').querySelector('[aria-current]');
 if(item&&innerWidth<=980)$('layers').scrollLeft=item.offsetLeft-40
}
function go(){
 stage=sections.find(v=>v[0]===location.hash.slice(1))?.[0]||'tags';
 render();scrollTo(0,0)
}
function save(obj,filename,lines=false){
 const text=lines?obj.map(x=>JSON.stringify(x)).join('\n')+'\n':JSON.stringify(obj,null,2);
 const el=document.createElement('a');
 el.href=URL.createObjectURL(new Blob([text],{type:'application/json'}));el.download=filename;el.click();
 setTimeout(()=>URL.revokeObjectURL(el.href),5000)
}
function notifyUser(t){
 $('notice').textContent=t;$('notice').hidden=!t;
}
async function checkBatch(){
 if(!web)return;
 try{
  const res=await fetch('../annotations/current.json',{cache:'no-store'});
  if(!res.ok)return;
  const marker=await res.json();
  if(!analysisBusy&&marker.token&&(marker.token!==D.identity.token||marker.summary_sha256!==D.identity.summary_sha256)){
   notifyUser('已发布新的标注批次。当前页面仍展示 '+D.identity.token+' 的结果，请更新分析后再生成新配比。');
  }
 }catch{}
}
async function service(){
 if(!web)return;
 try{
  const res=await fetch('/api/analysis',{cache:'no-store'});
  if(!res.ok)return;
  const status=await res.json();
  if(!status.live)return;
  live=true;analysisBusy=status.state==='running';
  if(analysisBusy){
   notifyUser(status.message||'正在运行分析');setTimeout(service,1700)
  }else if(status.state==='complete'&&status.run&&status.run!==D.run){
   const target=new URL(location.href);
   if(target.searchParams.get('v')!==status.run){target.searchParams.set('v',status.run);location.replace(target.href);return}
  }else if(status.state==='error')notifyUser(status.message);
  const btn=document.querySelector('[data-do="rebuild"]');
  btn.hidden=false;btn.disabled=analysisBusy;
  if(stage==='mix'&&ok){
   const start=document.querySelector('[data-do="experiment"]');
   start.hidden=false;start.disabled=analysisBusy||!payload()
  }
 }catch{if(analysisBusy)notifyUser('服务暂时不可用，请刷新页面查看运行结果。')}
}
async function rebuild(custom){
 try{
  const key=(await(await fetch('/api/info',{cache:'no-store'})).json()).key;
  const res=await fetch('/api/analysis/build',{method:'POST',headers:{'Content-Type':'application/json','X-Pyramid':key},body:JSON.stringify(custom?{recipe:payload()}:{})});
  const r=await res.json();if(!res.ok)throw Error(r.error||'请求未能提交');
  notifyUser('已提交实验，当前结果保留至新批次校验完成。');scrollTo(0,0);await service()
 }catch(e){notifyUser(e.message);scrollTo(0,0)}
}
document.addEventListener('click',e=>{
 const t=e.target.closest('[data-do]');if(!t)return;
 const a=t.dataset.do,v=t.dataset.v;
 if(a==='detail')detail(+v);
 if(a==='close')$('detail').close();
 if(a==='filter'){
  const action=actions[+v];scope=action.items;scopeName=action.label;library(true);
  $('library').scrollIntoView({behavior:'smooth',block:'start'})
 }
 if(a==='all')render();
 if(a==='prev'||a==='next'){page+=a==='next'?1:-1;library()}
 if(a==='matrix'){matrixKind=v;render()}
 if(a==='recipe'){recipe=v;adjust.clear();render()}
 if(a==='reset'){adjust.clear();render()}
 if(a==='simulate'&&payload())simulate(payload());
 if(a==='export')save(filterRows().map(({i,...r})=>r),'pyramid-'+stage+'.jsonl',true);
 if(a==='pairs')save(T.pairs.map(r=>({...r,cross_split:cross(r)})),'near-pairs.jsonl',true);
 if(a==='priorities')save(P.validation_by_skill,'validation-skills.json');
 if(a==='trial'&&payload())localTrial();
 if(a==='trialExport'&&lastTrial)save(lastTrial,'pyramid-trial.json');
 if(a==='saveRecipe'&&payload())save(payload(),'pyramid-recipe.json');
 if(a==='experiment')rebuild(true);
 if(a==='rebuild')rebuild(false);
});
document.addEventListener('input',e=>{
 const t=e.target;
 if(t.id==='query'){query=t.value;page=0;library()}
 if(t.dataset.key){const k=t.dataset.key;if(+t.value===1)adjust.delete(k);else adjust.set(k,+t.value);updateMix();library()}
});
document.addEventListener('change',e=>{
 const t=e.target;
 switch(t.id){
 case 'tagRow':tagRow=t.value;break;
 case 'tagCol':tagCol=t.value;break;
 case 'tagDim':tagDim=t.value;break;
 case 'tagScope':tagScope=t.value;break;
 case 'customGroup':customGroup=t.value;break;
 case 'robotSelect':robotIdx=+t.value;break;
 case 'drawCount':if(payload())simulate(payload());return;
 default:return
 }
 render()
});
if(!web)document.querySelectorAll('.web').forEach(x=>x.hidden=true);
$('batch').innerHTML='标注批次<code>'+esc(D.identity.token)+'</code>分析版本<code>'+esc(D.run)+'</code>'+download('summary.json','实验记录');
window.addEventListener('hashchange',go);
go();service();checkBatch();
