(() => {
 'use strict';
 const $=id=>document.getElementById(id), data=window.STUDY;
 const translatable=[...document.querySelectorAll('[data-zh]')].map(node=>[node,node.textContent]);
 let zh=/^zh/i.test(navigator.language),source=0,step=1,recipe=3;
 const query=new URLSearchParams(location.search);
 if(query.has('lang'))zh=query.get('lang')==='zh';
 const tr=(en,cn)=>zh?cn:en;
 const skillNames={放置:'Place',折叠:'Fold',拿取:'Pick up',取出:'Take out',打开:'Open',更换:'Replace',推动:'Push',关闭:'Close',清理:'Clear',卷起:'Roll up',擦洗:'Scrub',摆正:'Align',放回:'Put back'};
 const name=s=>zh?s:skillNames[s];
 const n=v=>v.toLocaleString('en-US'),dec=x=>x.toFixed(4),pct=x=>(100*x).toFixed(2)+'%';
 function buttons(id,items,index,callback){
   const parent=$(id);
   parent.innerHTML=items.map((item,i)=>`<button data-item="${i}" aria-pressed="${i===index}">${item}</button>`).join('');
   parent.onclick=e=>{
     const item=e.target.closest('button[data-item]');if(!item)return;
     Array.from(parent.children).forEach(x=>x.setAttribute('aria-pressed',String(x===item)));
     callback(Number(item.dataset.item));
   };
 }
 const sources=[
  [['HiFi-UMI-2K',1127,1127],['Hy-UMI',3,3],['FastUMI-100K',0,6]],
  [['EgoTouch',2,2]],[['ALOHA transfer cube',0,1]],[['SO-101',0,2]]
 ];
 function profiles(){
   const rows=[
    [tr('UMI · a common hand frame','UMI · 统一双手坐标架'),tr('For supported bimanual records, both hands use the first valid right-hand pose as the origin. We preserve the inverse transform. Six FastUMI samples lacked sufficient axis or shared-frame evidence.','对可对齐的双手记录，以首个有效右手位姿为锚点，并保存逆变换。6 条 FastUMI 样本的轴定义或共同参考系证据不足，保留原始几何信息并隔离。'),['Parquet','xyz · m','xyzw',tr('Validity mask','有效掩码')]],
    [tr('Ego · video without actions','Ego · 保留纯视频'),tr('We retain camera frames, timing and the task text. We check decoding, drift, missing frames, blackouts and freezes. A video-only clip has no robot command column.','保留相机帧、时间戳与任务文本，检查解码、漂移、缺帧、黑屏和冻结。纯视频片段没有机器人控制指令列。'),['MP4',tr('Frame clock','帧时钟'),tr('Instruction','任务指令')]],
    [tr('Simulation · declared limits','仿真 · 关节与夹爪范围'),tr('The simulator exported joint states, targets and images. We kept the recorded numbers when gripper readings exceeded the declared range and held the episode for review.','仿真导出关节状态、控制目标和图像。发现夹爪读数超出声明范围后，我们保留了原始数值，将这一片段隔离。'),['MP4',tr('Joint states','关节状态'),tr('Targets','控制目标')]],
    [tr('Hardware · explicit units','真机 · 先确认单位'),tr('Joint positions, commands and cameras retain their device-specific metadata. Both episodes lacked sufficient evidence for the joint units. They received no sampling weight.','保留关节位置、指令、相机及设备元数据。两个片段都缺少足够的关节单位证据，因此没有分配采样权重。'),[tr('Units','单位'),tr('Jumps','跳变'),tr('Command freezes','指令冻结')]]
   ];
   $('anchorPath').hidden=source!==0;
   $('conversion').querySelector('.caption').hidden=source!==0;
   const [title,body,tags]=rows[source];
   $('profile').innerHTML=`<h3>${title}</h3><p>${body}</p>`+tags.map(t=>`<span class="tag">${t}</span>`).join('');
   $('sourceCounts').innerHTML='<div class="row legends" style="margin:2px 0 21px"><span class="green">'+tr('Passed / total','通过 / 总数')+'</span><span class="orange">'+tr('Held','保留待复核')+'</span></div>'+sources[source].map(([label,p,total])=>`<div class="dataLine"><div class="row"><b>${label}</b><span>${n(p)} / ${n(total)}</span></div><div class="bar"><i style="width:${p*100/total}%"></i></div></div>`).join('');
 }
 function steps(){
   const stages=[
   [tr('Time-aligned observations','按时间对齐观测'),tr('Motion changes, gripper events, optical flow and optional action boundaries propose intervals. The pipeline measures displacement and rotation from available signals.','结合轨迹变化、夹爪事件、光流及可选的动作边界检测提出区间。位移、旋转来自可用的测量信号。'),tr('A gap in valid states breaks the window. The pipeline never interpolates across it.','有效状态一旦中断就切开运动窗，不跨缺口插值。')],
   [tr('Subtask · What is the goal?','子任务 · 当前目标是什么？'),tr('A vision-language model reads ordered keyframes and proposes a goal, object, completion criterion and outcome. A separate visual check evaluates the goal and its outcome.','视觉语言模型读取按时间排序的关键帧，提出目标、物体、完成条件与结果。独立的视觉复核分别检查目标和结果。'),tr('If the goal is visible but completion is uncertain, retain the goal and mark the outcome unknown.','如果目标可见而完成状态不清楚，保留目标并将结果标为未知。')],
   [tr('Motion CoT · How do the hands move?','Motion CoT · 双手怎样完成动作？'),tr('Within a supported subtask, the model records the starting relation, each hand’s action, coordination and intended change. The verifier compares visible endpoints with measured direction.','在已通过的父任务内部，记录初始关系、左右手动作、双手配合与预期变化。核验器将首尾帧证据与实测方向做对照。'),tr('A motion outside its parent interval, with weak visibility or an inconsistent direction, is withheld.','超出父区间、可见性不足或方向冲突的动作不进入监督清单。')],
   [tr('Independent supervision manifests','各类监督分别导出'),tr('Separate eligibility checks admit measurements, language, goal images and sensor events. Failed proposals stay traceable through diagnostics.','分别检查运动测量、语义、目标图和传感器事件的可用性。未通过的候选及原因保留在诊断记录中。'),tr('Closing fingers alone cannot prove contact. A rejected description can still leave usable measurements.','夹爪闭合不能证明物理接触。语义核验未通过的片段仍可能具有可用的运动测量。')]
   ];
   const [title,body,gate]=stages[step];
   $('stage').innerHTML=`<div><h3>${title}</h3><p>${body}</p></div><div><span class="fixed">${tr('Evidence rule','证据规则')}</span><p>${gate}</p></div>`;
 }
 let pair=data.matrix.flat().indexOf(Math.min(...data.matrix.flat()));
 function showCell(k){
   const total=data.skills.length,i=Math.floor(k/total),j=k%total,value=data.matrix[i][j];
   const a=data.shares[i],b=data.shares[j];
   $('heatmap').querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed','false');
   $('heatmap').querySelector('[data-k="'+k+'"]').setAttribute('aria-pressed','true');
   $('heatValue').innerHTML=`<h3>${name(a.name)} × ${name(b.name)}</h3><b>${value.toFixed(3)}</b><p>${a.episodes} / ${b.episodes} ${tr('training episodes','条训练片段')}</p>`;
   pair=k;
 }
 function matrix(){
   const ss=data.skills;
   let html='<span></span>'+ss.map(s=>`<span class="axis top">${name(s)}</span>`).join('');
   data.matrix.forEach((row,i)=>{
    html+=' <span class="axis">'+name(ss[i])+'</span>';
    row.forEach((v,j)=>{
     const c=v>=0?'8,117,101':'187,85,44',label=name(ss[i])+' × '+name(ss[j])+' · '+v.toFixed(3);
     html+=`<button style="background:rgba(${c},${.06+Math.abs(v)*.94})" data-k="${i*ss.length+j}" aria-label="${label}" title="${label}"></button>`;
    });
   });
   $('heatmap').innerHTML=html;
   const select=e=>{if(e.target.matches('button'))showCell(Number(e.target.dataset.k))};
   $('heatmap').onclick=select;
   $('heatmap').onfocusin=select;
   showCell(pair);
 }
 const recipeNames=()=>[tr('Uniform','逐窗均匀'),tr('Coverage','覆盖均衡'),tr('Gradient','梯度对齐'),tr('Combined','联合配方')];
 function comparison(){
   const r=data.recipes[recipe],ns=recipeNames(),base=data.recipes[0];
   const x=i=>43+44*i,y=v=>13+(42-v)*26;
   const line=(o,col,dash='')=>`<polyline points="${o.curve.map((v,i)=>x(i)+','+y(v)).join(' ')}" stroke="${col}" fill="none" stroke-width="2.6" stroke-dasharray="${dash}"/>`;
   let chart='<g font-family="monospace" font-size="13" fill="#4c636a">';
   for(let v=34;v<=42;v+=2)chart+=`<path d="M43 ${y(v)}h440" stroke="#d9e4de"/><text x="13" y="${y(v)+5}">${v}</text>`;
   for(let i=0;i<=10;i+=2)chart+=`<text x="${x(i)}" y="242" text-anchor="middle">${i*20}</text>`;
   chart+='</g>'+(recipe?line(base,'#85989e','6 4'):'')+line(r,'#087565');
   $('curves').innerHTML=chart+r.curve.map((v,i)=>`<circle cx="${x(i)}" cy="${y(v)}" r="4.5" fill="#087565" stroke="white"><title>${i*20} · ${dec(v)} cm²</title></circle>`).join('');
   $('curveLegend').innerHTML=`<span class="green">${ns[recipe]} · ${dec(r.validation_loss)}</span>`+(recipe?`<span class="grey">${ns[0]} · ${dec(base.validation_loss)}</span>`:'');
   $('weights').innerHTML=data.shares.map(s=>`<div class="weight" title="${ns[0]} · ${pct(s.baseline)}"><span>${name(s.name)}</span><div class="bar p" style="--base:${250*s.baseline}%"><i style="width:${250*s[r.id]}%"></i></div><b>${pct(s[r.id])}</b></div>`).join('');
   const explanations=[tr('Every eligible training pair has equal probability. Longer episodes contribute more pairs.','每个有效训练窗对概率相等，较长片段通常贡献更多窗对。'),tr('Boost underrepresented primary skills and trajectory clusters.','提高低频主技能和低频轨迹簇的抽样概率。'),tr('Favour episodes whose gradients agree with the validation objective.','提高与验证目标梯度同向的训练片段权重。'),tr('Multiply the coverage and gradient factors, normalize, then enforce the probability cap.','覆盖度系数与梯度系数相乘，归一化后施加概率上限。')];
   $('recipeExplain').textContent=explanations[recipe]+' '+tr('Dark ticks mark uniform shares. Effective sample size','深色竖线为均匀基线。有效窗对数')+' '+n(Math.round(r.ess))+' / 20,103.';
 }
 function render(){
   document.documentElement.lang=zh?'zh-Hans':'en';
   document.title=tr('Experiment explorer · Pyramid','实验数据浏览器 · Pyramid');
   $('language').textContent=tr('中文','English');
   $('language').lang=tr('zh-Hans','en');
   translatable.forEach(([node,en])=>node.textContent=tr(en,node.dataset.zh));
   for(const a of document.querySelectorAll('a[data-local]')){
     const url=new URL(a.href);
     url.searchParams.set('lang',zh?'zh':'en');
     a.href=url.href;
   }
   window.localizeOverview(zh);
   window.localizeCorpus(zh);
   window.localizeEvidence(zh);
   window.localizeEmbodiment(zh);
   window.localizeTrace(zh);
   buttons('sources',['UMI',tr('Ego video','第一视角'),tr('Simulation','仿真'),tr('Real robot','真机')],source,i=>{source=i;profiles()});profiles();
   buttons('flow',[tr('Segment','分段与测量'),tr('Subtask','子任务'), 'Motion CoT',tr('Field checks','逐字段校验')].map((s,i)=>`<small>0${i+1}</small>${s}`),step,i=>{step=i;steps()});steps();
   matrix();
   buttons('recipes',recipeNames(),recipe,i=>{recipe=i;comparison()});comparison();
   $('scores').innerHTML=data.recipes.map((r,i)=>`<tr class="${r.id==='combined'?'best':''}"><td>${recipeNames()[i]}</td><td>${dec(r.validation_loss)}</td><td>${r.mean.toFixed(3)} ± ${r.std.toFixed(3)}</td><td>${r.wins}/5</td><td>${data.test[r.id]===undefined?'—':dec(data.test[r.id])}</td></tr>`).join('');
 }
 $('language').onclick=()=>{
   zh=!zh;render();
   try{const url=new URL(location.href);url.searchParams.set('lang',zh?'zh':'en');history.replaceState(null,'',url)}catch{}
 };
 $('copy').onclick=async()=>{
   try{await navigator.clipboard.writeText($('commands').textContent);$('copy').textContent=tr('Copied','已复制')}
   catch{const s=window.getSelection();s.selectAllChildren($('commands'));$('copy').textContent=tr('Press Ctrl/Cmd+C','请按 Ctrl/Cmd+C')}
   setTimeout(()=>$('copy').textContent=tr('Copy commands','复制命令'),3000);
 };
 render();
})();
