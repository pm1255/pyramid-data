(() => {
  'use strict';
  const {record:r, tags, quality, ontology}=window.EGO905;
  const {tasks,windows,track,maskAt,at}=window.egoTimeline(r, ontology);
  const {t,zh,lang}=window.publication;
  const $=id=>document.getElementById(id);
  const base='media/ego-905/';
  const movie=$('video');
  const safe=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const pad=(n,k=2)=>String(n).padStart(k,'0');
  const f=n=>'F'+pad(n,3);
  const range=m=>f(m.start)+'–'+pad(m.end,3);
  const statuses=ok=>'<span class="state '+(ok?'accepted':'held')+'">'+(ok?t('Kept','保留'):t('Withheld','未发布'))+'</span>';
  const button=(frame,value,extra='')=>'<button data-frame="'+frame+'" '+extra+'>'+value+'</button>';
  const frames=(ids,m)=>ids.map(n=>button(n,f(n),m?'data-pin="'+m.i+'"':'')).join('');
  const json=x=>'<pre>'+safe(JSON.stringify(x,null,2))+'</pre>';
  const dict={
    放回:'Put back',收手:'Withdraw hand',柜门:'Cabinet door',柜子:'Cabinet',柜门关闭:'Door closed',
    '柜门打开，物体已放入柜内':'Door open and item placed inside',柜屉:'Cabinet or drawer',杂物:'Miscellaneous items',住宅:'Home',放置:'Place',
    伸入:'Reach in',保持静止:'Hold still',靠近:'Approach',抓取:'Grasp',握持:'Hold',收回:'Withdraw',推:'Push',按压:'Press',未知:'Unknown',拉:'Pull',
    '单手操作':'One hand','左手主导':'Left leads','右手主导':'Right leads',
    手在柜内操作物品:'Handling items in cabinet',调整物品位置:'Adjust the item',准备打开储物柜:'Prepare to open cabinet',
    准备开启柜门:'Prepare to open door',锁具被固定在柜门上:'Lock attached to door',柜门未开启:'Door still closed',
    储物柜门被推开:'Door pushed open',物品靠近储物柜:'Bring item closer',水瓶进入储物柜:'Bottle enters cabinet',
    手移出柜门:'Hand moves out',柜门开始关闭:'Door starts closing',准备操作储物柜锁:'Prepare to operate lock',
    准备开启储物柜:'Prepare to open cabinet',手部进入柜内:'Hand enters cabinet',无局部变化:'No local change',
    将物品从柜内移出:'Move item out',门被推开:'Door pushed open',将物品放回储物柜:'Return item to cabinet',
    将物品放入储物柜:'Put item inside',准备放回物品:'Prepare to put item back',手从柜内移出:'Hand leaves cabinet',
    储物柜门轻微开启:'Door opens slightly',将水瓶放入储物柜:'Place bottle inside',
    父任务未通过补充证据核验:'Parent subtask rejected on review',双手静止片段不提供有效动作意图:'Both hands were labeled still',
    未证实物体被放入目标位置:'Placement was not established',
    画面外观突变:'Appearance change',局部运动加速:'Local acceleration',局部运动减速:'Local deceleration',
    'VAGA-ABD 主视角边界概率局部峰值':'VAGA-ABD peak'
  };
  const txt=s=>safe(zh ? s : (dict[s]||s));
  const words={
    subtask:t('Subtask proposal','子任务提议'),verify_goal:t('Goal verification','子任务初审'),review_goal:t('New frames','子任务换帧复核'),
    motion:t('Motion proposal','动作提议'),verify:t('Verification','动作初审'),review_action:t('New frames','动作换帧复核'),retry_motion:t('Issue logged','问题记录')
  };
  const lines=items=>'<dl>'+items.map(([key,value])=>'<div><dt>'+key+'</dt><dd>'+value+'</dd></div>').join('')+'</dl>';
  const motionFields=d=>lines([
    [t('Initial relation','起始关系'),txt(d.relation)],
    [t('Left hand','左手'),txt(d.left)],[t('Right hand','右手'),txt(d.right)],[t('Coordination','双手配合'),txt(d.coordination)],
    [t('Intended effect','预期变化'),txt(d.effect)],[t('Contact','接触可见性'),d.contact==='visible'?t('Visible (visual only)','可见，仅视觉判断'):t('Unknown','未知')]
  ]);
  const grammar=c=>c?'<p class="ontology"><code>'+safe(c.predicate)+'('+safe(c.object)+', '+safe(c.target)+')</code>　'+txt(c.surface_form_zh)+
    '　<span class="state '+(c.release?'accepted':'held')+'">'+(c.release?t('released','已发布'):t('candidate only','仅候选'))+'</span></p>':'';
  function reason(m){
    if(!m.task.publish) return t('The parent subtask was rejected.','父任务未通过补充核验');
    if(m.calls.some(c=>c.stage==='review_action'&&!c.result.supported)) return t('Rejected on frame resampling','换帧复核未通过');
    if(m.calls.some(c=>c.stage==='verify'&&c.result.actions_supported[0]===false)) return t('Action verification failed','动作核验未通过');
    return txt(m.rejection||'未知');
  }
  function callList(calls,m){
    return '<div class="calls">'+calls.map(c=>{
      const label=c.model?c.model.split('-')[2]:'';
      const x=c.result;
      let flags='';
      if(x){
        const fields={goal_supported:t('Goal','目标'),outcome_supported:t('Outcome','结果'),object_ok:t('Object','对象'),
          action_ok:t('Action','动作'),end_ok:t('End state','终态'),actions_supported:t('Action','动作'),supported:t('Supported','支持')};
        flags=Object.entries(fields).filter(([key])=>key in x).map(([key,value])=>{
          const yes=Array.isArray(x[key])?x[key][0]:x[key];
          return '<span class="'+(yes?'yes':'no')+'">'+value+(yes?' ✓':' ×')+'</span>';
        }).join('　');
      }
      let content;
      if(c.stage==='motion') content=motionFields(x);
      else if(c.stage==='subtask') content=lines([[t('Goal','目标'),txt(x.goal)],[t('Object','对象'),txt(x.object)],[t('Success if','完成条件'),txt(x.criterion)],[t('Proposed result','候选结果'),safe(x.outcome)]]);
      else content='<p>'+safe(c.issue||x.finding)+'</p>';
      return '<div><div class="split"><b>'+label+'　'+words[c.stage]+(c.attempt?' · '+t('Retry ','重试 ')+c.attempt:'')+'</b><span>'+flags+'</span></div>'+
        content+(c.frames?'<div class="evidence">'+frames(c.frames,m)+'</div>':'')+'</div>';
    }).join('')+'</div>';
  }

  $('source-link').href=r.url;
  const last=r.frames-1;
  const jumpTo=m=>button(m.start,range(m)+' ↗');
  const player=$('viewer');
  let active=null, current=-1, pin=null, stopAt=null, drawMask=true;
  function playerDetail(m){
    const s=m.task;
    const kept=m.publish_semantic;
    const c=m.canonical;
    const taskCanonical=s.canonical;
    const description=kept?m.description:m.proposal;
    const goal=taskCanonical?txt(taskCanonical.surface_form_zh):(s.publish?txt(s.goal)+' · '+txt(s.object):txt(s.proposal.goal)+' · '+txt(s.proposal.object)+t(' (proposed)','（提议）'));
    const index=pad(m.i+1);
    $('now').innerHTML='<div class="status-line"><strong>'+t('Subtask','子任务')+' '+pad(s.i+1)+'</strong>'+statuses(taskCanonical?taskCanonical.release:s.publish)+'<small>'+range(s)+'</small></div>'+
      '<h3>'+goal+'</h3>'+grammar(taskCanonical)+'<p>'+(taskCanonical?txt(taskCanonical.reason):(s.publish?t('Success criterion · Door closed.','完成条件为柜门关闭。'):txt(s.issues[0])))+'</p>'+
      '<div class="status-line"><strong>Motion CoT '+index+'</strong>'+statuses(c?c.release:kept)+'<small>'+range(m)+'</small></div>'+
      (kept?'':'<p class="why">'+reason(m)+' · '+t('Candidate only','下列为提议')+'</p>')+
      grammar(c)+motionFields(description)+
      '<div class="evidence">'+frames(kept?m.semantic.evidence_frames:m.calls.filter(c=>c.stage==='motion').at(-1).frames,m)+'</div>'+
      '<button type="button" class="audit-link" data-log="'+m.i+'">'+(kept?t('View checks','看核验证据'):t('Why withheld?','看拒绝依据'))+' ↓</button>';
    $('prev').disabled=!m.i;
    $('next').disabled=m.i===windows.length-1;
    document.querySelectorAll('.lane button[data-index]').forEach(b=>b.setAttribute('aria-pressed',String(
      Number(b.dataset.index)===(b.parentElement.id==='sub-bars'?s.i:m.i))));
  }
  function mask(n) {
    const o=maskAt.get(n), seg=$('seg');
    seg.hidden=!drawMask||!o;
    if(o && drawMask){
      const [x,y,right,bottom]=o.box;
      seg.firstElementChild.style.backgroundImage='url('+base+'objects/cam_aux_0/'+o.mask+')';
      Object.assign(seg.lastElementChild.style,{left:x/6.4+'%',top:y/4.8+'%',width:(right-x)/6.4+'%',height:(bottom-y)/4.8+'%'});
    }
    $('toggle-mask').textContent=(drawMask?'✓ ':'')+t('Mask','掩码')+(o?' · '+o.area+' px':t(' · absent',' · 缺失'));
    $('toggle-mask').setAttribute('aria-pressed',String(drawMask));
  }
  function show(n,force=false){
    n=Math.min(last,Math.max(0,n));
    if(n===current&&!force) return;
    current=n;
    const m=pin && n>=pin.start && n<=pin.end?pin:at(n);
    if(active!==m||force){active=m;playerDetail(m);}
    $('scrub').value=n;
    $('stamp').textContent=f(n)+'   /   30 Hz';
    $('clock').textContent=(n/r.fps).toFixed(2)+' / '+(r.frames/r.fps).toFixed(2)+' s';
    $('frame-index').textContent=f(n)+' / '+last;
    player.style.setProperty('--position',100*n/last+'%');
    mask(n);
    $('back').disabled=!n;
    $('step').disabled=n===last;
    document.querySelectorAll('#now [data-frame]').forEach(b=>b.classList.toggle('here',+b.dataset.frame===n));
  }
  function go(n,selection=null){
    movie.pause();
    n=Math.max(0,Math.min(last,n));
    stopAt=null;
    pin=selection;
    if(movie.readyState) movie.currentTime=(n+.1)/r.fps;
    show(n,true);
  }
  function read(tsec) {
    if (movie.seeking) return;
    const n=Math.floor(tsec*r.fps+.0001);
    if(stopAt!==null && n>=stopAt){
      go(stopAt,active);
      return;
    }
    if (!movie.paused) show(n);
  }
  // Resuming before a queued callback fires must not start a second render loop.
  let pending=false;
  function draw(_,meta){
    pending=false;
    read(meta ? meta.mediaTime : movie.currentTime);
    sync();
  }
  function sync(){
    if(movie.paused || pending) return;
    pending=true;
    if(movie.requestVideoFrameCallback) movie.requestVideoFrameCallback(draw);
    else requestAnimationFrame(draw);
  }
  function controls(){
    $('play').textContent=movie.paused?t('▶ Play','▶ 播放'):t('Ⅱ Pause','Ⅱ 暂停');
  }
  function start(){
    pin=null;
    if(current===last) go(0);
    if(movie.paused) movie.play().catch(controls);
    else {movie.pause();stopAt=null;}
  }
  movie.addEventListener('play',()=>{controls();sync();});
  movie.addEventListener('pause',controls);
  movie.addEventListener('ended',()=>{stopAt=null;show(last);});
  movie.addEventListener('loadedmetadata',()=>{
    if(current>=0) movie.currentTime=(current+.1)/r.fps;
  });
  movie.controls=false;
  movie.onclick=$('play').onclick=start;
  $('restart').onclick=()=>{go(0);start();};
  $('back').onclick=()=>go(current-1);
  $('step').onclick=()=>go(current+1);
  $('next').onclick=()=>go(windows[active.i+1].start);
  $('prev').onclick=()=>go(windows[active.i-1].start);
  $('loop').onclick=()=>{
    const m=active;
    go(m.start,m);stopAt=m.end;
    movie.play().catch(controls);
  };
  $('speed').onchange=e=>{movie.playbackRate=Number(e.target.value);};
  $('scrub').oninput=e=>go(Number(e.target.value));
  $('toggle-mask').onclick=()=>{drawMask=!drawMask;mask(current);};
  document.addEventListener('keydown',e=>{
    if (e.altKey||e.metaKey||e.ctrlKey||e.shiftKey||e.target!==document.body||player.getBoundingClientRect().bottom<0) return;
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault();go(current+(e.key==='ArrowLeft'?-1:1));
    }
  });
  function lane(items,taskLane){
    return items.map(m=>{
      const ok=taskLane?(m.canonical?m.canonical.release:m.publish):(m.canonical?m.canonical.release:m.publish_semantic);
      const name=(taskLane?t('Subtask','子任务'):'Motion CoT')+' '+pad(m.i+1);
      const label=name+' · '+range(m)+' · '+(ok?t('Kept','已保留'):t('Withheld','未发布'));
      return button(m.start,taskLane?name:pad(m.i+1),
        'style="flex:'+ (m.end-m.start)+'" data-index="'+m.i+'" class="'+(ok?'on':'')+'" aria-label="'+label+'" title="'+label+'"');
    }).join('');
  }
  $('sub-bars').innerHTML=lane(tasks,true);
  $('motion-bars').innerHTML=lane(windows,false);
  $('ticks').innerHTML=[0,60,120,180,240,300,last].map(n=>button(n,f(n),'style="left:'+100*n/last+'%"')).join('');
  $('mask-bars').innerHTML=button(0,'F000–081','class="obs" style="flex:82"')+
    button(82,t('271 frames without masks','271 帧无掩码'),'style="flex:271"');

  $('goal-grid').innerHTML=tasks.map(s=>{
    const proposal=s.proposal,review=s.calls.find(c=>c.stage==='review_goal');
    const canonical=s.canonical;
    return '<article><button class="still" data-frame="'+s.end+'" data-pin="'+windows.find(w=>w.end===s.end).i+'">'+
      '<img src="'+base+s.image+'" width="640" height="480" alt="'+f(s.end)+'" loading="lazy"><i>'+f(s.end)+' ↗</i></button>'+
      '<div class="split"><b>'+pad(s.i+1)+'　'+jumpTo(s)+'</b>'+statuses(canonical?canonical.release:s.publish)+'</div>'+
      '<h3>'+(canonical?txt(canonical.surface_form_zh):txt(proposal.goal)+' · '+txt(proposal.object))+'</h3>'+grammar(canonical)+
      '<p>'+t('Criterion · ','完成条件　')+txt(proposal.criterion)+'</p>'+
      '<p class="finding"><b>8B　</b>'+safe(review.result.finding)+'</p>'+
      '<p class="decision">'+(canonical&&!canonical.release?txt(canonical.reason):(s.publish?t('Kept. The door closes. Placement is unresolved.','保留。能确认关门，放入结果仍未知。'):txt(s.issues[0])))+'</p>'+
      '<details><summary>'+t('Evidence and decisions','提议、核验与证据帧')+'</summary>'+callList(s.calls)+
      '<p>'+t('Combined evidence','证据帧合集')+' · '+s.evidence_frames.length+'</p><div class="evidence">'+frames(s.evidence_frames)+'</div></details></article>';
  }).join('');

  const filters=[[t('All','全部'),()=>true],[t('Canonical released','本体已发布'),m=>m.canonical?.release],
    [t('Candidates','候选'),m=>!m.canonical?.release],[t('Retried','已重试'),m=>m.retries]];
  $('filter').innerHTML=filters.map(([name,fn],i)=>'<button data-filter="'+i+'">'+name+' '+windows.filter(fn).length+'</button>').join('');
  function filter(i){
    document.querySelectorAll('#filter button').forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
    document.querySelectorAll('#windows details').forEach((d,j)=>{d.hidden=!filters[i][1](windows[j]);});
    $('shown').textContent=windows.filter(filters[i][1]).length+' / '+windows.length;
  }
  function log(m){
    const d=m.description||m.proposal;
    const canonical=m.canonical;
    const released=canonical?canonical.release:m.publish_semantic;
    return '<details id="w'+m.i+'" class="'+(released?'positive':'')+'"><summary>'+
      '<b>'+pad(m.i+1)+'</b><span class="timer">'+range(m)+'</span>'+
      '<span>'+t('L ','左手 ')+txt(d.left)+'　'+t('R ','右手 ')+txt(d.right)+'</span>'+
      '<span>'+(canonical?txt(canonical.surface_form_zh):txt(d.effect))+'</span>'+statuses(released)+
      '<span>'+(released?t('Canonical evidence released','本体证据已发布'):t('Candidate retained for review','保留候选供复核'))+'</span></summary>'+
      '<div class="record"><div><p class="eyebrow">'+safe(m.id)+'　/　'+safe(m.task.id)+'</p><h3>'+
      (released?t('Released canonical action','已发布本体动作'):t('Canonical action · withheld','本体动作未发布'))+'</h3>'+
      grammar(canonical)+motionFields(d)+'<p class="result">'+(released?safe(m.semantic?.verification||m.rejection||''):safe(canonical?.reason||m.rejection))+'</p>'+
      (m.task.publish?'':'<p>'+txt(m.task.issues[0])+'</p>')+
      '<div class="row-actions">'+jumpTo(m)+button(m.start,t('▶ Play this window','▶ 播放本窗'),'data-play="'+m.i+'"')+'</div>'+
      '<p class="muted">'+t('No measured trajectory or sensor contact.','无运动测量、无传感接触。')+'</p></div>'+
      '<div>'+callList(m.calls,m)+'</div></div></details>';
  }
  $('windows').innerHTML='<div class="table-head"><b>#</b><span>'+t('Frames','原片帧号')+'</span><span>'+t('Hand proposals','双手动作提议')+'</span><span>'+t('Intended effect','预期变化')+'</span><span>'+t('Release','发布')+'</span><span>'+t('Decision','判定依据')+'</span></div>'+windows.map(log).join('');
  filter(0);
  $('filter').onclick=e=>{const b=e.target.closest('button');if(b) filter(+b.dataset.filter);};

  const obs=track.observations;
  const masks=obs.map(o=>'<tr><td>'+button(o.frame,f(o.frame)+' ↗')+'</td><td>'+o.box.join(', ')+'</td><td>'+o.area+'</td><td>'+o.score.toFixed(5)+'</td><td><a href="'+base+'objects/cam_aux_0/'+o.mask+'">PNG ↗</a></td></tr>').join('');
  $('spatial').innerHTML='<h3>'+t('82 masks in 353 frames','353 帧中有 82 张候选掩码')+'</h3>'+
    '<p>'+t('The boxes use pixel coordinates on a 640 × 480 frame. The seed is a color match. Scores combine seed and region consistency.','640 × 480 画面中，框用左上和右下的像素坐标表示。得分是颜色种子分数与区域一致性的乘积。')+'</p>'+
    '<div class="evidence">'+[0,20,41,60,81,82].map(n=>button(n,f(n),'data-mask="true"')).join('')+'</div>'+
    '<h3>'+t('Visual contact · no sensor labels','视觉接触与传感接触')+'</h3><p>'+
    t('Two model-accepted proposals say “visible”. The study used RGB and task text. It reports no force, joint, gripper or tactile observations.','两条模型初审通过的提议把接触写为 visible。本次只读取 RGB 和任务文本，没有使用力、触觉、关节或夹爪观测。接触事件表为空。')+'</p>'+
    '<details><summary>'+t('All mask observations','全部掩码、边界框与得分')+'</summary><div class="table-wrap"><table><thead><tr><th>F</th><th>xyxy</th><th>px</th><th>'+t('Score','得分')+'</th><th>PNG</th></tr></thead><tbody>'+masks+'</tbody></table></div></details>';
  const keys=['skill','object','scene','context','motion','coordination','direction','gripper'];
  const labels=zh?['技能','物体','明确场景','环境线索','运动形式','双手活动','主要方向','夹爪变化']:['Skill','Object','Scene','Context','Motion','Hand activity','Direction','Gripper'];
  $('tag-list').innerHTML=keys.map((key,i)=>{
    const hits=tags.matches[key]||[];
    return '<div><small>'+labels[i]+'</small><b>'+txt(tags[key])+'</b><span>'+
      (hits.length?hits.map(x=>safe(x.text)+' → '+txt(x.label)).join('　'):t('No measurement','缺少实测轨迹'))+'</span></div>';
  }).join('');

  const group=(name,body)=>'<details><summary>'+name+'</summary>'+body+'</details>';
  const events=[...r.events].sort((a,b)=>a.frame-b.frame);
  const eventRows=events.map(x=>'<tr><td>'+button(x.frame,f(x.frame)+' ↗')+'</td><td>'+txt(x.reason)+'</td><td>'+x.score.toFixed(4)+'</td></tr>').join('');
  const nCalls=r.inference.filter(c=>c.result).length;
  $('checks').innerHTML=group(t('91 boundary candidates → 21 endpoints','91 个边界候选 → 21 个端点'),
    '<p>'+t('72 VAGA-ABD peaks and 19 changes in image or motion. These scores signal boundaries, not annotation accuracy. The final timeline includes both endpoints.','72 个 VAGA-ABD 概率峰与 19 个视觉变化事件参与融合。事件得分用于切分，不能表示标注准确率。21 个端点包含首尾帧。')+'</p><div class="evidence">'+frames(r.boundaries)+'</div>'+
    '<div class="table-wrap"><table><thead><tr><th>F</th><th>'+t('Event','事件')+'</th><th>'+t('Score','得分')+'</th></tr></thead><tbody>'+eventRows+'</tbody></table></div>')+
    group(t('Six source checks · RGB only','6 项源质检 · 仅视频与文本'),lines(quality.checks.map(c=>[safe(c.label),safe(c.detail)])))+
    group(t('Annotation checks and warnings','标注检查与保留意见'),'<p>'+r.checks.map(safe).join('　·　')+'</p>'+r.issues.map(s=>'<p>'+safe(s)+'</p>').join(''))+
    group(nCalls+t(' model outputs · 13 issue entries',' 条模型输出 · 13 条问题记录'),'<p>'+t('Eight motion windows were retried once. The log contains proposed fields and decisions in their original order.','8 个动作窗各重试一次。下方按原始顺序列出所有结构化模型输出和问题记录。')+'</p>'+json(r.inference))+
    group(t('Release counts and identifiers','各字段数量与文件摘要'),json({episode_id:r.episode_id,task:r.task,grade:r.grade,counts:r.counts,source_checksums:r.source_checksums,data_sha256:r.data_sha256,quality_sha256:r.quality_sha256}));
  document.addEventListener('click',e=>{
    const logButton=e.target.closest('[data-log]');
    if(logButton){
      const d=$('w'+logButton.dataset.log);
      if(d.hidden) filter(0);
      d.open=true;movie.pause();d.scrollIntoView({block:'start'});return;
    }
    const b=e.target.closest('button[data-frame]');
    if(!b) return;
    if(b.dataset.mask) drawMask=true;
    go(+b.dataset.frame,b.dataset.pin!==undefined?windows[+b.dataset.pin]:null);
    if(b.dataset.play!==undefined) $('loop').click();
    if(!player.contains(b)) player.scrollIntoView({block:'start'});
  });
  const param=new URL(location.href).searchParams.get('f');
  const first=param!==null && /^\d+$/.test(param) && +param<=last ? +param:144;
  // Preserve the selected language on links to the article's English anchors.
  if(lang==='en') document.querySelector('.credits a[href*="method.html"]').hash='annotation-en';
  controls();go(first);
})();
