import {scene} from '/ego2robot/scene.js';
const $=id=>document.getElementById(id), v=$('video'), rgb=$('rgb');
const esc=x=>String(x??'').replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const paths={
  reload:'M20 11a8 8 0 0 0-14-5L3 9m0-5v5h5m-4 4a8 8 0 0 0 14 5l3-3m0 5v-5h-5',
  download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6',
  video:'M3 5h13v14H3zm13 5 5-3v10l-5-3',box:'M3 5h18v4H3z M5 9v11h14V9M10 13h4',
  hand:'M7 13V5a1.5 1.5 0 1 1 3 0v6-8a1.5 1.5 0 1 1 3 0v8-6a1.5 1.5 0 1 1 3 0v7-4a1.5 1.5 0 1 1 3 0v7a7 7 0 0 1-12 5l-5-7c-1-2 1-3 3-1l2 2',
  cube:'m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10',
  trail:'M3 15C4 2 8 2 11 11s6 11 9-2M5 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0m17-10a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  top:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  reset:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6m13-3a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
  prev:'M5 5v14M19 5 9 12l10 7z',next:'M19 5v14M5 5l10 7-10 7z',play:'M7 4 20 12 7 20z',pause:'M7 5h3v14H7zm7 0h3v14h-3z',
  check:'M12 2 3 6v6c0 4 4 8 9 10 5-2 9-6 9-10V6zM8 12l3 3 5-6',alert:'M12 3 2 20h20zM12 9v4m0 3v.4',
  wave:'M2 12h5l3-8 4 16 3-8h5'
};
const icon=k=>'<svg width="17" height="17" aria-hidden="true" viewBox="0 0 24 24" stroke="currentColor" fill="'+(['play','pause','prev','next'].includes(k)?'currentColor':'none')+'" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round"><path d="'+paths[k]+'"/></svg>';
document.querySelectorAll('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)));
const names={hands:'人手重定向',umi:'UMI 实测',video:'原始视频',isolated:'来源隔离',overlay:'合成回流'};
const colors=['#11d9af','#ff985b'];
const duration=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+String(Math.floor(t)%60).padStart(2,'0');
const fmtTime=t=>duration(t)+'.'+String(Math.floor(t*100+1e-6)%100).padStart(2,'0');
let batch, data, c, model, mesh, frame=0, selected=-1, filter='', channel='grip', race=0, line, units;
let frameRequest=0, skeleton=true, trails=true, paired=null;
async function get(url,opt){
  const res=await fetch(url,opt);
  if(!res.ok)throw Error(res.status===409?'已有任务运行中，请稍后再试':'加载失败，请刷新页面或重新同步数据。');
  return res;
}
const file=name=>'/ego2robot/files/'+batch.token+'/'+name;
function notify(message,bad=false){
  $('notice').textContent=message||'';$('notice').hidden=!message;
  $('notice').classList.toggle('warned',bad);
}
function fail(err){notify(err.message,true);$('rebuild').disabled=false}
$('help').onclick=()=>$('guide').showModal();
function library(){
  const q=$('search').value.trim().toLowerCase();
  const rows=batch.clips.filter(m=>(!filter||filter===m.kind)&&[m.id,m.title,m.dataset,m.instruction].join(' ').toLowerCase().includes(q));
  $('count').textContent=rows.length;
  $('clips').innerHTML=rows.map(m=>'<button class="clip '+(selected===m.index?'active':'')+'" data-index="'+m.index+'" aria-pressed="'+(selected===m.index)+'"><figure><img alt="" src="'+file(m.index+'.jpg')+'"><time>'+duration(m.frames/m.fps)+'</time></figure><span><strong>'+esc(m.title)+'</strong><small>'+esc(m.dataset.replace('aloha_sim_transfer_cube_human','ALOHA Sim'))+' · '+m.frames+' 帧</small></span></button>').join('')||'<p>暂无匹配片段</p>';
}
$('find').onclick=()=>{$('search').hidden=!$('search').hidden;if(!$('search').hidden)$('search').focus();else{$('search').value='';library()}};
$('search').oninput=library;
$('filters').onclick=e=>{
  if(!e.target.matches('button'))return;
  filter=e.target.dataset.kind;
  for(const b of $('filters').children)b.classList.toggle('active',b===e.target);
  library();
};
$('clips').onclick=e=>{const el=e.target.closest('button');if(el)openClip(+el.dataset.index).catch(fail)};
async function sync(){
  const {job,data:manifest}=await (await get('/api/ego2robot')).json();
  const running=job.state==='running';$('rebuild').disabled=running;
  const message=job.state==='complete'&&manifest?'已同步 '+manifest.clips.length+' 个片段':job.message;
  notify([job.state==='idle'?'':message,...(manifest?.warnings||[])].filter(Boolean).join(' · '),job.state==='error'||manifest?.warnings?.length);
  if(running)setTimeout(()=>sync().catch(fail),1700);
  if(!manifest){$('loading').textContent='暂无回放。点击右上角「同步数据」读取本地片段。';return}
  if(batch?.token===manifest.token)return;
  const id=c?.id;batch=manifest;mesh=null;
  const index=batch.clips.find(m=>m.id===id)?.index??(batch.clips[Number(location.hash.slice(1))]?.index||0);
  await openClip(index);
}
$('rebuild').onclick=async()=>{
  try{
    $('rebuild').disabled=true;
    const {key}=await (await get('/api/info')).json();
    await get('/api/ego2robot/build',{method:'POST',headers:{'X-Pyramid':key}});
    await sync();
  }catch(err){fail(err)}
};
function allVisible(ids,visible){for(const id of ids)$(id).hidden=!visible}
// Only load files already sealed into this replay. The import cannot name a URL.
function rgbMatch(clip,ids,clips){
  const link=clip.provenance?.rgb_source;
  if(clip.mode!=='overlay'||!link||link.overlay_sha256!==clip.video_sha256||
     typeof link.rgb_sha256!=='string'||!/^[a-f0-9]{64}$/.test(link.rgb_sha256)||
     !Array.isArray(ids)||!ids.length||ids.length!==clip.frames||
     !ids.every((n,i)=>Number.isSafeInteger(n)&&n>=0&&(!i||n>ids[i-1])))return null;
  return clips.find((m,i)=>m.mode==='hands'&&m.video_sha256===link.rgb_sha256&&
    m.index===i&&Number.isSafeInteger(m.frames)&&ids.at(-1)<m.frames&&
    Number.isFinite(m.fps)&&m.fps>0)||null;
}
function detachRGB(){
  paired=null;
  rgb.onloadedmetadata=rgb.onerror=null;
  rgb.pause();
  if(rgb.hasAttribute('src')){rgb.removeAttribute('src');rgb.load()}
  $('rgbError').hidden=true;
}
// The overlay is the playback clock. Original frames may have been skipped.
function alignRGB(force=false){
  if(!paired||rgb.readyState<1)return;
  const id=data.signals.source_frame_index[frame];
  const time=(id+.1)/paired.fps;
  const skipped=frame>0&&id!==data.signals.source_frame_index[frame-1]+1;
  if(force||skipped||(!rgb.seeking&&Math.abs(rgb.currentTime-time)>1.25/paired.fps))
    rgb.currentTime=time;
}
function playRGB(){
  if(!paired||v.paused||v.seeking||rgb.readyState<1)return;
  const run=race;
  rgb.playbackRate=Math.max(.1,Math.min(8,v.playbackRate*c.fps/paired.fps));
  alignRGB();
  rgb.play().catch(err=>{if(run===race&&err.name!=='AbortError')$('rgbError').hidden=false});
}
function rgbDiagnostics(signals){
  const mm=signals['observation.tracking_error'].map(row=>1000*Math.max(...row));
  const sorted=mm.slice().sort((a,b)=>a-b),q=.95*(mm.length-1),floor=Math.floor(q);
  const p95=sorted[floor]+(q-floor)*(sorted[Math.ceil(q)]-sorted[floor]);
  const contacts=signals['observation.overlap_ratio'];
  const flags=mm.flatMap((x,i)=>x>10||contacts[i]>0||!signals['valid.state'][i]?[i]:[]);
  return {flags,p95_mm:p95.toFixed(2),max_mm:sorted.at(-1).toFixed(2),
    off:mm.filter(x=>x>10).length,cross:contacts.filter(x=>x>0).length};
}
async function openClip(index){
  const run=++race;
  detachRGB();v.pause();v.onloadedmetadata=null;cancelFrame();model?.dispose();model=null;selected=index;c=null;data=null;
  $('detail').hidden=true;$('loading').hidden=false;$('loading').textContent='正在加载同步数据…';
  library();
  const assets=file(index);
  const result=await (await get(assets+'.json')).json();
  if(run!==race)return;
  const twin=!!result.body;
  if(twin&&!mesh){
    const buffer=await (await get(file('panda.bin'))).arrayBuffer();
    if(run!==race)return;mesh=buffer;
  }
  data=result;c=result.clip;
  paired=rgbMatch(c,data.signals?.source_frame_index,batch.clips);
  $('views').classList.toggle('paired',!!paired);
  allVisible(['rgb','rgbLabel'],!!paired);
  history.replaceState(null,'','#'+index);
  document.title=c.title+' · Ego2Robot';
  $('loading').hidden=true;$('detail').hidden=false;
  $('caption').hidden=true;
  $('title').textContent=c.title;$('tag').textContent=names[c.mode];
  $('desc').textContent=[c.dataset.startsWith('aloha_')?'ALOHA Sim':c.dataset,c.id.split('/').at(-1),c.fps.toFixed(2).replace(/\.00$/,'')+' fps',c.frames+' 帧'].join('　·　');
  $('export').href=assets+'.json';$('export').download='pyramid-e2r-'+c.id.split('/').at(-1)+'.json';
  $('pack').hidden=!c.bundle;$('pack').href=assets+'.zip';$('pack').download='ego2robot-'+c.id.split('/').at(-1)+'.zip';
  $('source').innerHTML=icon('video')+({hands:'第一视角',umi:'头部相机',video:'第一视角',overlay:'合成视频',isolated:'仿真视频'}[c.mode]);
  $('cam').textContent=({hands:'RGB · 左目',umi:'RGB · 主视角',video:c.dataset==='egotouch'?'RGB · 胸前':'RGB',isolated:'RGB · 外部',overlay:'机器人叠加'}[c.mode]);
  $('rightTitle').innerHTML=icon(twin?'cube':'check')+(twin?'双臂重定向':'处理状态');
  allVisible(['tools','robot','signals','checks','legend','modeLabel','robotName'],twin);
  allVisible(['skeleton','points'],!!data.points);
  $('info').hidden=twin||!!paired;
  if(twin){model=scene($('robot'),mesh,data);model.trails(trails);$('grip').textContent=c.mode==='umi'?'夹爪角度':'夹爪开度'}
  else if(paired){
    $('tag').textContent='纯 RGB 推断 · 估计相机';
    $('source').innerHTML=icon('cube')+'机器人合成';
    $('cam').textContent='仿真 · 已隔离';
    $('rightTitle').innerHTML=icon('video')+'原始 RGB';
    rgb.onloadedmetadata=()=>{if(run===race){alignRGB(true);playRGB()}};
    rgb.onerror=()=>{if(run===race)$('rgbError').hidden=false};
    rgb.src=file(paired.index+'.mp4');
  }
  else sourceStatus();
  $('flags').innerHTML='';
  const qa=c.qa||(paired?rgbDiagnostics(data.signals):null);
  $('checks').hidden=!qa;
  if(qa){
    const intervals=[];
    for(const i of qa.flags){
      if(intervals.length&&intervals.at(-1)[1]===i-1)intervals.at(-1)[1]=i;
      else intervals.push([i,i]);
    }
    for(const [a,b] of intervals){
      const mark=document.createElement('i');mark.style.left=a/c.frames*100+'%';mark.style.width=(b+1-a)/c.frames*100+'%';$('flags').append(mark);
    }
    $('issue').hidden=!intervals.length;$('issue').innerHTML=icon('alert')+'下一个异常区间';
    $('issue').onclick=()=>seek(intervals.find(([a])=>a>frame)?.[0]??intervals[0][0]);
    $('stats').innerHTML=[['位置误差 P95',qa.p95_mm,'mm'],['最大位置误差',qa.max_mm,'mm'],['跟踪超限',qa.off,'帧'],['双臂碰撞',qa.cross,'帧']].map(([k,x,u])=>'<div><span>'+k+'</span><b>'+x+'</b><small>'+u+'</small></div>').join('');
    if(paired){
      $('note').removeAttribute('title');
      $('note').textContent='误差比较仿真末端与推断目标，逐帧取两臂较大值。超过 10 mm、双臂接触或无效状态标橙。未验证场景物体接触。';
    }else $('note').textContent=(c.mode==='umi'?'UMI 夹爪保留实测弧度。开口未标定，模型固定为 40 mm。':'双手 21 点来自发布方跟踪标注。夹爪目标宽度限制在 0–80 mm。')+' 任一侧误差超过 10 mm 或 10°，或双臂发生几何碰撞时标橙。仅供离线评估。';
  }
  notes();
  $('seek').max=c.frames-1;$('videoError').hidden=true;v.src=assets+'.mp4';v.playbackRate=+$('speed').value;
  v.onloadedmetadata=()=>{
    $('points').width=v.videoWidth;$('points').height=v.videoHeight;
    if(frame)v.currentTime=frameTime(frame);
    draw(frame);
  };
  frame=0;channelChanged();draw(0);playIcon();
}
function sourceStatus(){
  let header,text,detail;
  if(c.mode==='overlay'){
    const m=c.provenance;
    header=m.robot_type+' · '+m.setup;
    text='已核对原始帧映射和叠加视频。有效状态 '+m.validation.valid_states+' 帧，有效动作 '+m.validation.valid_actions+' 帧。';
    detail='合成样本已隔离。导出数据包含关节、末端目标和有效掩码。';
  }else if(c.mode==='isolated'){
    header='源数据待复核';text='保留原始仿真录像供对照。此片段已在上游隔离，未进入重定向。';detail='没有发布训练标签。';
  }else{
    header=c.bundle?'GPU 输入包已就绪':'缺少 3D 手部轨迹';
    text=c.bundle?'已提取通过复核的子任务，保留原帧映射。下载输入包可供 Ego2Robot 运行深度估计和双手重建。':'只有单目视频，当前没有通过复核的子任务，未生成重定向结果。';
    detail='此条目保留原片。只有通过手部重建和回流校验后，平台才会单独显示对应的机器人合成片。';
  }
  $('info').innerHTML='<div class="eyebrow">'+esc(c.dataset.startsWith('aloha_')?'ALOHA Sim':c.dataset)+'</div><h3>'+esc(header)+'</h3><p>'+esc(text)+'</p><p>'+esc(detail)+'</p><div id="now"></div>';
}
function notes(){
  const actions=c.motions.filter(m=>m.action);
  const rows=[...c.tasks.map(t=>[t,'子任务',t.goal+' · '+t.object,t.criterion]),...actions.map(m=>[m,'Motion CoT',m.action.relation,m.action.effect])];
  $('labels').hidden=!rows.length;
  $('labels').innerHTML='<h2>已发布标注</h2>'+rows.map(([t,k,main,desc])=>'<div class="mark"><button data-start="'+t.a+'">F'+t.a+' – '+t.b+'</button><div>'+k+'　'+esc(main)+'<p>'+esc(desc)+'</p></div></div>').join('');
  const about={
    hands:'<a href="https://huggingface.co/datasets/humanola-inc/egocentric-sample" target="_blank" rel="noopener">Humanola · Egocentric Sample</a>　<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>。片段 4 的前 250 帧，取自左目视频。骨架为发布方二维标注，运动转换采用世界系三维跟踪坐标，单位为米，−Y 向上。人手参考轨迹经过动作转换、平滑和双臂逆运动学。',
    umi:'HiFi-UMI-2K 的双手末端位姿以本片段首个有效右手为锚点，米制，旋转为 xyzw。直接进入平滑和双臂逆运动学。未将三维数据投影到未标定的相机。',
    video:'EgoTouch 胸前相机。仅展示通过发布校验的标注。',isolated:'仿真对照组。当前只提供视频回放。',
    overlay:'已核验的上游合成文件。保留原始世界系、左右臂标志与源帧编号。'
  };
  if(c.mode==='hands'&&c.dataset!=='Humanola')about.hands='由 Ego2Robot 中间手部重建结果导入。依据相机外参对齐至首帧相机坐标系，−Y 仅为预览上方，未独立标定重力。';
  if(c.mode==='video'&&c.dataset!=='egotouch')about.video='第一视角视频。仅展示通过发布校验的标注。';
  if(paired)about.overlay='纯 RGB 推断，使用估计的相机参数。原片与机器人合成片按源帧编号同步，合成数据保持隔离。'+
    '<br>原始 RGB SHA-256　'+esc(paired.video_sha256);
  $('facts').innerHTML=about[c.mode]+(c.qa?'<br>双手共用一次刚体变换，未缩放轨迹。虚拟基座未做真机标定。P95 为每帧两臂中较大位置误差的第 95 百分位。JSON 包含左右臂目标、关节与变换矩阵。':'')+
    '<br><a href="https://github.com/www-Ye/ego2robot_blog/tree/'+batch.revision+'" target="_blank" rel="noopener">Ego2Robot · '+batch.revision.slice(0,7)+'</a>　'+esc(c.provenance.batch||c.provenance.credit||'')+'<br>'+(paired?'合成片':'原视频')+' SHA-256　'+esc(c.video_sha256);
}
$('labels').onclick=e=>{if(e.target.dataset.start)seek(+e.target.dataset.start)};
function handOverlay(){
  if(!data.points)return;
  const el=$('points'),ctx=el.getContext('2d');
  ctx.clearRect(0,0,el.width,el.height);
  if(!skeleton)return;
  data.points[frame].forEach((pts,i)=>{
    ctx.strokeStyle=colors[i];ctx.fillStyle=colors[i];ctx.shadowColor='#001820';ctx.shadowBlur=4;
    ctx.beginPath();
    for(let j=1;j<=17;j+=4){
      ctx.moveTo(...pts[0]);
      for(let k=j;k<j+4;k++)ctx.lineTo(...pts[k]);
    }
    ctx.lineWidth=4;ctx.stroke();
    for(const p of pts){ctx.beginPath();ctx.arc(...p,6,0,Math.PI*2);ctx.fill()}
  });
}
function channelChanged(){
  if(!c?.qa)return;
  for(const b of $('channels').children)b.classList.toggle('active',b.dataset.chan===channel);
  units=channel==='grip'?(c.grip_unit==='m'?'mm':'rad'):channel==='speed'?'cm/s':'mm';
  line=data.target.map((row,i)=>row.map((p,h)=>{
    if(channel==='grip')return data.grip[i][h]*(units==='mm'?1000:1);
    if(channel==='error')return data.errors[i][h][0];
    if(i===0)return 0;
    return Math.hypot(...p.slice(0,3).map((x,k)=>x-data.target[i-1][h][k]))*100*c.fps;
  }));
  chart();
}
function chart(){
  if(!c?.qa||!line)return;
  const el=$('chart'),ctx=el.getContext('2d'),dpr=window.devicePixelRatio||1,w=el.clientWidth,h=el.clientHeight;
  if(!w||!h)return;
  if(el.width!==Math.round(w*dpr)||el.height!==Math.round(h*dpr)){el.width=w*dpr;el.height=h*dpr}
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  const min=Math.min(0,...line.flat()),max=Math.max(.001,...line.flat())*1.07;
  const X=i=>42+(w-64)*i/(c.frames-1),Y=x=>9+(h-33)*(max-x)/(max-min);
  ctx.font='10px Menlo, monospace';ctx.textBaseline='middle';
  for(let j=0;j<=3;j++){
    const val=min+(max-min)*j/3;
    ctx.fillStyle='#879ab2';ctx.textAlign='right';ctx.fillText(val.toFixed(max<1?max<.1?3:2:1),35,Y(val));
    ctx.fillStyle='#263445';ctx.fillRect(42,Y(val),w-64,1);
  }
  const divisions=w<460?4:8;
  for(let i=0;i<=divisions;i++){
    ctx.textAlign='center';ctx.fillStyle='#8b9eb7';
    ctx.fillText(((c.frames-1)/c.fps*i/divisions).toFixed(1)+'s',X((c.frames-1)*i/divisions),h-8);
  }
  for(const hnd of [0,1]){
    ctx.strokeStyle=colors[hnd];ctx.lineWidth=1.8;ctx.beginPath();
    line.forEach((r,i)=>ctx.lineTo(X(i),Y(r[hnd])));ctx.stroke();
    $(hnd?'right':'left').textContent=(hnd?'右 ':'左 ')+line[frame][hnd].toFixed(units==='rad'?3:channel==='error'?2:1)+' '+units;
  }
  ctx.fillStyle='#afc7d9';ctx.fillRect(X(frame),2,1,h-20);
  for(const i of [0,1]){
    ctx.beginPath();ctx.arc(X(frame),Y(line[frame][i]),4,0,Math.PI*2);ctx.fillStyle=colors[i];ctx.fill();ctx.lineWidth=1.2;ctx.strokeStyle='#0a111c';ctx.stroke();
  }
}
function frameTime(i){return data.timestamps?.[i]??i/c.fps}
function frameNumber(t){
  if(!data.timestamps)return Math.round(t*c.fps);
  let lo=0,hi=data.timestamps.length-1;
  while(lo<hi){
    const mid=Math.floor((lo+hi)/2);
    if((frameTime(mid)+frameTime(mid+1))/2<t)lo=mid+1;else hi=mid;
  }
  return lo;
}
function draw(i){
  if(!c)return;
  frame=Math.max(0,Math.min(c.frames-1,i));$('seek').value=frame;
  $('seek').style.setProperty('--pos',100*frame/(c.frames-1)+'%');
  $('frame').textContent='F'+String(frame).padStart(3,'0')+' / '+(c.frames-1);
  $('time').textContent=fmtTime(frameTime(frame))+' / '+fmtTime(c.frames/c.fps);
  if(c.qa){
    model.draw(frame);handOverlay();chart();
    const warnings=[];
    if(data.contacts[frame])warnings.push('双臂碰撞');
    if(data.errors[frame].some(([p,a])=>p>10||a>10))warnings.push('跟踪超限');
    $('modeLabel').textContent=warnings.join(' · ')||'仿真预览';
    $('modeLabel').style.color=warnings.length?'#ffc482':'';
    const m=c.motions.find(m=>frame>=m.a&&(frame<m.b||frame===m.b&&frame===c.frames-1));
    $('caption').hidden=!m?.measure;
    if(m?.measure)$('caption').textContent=(m.action?'Motion CoT · '+m.action.relation+'　':'实测　')+m.measure;
    $('summary').textContent=warnings.length?'当前帧 · '+warnings.join(' · '):c.qa.flags.length+' 帧告警';
    if(m?.measure)$('note').title=m.measure;else $('note').removeAttribute('title');
  }else{
    const m=c.motions.find(m=>m.action&&frame>=m.a&&frame<m.b);
    if(c.mode==='overlay'){
      const source='源帧 '+data.signals.source_frame_index[frame];
      const state=data.signals['valid.state'][frame]?'状态有效':'状态无效';
      if(paired){
        alignRGB(v.paused);
        const error=1000*Math.max(...data.signals['observation.tracking_error'][frame]);
        $('summary').textContent='当前帧偏差 '+error.toFixed(2)+' mm'+(error>10?' · 超过 10 mm':'');
        $('rgbLabel').textContent=source;
        $('caption').hidden=false;
        $('caption').textContent=c.provenance.robot_type+' · '+state+'　有效状态 '+c.provenance.validation.valid_states+' 帧 · 有效动作 '+c.provenance.validation.valid_actions+' 帧';
      }else $('now').textContent=source+' · '+state;
    }else $('now').textContent=m?'Motion CoT　'+m.action.relation:'';
  }
}
function seek(i){
  if(!c)return;
  v.pause();draw(Math.round(i));
  v.currentTime=frameTime(frame)+.1*(frame===c.frames-1?1/c.fps:frameTime(frame+1)-frameTime(frame));
}
function cancelFrame(){
  if(frameRequest&&v.cancelVideoFrameCallback)v.cancelVideoFrameCallback(frameRequest);
  frameRequest=0;
}
function schedule(){
  if(!c||v.paused||!v.requestVideoFrameCallback)return;
  frameRequest=v.requestVideoFrameCallback((_,info)=>{
    if(c&&!v.paused){draw(frameNumber(info.mediaTime));schedule()}
  });
}
function playIcon(){
  $('play').innerHTML=icon(v.paused?'play':'pause');$('play').setAttribute('aria-label',v.paused?'播放':'暂停');
}
function toggle(){
  if(!c)return;
  if(!v.paused){v.pause();return}
  if(frame>=c.frames-1){v.currentTime=0;draw(0)}
  v.play().catch(err=>{if(err.name!=='AbortError')fail(err)});
}
v.onplay=()=>{cancelFrame();playIcon();schedule()};
v.onplaying=playRGB;
v.onwaiting=v.onseeking=()=>{if(paired)rgb.pause()};
v.onseeked=()=>{if(paired){alignRGB(true);playRGB()}};
v.onpause=()=>{cancelFrame();playIcon();if(paired){rgb.pause();alignRGB(true)}};
v.onended=()=>{if(c)draw(c.frames-1)};
v.ontimeupdate=()=>{if(c&&!v.paused&&!v.requestVideoFrameCallback)draw(Math.floor(v.currentTime*c.fps))};
v.onerror=()=>{$('videoError').hidden=false};
rgb.onclick=v.onclick=$('play').onclick=toggle;
$('next').onclick=()=>seek(frame+1);$('prev').onclick=()=>seek(frame-1);
$('seek').oninput=e=>seek(+e.target.value);
$('speed').onchange=e=>{v.playbackRate=+e.target.value;playRGB()};
$('top').onclick=()=>model?.top();$('reset').onclick=()=>model?.reset();
function toggleButton(el,state){el.classList.toggle('on',state);el.setAttribute('aria-pressed',String(state))}
$('trail').onclick=()=>{trails=!trails;toggleButton($('trail'),trails);model?.trails(trails)};
$('skeleton').onclick=()=>{skeleton=!skeleton;toggleButton($('skeleton'),skeleton);handOverlay()};
$('channels').onclick=e=>{if(e.target.dataset.chan){channel=e.target.dataset.chan;channelChanged()}};
const at=e=>seek((e.clientX-$('chart').getBoundingClientRect().left-42)/($('chart').clientWidth-64)*(c.frames-1));
$('chart').onpointerdown=e=>{$('chart').setPointerCapture(e.pointerId);at(e)};
$('chart').onpointermove=e=>{if($('chart').hasPointerCapture(e.pointerId))at(e)};
window.addEventListener('resize',chart);
window.addEventListener('keydown',e=>{
  if(!c||$('guide').open||e.altKey||e.ctrlKey||e.metaKey||e.target.matches('input,select,textarea'))return;
  if(!['ArrowLeft','ArrowRight','Space'].includes(e.code))return;
  if(e.code==='Space'&&e.target.matches('button,a,summary'))return;
  e.preventDefault();if(e.code==='Space')toggle();else seek(frame+(e.code==='ArrowRight'?1:-1));
});
sync().catch(fail);
