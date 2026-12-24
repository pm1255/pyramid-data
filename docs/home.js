(() => {
  'use strict';
  if (!window.publication) return;
  const {zh,t,repo,lab} = window.publication;
  const $ = id => document.getElementById(id);
  const list = sel => [...document.querySelectorAll(sel)];
  const press = (el, yes) => el.setAttribute('aria-pressed', String(yes));
  const pad = (n,width=2) => String(n).padStart(width,'0');
  const clamp = (v,max) => Math.max(0, Math.min(max,v));
  const attr = (id, label) => $(id).setAttribute('aria-label',label);

  // Every view is a crop of one decoded video frame. No independent clocks.
  function replay() {
    const video = $('reel');
    const views = list('#strip canvas');
    const contexts = views.map(c => c.getContext('2d',{alpha:false}));
    if (contexts.some(c=>!c)) return;
    const preview = new Image();
    const buttons = list('#angles button');
    let angle = 0, index = 0, ready = false, playing = false;
    const paint = source => {
      contexts.forEach((ctx,i) => {
        if (angle && i && angle!==i) return;
        ctx.drawImage(source, 768*(i%2), 480*(i>>1), 768,480,0,0,768,480);
      });
    };
    const frame = time => {
      index = clamp(Math.floor(time*30+.001),249);
      $('clock').textContent='F'+pad(index,3);
      $('slider').value=index;
      $('slider').style.setProperty('--time',100*index/249+'%');
      $('curves').style.setProperty('--cursor',100*index/249+'%');
    };
    const show = () => {
      if(video.readyState>=2) paint(video);
      else if(preview.naturalWidth) paint(preview);
    };
    const select = i => {
      angle=i;
      buttons.forEach((b,j)=>press(b,i===j));
      views.forEach((canvas,j)=>canvas.parentElement.hidden=Boolean(i && j && i!==j));
      $('strip').classList.toggle('duo',i!==0);
      list('#curves .track-row').forEach((b,j)=>b.classList.toggle('current',i===j+1));
      show();
    };
    buttons.forEach((b,i)=>b.onclick=()=>select(i));
    const run = () => video.play().catch(()=>{});
    const scrub = n => {
      video.pause();
      const target = clamp(Math.round(n),249);
      const seek=()=>{
        video.currentTime = (target+.1)/30;
        frame(video.currentTime);
        video.onloadedmetadata=null;
      };
      if (video.readyState) seek();
      else {video.onloadedmetadata=seek;video.load()}
    };
    const toggle = () => video.paused ? run() : video.pause();
    $('play').onclick=toggle;
    $('strip').onclick=toggle;
    $('speed').onclick=() => {
      video.playbackRate=video.playbackRate===1 ? .5 : 1;
      $('speed').textContent=video.playbackRate+'×';
    };
    $('slider').oninput=e=>scrub(+e.target.value);
    attr('speed',t('Toggle half speed','切换半速'));
    attr('expand',t('Toggle fullscreen','切换全屏'));
    attr('slider',t('Frame','视频帧'));
    $('expand').onclick=async()=>{
      if (document.fullscreenElement) return document.exitFullscreen();
      if ($('theatre').requestFullscreen) {
        try {await $('theatre').requestFullscreen();return} catch {}
      }
      window.open(video.src,'_blank','noopener');
    };
    function state(){
      playing=!video.paused;
      attr('play',playing?t('Pause','暂停'):t('Play','播放'));
      $('play').querySelector('path').setAttribute('d',playing?'M4 2H8V16H4ZM11 2H15V16H11Z':'M4 2L16 9L4 16Z');
    }
    function activate(){
      if (ready || video.error) return;
      ready=true;
      video.hidden=true;
      $('strip').hidden=$('transport').hidden=false;
      state();
    }
    preview.onload=()=>{show();activate()};
    preview.src=video.poster;
    video.addEventListener('loadeddata',()=>{show();activate()});
    video.addEventListener('seeked',()=>{show();frame(video.currentTime)});
    video.addEventListener('play',state);
    video.addEventListener('pause',state);
    video.addEventListener('error',()=>{
      video.hidden=false;
      $('strip').hidden=$('transport').hidden=true;
    });
    if (video.requestVideoFrameCallback) {
      const tick = (_,data) => {
        show();frame(data.mediaTime);
        video.requestVideoFrameCallback(tick);
      };
      video.requestVideoFrameCallback(tick);
    } else {
      const tick = () => {
        if (playing) {show();frame(video.currentTime)}
        requestAnimationFrame(tick);
      };
      tick();
    }
    if(video.readyState>=2){show();activate()}
    let started=false;
    const autoplay=!matchMedia('(prefers-reduced-motion: reduce)').matches && !navigator.connection?.saveData;
    new IntersectionObserver(([entry])=>{
      if(entry.isIntersecting && !started && autoplay && !index) {started=true;run()}
      if(!entry.isIntersecting && !document.fullscreenElement) video.pause();
    }).observe($('theatre'));
    fetch('media/humanola-004-arms.json').then(r=>r.json()).then(data=>{
      const models = ['panda','ur5e','iiwa'].map(k=>data[k]);
      const max=Math.ceil(Math.max(...models.map(d=>d.peak_mm))/5)*5;
      models.forEach((d,i)=>{
        const button=document.createElement('div');
        button.className='track-row';
        const values=d.errors_mm.map(pair=>Math.max(...pair));
        const line=values.map((v,n)=>n+','+(max-v)).join(' ');
        button.innerHTML='<strong>'+buttons[i+1].textContent+'</strong>'+
          '<span class="signal"><svg viewBox="0 -1 249 '+(max+2)+'" preserveAspectRatio="none" aria-hidden="true">'+
          '<path d="M0 '+(max-10)+'h249" stroke="#babfc8" stroke-dasharray="3 3" vector-effect="non-scaling-stroke"/>'+
          '<polyline fill="none" stroke="currentColor" stroke-width="1.7" vector-effect="non-scaling-stroke" points="'+line+'"/></svg></span>'+
          '<span>'+d.p95_mm.toFixed(2)+'</span><button>'+d.peak_mm.toFixed(2)+' · F'+d.peak_frame+'</button>';
        const jump=n=>{
          scrub(n);
          select(i+1);
          $('theatre').scrollIntoView({block:'nearest'});
        };
        button.querySelector('button').onclick=()=>jump(d.peak_frame);
        button.querySelector('.signal').onclick=e=>{
          const track = e.currentTarget.getBoundingClientRect();
          jump(249*(e.clientX-track.left)/track.width);
        };
        $('curves').append(button);
      });
      const note=document.createElement('p');
      note.className='footnote';
      note.textContent=t('Shared scale 0–'+max+' mm. Dashed line at 10 mm. Mounts were fitted to this clip. These numbers cannot rank the arms.',
        '三条曲线共用 0–'+max+' mm 刻度，虚线为 10 mm。安装位针对这段视频拟合，结果不能用来给机型排名。');
      $('curves').after(note);
      select(angle);
    }).catch(()=>{$('curves').textContent=t('Open the measurements below.','请打开下方逐帧数据。')});
  }

  function samples() {
    const cases=[
      ['hifi','HiFi-UMI-2K',25,453,184,t('Take a container out of the microwave','从微波炉取出餐盒'),
        t('One of five proposed subtasks passed, F184–275. At F184–200 the right hand moved 2.08 cm and the gripper closed. The motion description places the action under a table. The video lets us check that conflict.',
        '5 个子任务候选中，F184–275 获准保留。F184–200 右手净移 2.08 cm，夹爪闭合。模型却把局部位置写成了「桌下」。对照原片就能检查这处矛盾。'),'annotation'],
      ['ego','EgoTouch',30,353,133,t('Cabinet door in first person','第一视角下的柜门操作'),
        t('The ontology names three candidate actions: open the cabinet door, move miscellaneous items into the cabinet, and place the items in the cabinet. RGB supports only a local door-closing observation. Object identity, displacement and final placement remain ungrounded. The two Motion CoT windows at F133–152 and F152–174 stay field-audited.',
        '本体把片段写成三个候选动作：打开柜门、将杂物移动到柜内、将杂物放置在柜内。RGB 只支持局部关门观察，物体身份、位移和最终落点都未被证实。F133–152 与 F152–174 两段 Motion CoT 仍按字段审计。'),'annotation'],
      ['aloha','ALOHA Sim',50,400,58,t('Simulated bimanual handoff','仿真双臂交接方块'),
        t('Gripper readings or targets leave range in F58–181, F239–287 and F326–330. Across the clip, 178 of 400 frames exceed the declared range. The original values stay in quarantine.',
        '夹爪读数或目标值在 F58–181、F239–287 和 F326–330 越界。全片 400 帧中有 178 帧超出声明范围，整段隔离并保留原值。'),'quality'],
      ['so101','SO-101',15,597,555,t('A physical single arm','SO-101 系列单臂实拍'),
        t('The source joint units were unconfirmed. The longest unchanged command lasted 2.73 s. We linked this front view after inspection to show what the operator recorded. The original check used joint logs alone.',
        '源关节单位待确认，指令最长连续 2.73 秒未变。质检时只读了关节日志。这里事后补上同一记录的前置相机视频，便于对照实机动作。'),'quality']
    ];
    cases.push(
      ['towel','HiFi · 200',25,437,332,t('Rolling a towel','双手卷毛巾'),
        t('All four subtask proposals were rejected. Both hands were active in 25 of 27 measured windows. The C12 track had a gradient cosine of −0.3748. The combined recipe gave each pair 21.21 chances per million, down from 49.74.',
          '4 个子任务提案都未通过。27 个实测窗里有 25 个双手活动。轨迹属于 C12，梯度余弦 −0.3748。联合配方下，单窗对概率由百万分之 49.74 降至 21.21。'),'alignment-score'],
      ['box','HiFi · 400',25,273,185,t('Picking up a container','拿起桌上的餐盒'),
        t('The F93–185 grasp proposal was rejected. At F192 the container is visibly raised. A failed label check cannot prove the operator failed. All 18 measured windows remain usable. The C04 track has cosine 0.3018.',
          'F93–185 的抓取提案没有通过复核。到 F192，画面中已能看见餐盒被抬起。标注被拒不能说明任务失败。18 个实测窗仍保留，轨迹簇 C04，梯度余弦 0.3018。'),'supervision'],
      ['drawer','HiFi · 600',25,464,93,t('Closing a detergent drawer','推回洗衣液抽屉'),
        t('The review could not confirm object displacement in F93–183. None of five proposals was released. The measured track survives with 18 of 33 windows led by the left hand, direction −Y, cluster C08 and cosine 0.2719.',
          'F93–183 的物体位移未得到确认，5 个子任务提案均未放行。33 个实测窗中有 18 个由左手主导。整段主方向 −Y，轨迹簇 C08，梯度余弦 0.2719。'),'facets'],
      ['microwave','EgoTouch · 1096',30,328,0,t('Opening a microwave','打开微波炉门'),
        t('Video timing passed. The model proposed taking out the handle at F0–114. The evidence supported opening the door. All three proposals were withheld. With no pose stream, this episode had no releasable field.',
          '视频时钟正常。模型在 F0–114 提议「取出门把手」，画面只支持开门。3 个子任务均未放行，纯视频又没有位姿测量，因此源质检通过，标注整条隔离。'),'supervision']
    );
    const subtask=t('Subtask','子任务'), motion='Motion CoT';
    const flags=t('Gripper out of range','夹爪越界');
    const bands=[
      [[184,275,subtask],[184,200,motion]],
      [[121,236,subtask],[133,152,motion],[152,174,motion]],
      [[58,181,flags],[239,287,flags],[326,330,flags]],
      [[555,596,t('Command hold','指令不变')]]
    ];
    const rejected=t('Withheld','未发布');
    bands.push([[210,332,rejected],[332,436,rejected]],[[93,185,rejected],[192,192,t('Raised','抬起')]],
      [[93,183,rejected],[235,235,t('Inspect','查看画面')]],[[0,114,rejected]]);
    const posterFrames=[270,194,269,264,351,192,235,90];
    const part=[[0,453],[0,353],[0,400],[0,597],[210,437],[93,273],[93,464],[0,213]];
    const titles=zh?['取餐盒','关柜门','双臂交接','单臂搬运','卷毛巾','拿起餐盒','推回抽屉','开微波炉']:
      ['Microwave','Cabinet door','Cube handoff','Pick and place','Roll a towel','Lift a box','Close a drawer','Open a door'];
    const outcomes=zh?['保留 1 条动作描述','仅保留视觉语义','178 帧夹爪越界','关节单位待确认','27 窗保留 · 负梯度','标注与画面分歧','18 窗左手主导','源通过 · 标注隔离']:
      ['1 motion accepted','Visual labels only','178 frames flagged','Joint units missing','27 windows retained','Label disagreement','18 left-led windows','No fields admitted'];
    const group=i=>i<4?'samples':'cases';
    const base=i=>'media/'+group(i)+'/'+cases[i][0];
    $('case-film').innerHTML='<div class="samples">'+cases.map(([id,title],i)=>
      '<button aria-pressed="false" data-record="'+id+'"><img width="320" height="240" alt="" src="'+base(i)+'.jpg">'+
      '<span><b>'+titles[i]+'</b><small>'+title+'</small></span><em>'+outcomes[i]+'</em></button>').join('')+
      '</div><div class="sample-reader"><video playsinline muted controls preload="none" id="sample-video" width="640" height="480"></video><div id="reading"></div></div>';
    const video=$('sample-video');
    const tabs=list('.samples button');
    function open(i,play=false){
      const [id,title,fps,count,f,task,comment,anchor]=cases[i];
      const [start,stop]=part[i],size=stop-start;
      tabs.forEach((b,j)=>press(b,i===j));
      video.pause();
      video.poster=base(i)+'.jpg';
      video.src=base(i)+'.mp4';
      video.setAttribute('aria-label',task);
      const qa=['hifi','ego','sim','robot'][i];
      const link=i===1 ? 'ego.html?lang='+(zh?'zh':'en') : i<4 ? lab(anchor).replace('#','&sample='+qa+'#') : '#'+anchor;
      const label=i===1?t('All 20 motion windows ↗','看整条视频的全部标注 ↗'):i<2?t('Label timeline ↗','标注时间轴 ↗'):i<4?t('Quality chart ↗','质检图 ↗'):t('Explore this stage ↓','查看对应模块 ↓');
      $('reading').innerHTML='<div class="eyebrow">'+title+'　/　'+fps+' Hz · F'+start+'–'+(stop-1)+
        (size<count?'　'+t('Full episode ','原片 ')+count+t(' frames',' 帧'):'')+'</div><h3>'+task+'</h3><p>'+comment+
        '</p><div class="checkpoint"><button>'+t('Replay from F','从 F')+f+t(' ▶',' 播放 ▶')+'</button><output id="sample-frame">F000</output></div>'+
        '<div class="routes"><a href="'+link+'">'+label+
        '</a><a href="'+repo+'/blob/main/docs/media/'+group(i)+'/README.md">'+t('Evidence & credits ↗','依据与出处 ↗')+'</a></div>';
      const ranges=bands[i];
      const rangesBox=document.createElement('div');
      rangesBox.className='ranges';
      rangesBox.innerHTML='<div class="lane"><i></i></div><div class="cue-list"></div>';
      $('reading').querySelector('.checkpoint').before(rangesBox);
      const aim=(target,run)=>{
        video.pause();
        const seek=()=>{
          video.onloadedmetadata=null;
          video.currentTime=(target-start+.05)/fps;
          if(run) video.play().catch(()=>{});
        };
        if(video.readyState) seek();
        else {video.onloadedmetadata=seek;video.load()}
      };
      ranges.forEach(([a,b,name],j)=>{
        const label=document.createElement('button');
        label.textContent=name+' · F'+a+(a===b?'':'–'+b);
        label.onclick=()=>aim(a,false);
        rangesBox.lastChild.append(label);
        const span=document.createElement('span');
        span.style.left=100*(a-start)/size+'%';
        span.style.width=100*(b-a+1)/size+'%';
        span.className=i<2&&j?'lower':'';
        rangesBox.firstChild.append(span);
      });
      rangesBox.firstChild.onclick=e=>{
        const bounds=e.currentTarget.getBoundingClientRect();
        aim(start+clamp(Math.floor((e.clientX-bounds.left)*size/bounds.width),size-1),false);
      };
      const update=n=>{
        $('sample-frame').textContent='F'+pad(n,3);
        rangesBox.firstChild.querySelector('i').style.left=100*(n-start)/(size-1)+'%';
        ranges.forEach(([a,b],j)=>rangesBox.lastChild.children[j].classList.toggle('inside',a<=n&&n<=b));
      };
      let shown=false;
      update(posterFrames[i]);
      const display=()=>update(start+clamp(Math.floor(video.currentTime*fps+.001),size-1));
      video.onplay=video.onseeked=()=>{shown=true;display()};
      video.ontimeupdate=()=>{if(shown) display()};
      $('reading').querySelector('.checkpoint button').onclick=()=>aim(f,true);
      video.onloadedmetadata=null;
      if(play){
        video.play().catch(()=>{});
        const reader=video.parentElement;
        if(reader.getBoundingClientRect().bottom>innerHeight) reader.scrollIntoView({block:'nearest'});
        const url=new URL(location.href);
        url.searchParams.set('case',id);
        history.replaceState(null,'',url);
      }
    }
    tabs.forEach((b,i)=>b.onclick=()=>open(i,true));
    new IntersectionObserver(([e])=>{if(!e.isIntersecting) video.pause()}).observe(video);
    const wanted=new URL(location.href).searchParams.get('case');
    open(Math.max(0,cases.findIndex(row=>row[0]===wanted)));
  }

  function transfers(){
    const data=[
      ['001',t('Arrange a folded shirt','整理叠好的衣物'),1065,120,120,119,0.27,0.30,94],
      ['006',t('Open a cereal box','打开麦片盒'),465,150,150,149,2.42,6.67,131],
      ['007',t('Scrub a container','在水槽里刷洗容器'),1845,120,70,66,210.17,358.84,59]
    ];
    $('transfers').innerHTML=data.map(([key,title,start,n,states,actions,p95,peak,frame])=>
      '<figure><div class="transfer-title"><b>'+title+'</b><strong class="'+(states===n?'ok':'miss')+'">'+
      (states===n?t('Checks passed','仿真检查通过'):t('Failed','检查失败'))+'</strong></div>'+
      '<video width="1536" height="480" muted playsinline controls preload="none" poster="media/transfer/'+key+'.jpg" src="media/transfer/'+key+'.mp4" aria-label="'+title+'"></video>'+
      '<figcaption>Humanola '+key+' · F'+start+'–'+(start+n-1)+'　/　Panda<br>'+
      t('States','状态')+' '+states+'/'+n+'　'+t('Transitions','过渡')+' '+actions+'/'+(n-1)+'　P95 '+p95.toFixed(2)+' mm<br>'+
      '<button data-peak="'+frame+'">'+t('Peak','峰值')+' '+peak.toFixed(2)+' mm　·　F'+(start+frame)+' ↗</button></figcaption></figure>'
    ).join('');
    list('#transfers video').forEach(video=>{
      video.addEventListener('play',()=>{for(const v of document.querySelectorAll('video')) if(v!==video) v.pause()});
      const b=video.parentElement.querySelector('button');
      b.onclick=()=>{
        const seek=()=>{video.currentTime=(Number(b.dataset.peak)+.1)/30;video.onloadedmetadata=null};
        video.pause();
        if(video.readyState) seek();
        else {video.onloadedmetadata=seek;video.load()}
      };
    });
  }

  function gradients(){
    const rows=window.MOTION_MAP.points.filter(p=>p[7]!==null);
    const bins=Array.from({length:20},()=>[]);
    rows.forEach(row=>bins[clamp(Math.floor(10*row[7]+10+1e-9),19)].push(row));
    const max=Math.max(...bins.map(bin=>bin.length));
    const counts=bins.map((items,i)=>'<button '+(items.length?'':'disabled')+' aria-label="'+
      (i/10-1).toFixed(1)+' … '+(i/10-.9).toFixed(1)+' · '+items.length+'"><small>'+items.length+
      '</small><i style="height:'+100*items.length/max+'%"></i></button>');
    $('gradient-plot').innerHTML='<div><div class="gradient-bars">'+counts.join('')+
      '</div><div class="grad-axis"><span>−1</span><span>0</span><span>+1</span></div></div><div id="grad-read"></div>';
    function inspect(i){
      const bin=bins[i];
      const avg=bin.reduce((s,p)=>s+p[8],0)/bin.length;
      const name=p=>zh?p:window.PYRAMID_WORDS[p]||p;
      const tallies={};
      bin.forEach(r=>tallies[r[4]]=(tallies[r[4]]||0)+1);
      list('.gradient-bars button').forEach((b,j)=>press(b,j===i));
      $('grad-read').innerHTML='<div class="eyebrow">cos ∈ ['+(i/10-1).toFixed(1)+', '+(i/10-.9).toFixed(1)+(i===19?']':')')+'</div>'+
        '<h3>'+bin.length+t(' episodes',' 条训练记录')+'</h3><p>'+Object.entries(tallies).sort((a,b)=>b[1]-a[1]).slice(0,3).map(([k,n])=>name(k)+' × '+n).join('　')+
        '</p><p>'+t('Mean pair probability per million in the combined recipe, averaged across episodes','联合配方单窗对概率，按片段等权平均')+'　<b>'+avg.toFixed(2)+' ppm</b></p>'+
        '<a href="'+lab('gradient')+'">'+t('Compare gradients between skills ↗','技能间梯度矩阵 ↗')+'</a>';
    }
    list('.gradient-bars button').forEach((b,j)=>b.onclick=()=>inspect(j));
    inspect(bins.findIndex(b=>b.some(r=>r[4]==='卷起')));
  }

  function atlas() {
    const {points,variance}=window.MOTION_MAP;
    const names={放置:'Place',折叠:'Fold',拿取:'Pick up',取出:'Take out',打开:'Open',更换:'Replace',推动:'Push',关闭:'Close',清理:'Clear',卷起:'Roll up',擦洗:'Scrub',摆正:'Align',放回:'Put back'};
    const skillName=k=>zh?k:names[k];
    const splits=zh?['训练','验证','测试']:['Train','Validation','Test'];
    const colors=['#215cca','#ed8430','#13816e','#945fbd','#d64959','#97a136','#4e99e0','#ba436d','#386541','#966148','#4051a4','#1a9baf'];
    const other=['#225ac3','#d8611a','#83919f'];
    const chart=$('projection'), selector=$('skill');
    const controls=list('#coloring button');
    let mode=0, visible=[], selected=0;
    const x=v=>318+v*325, y=v=>231-v*215;
    const fields={};
    points.forEach(([, , , ,skill])=>fields[skill]=(fields[skill]||0)+1);
    selector.add(new Option(t('All skills','所有技能')+' · 1,130',''));
    Object.keys(fields).sort((a,b)=>fields[b]-fields[a]).forEach(k=>selector.add(new Option(skillName(k)+' · '+fields[k],k)));
    attr('skill',t('Filter by primary skill','筛选主技能'));
    attr('previous',t('Previous point','上一条轨迹'));
    attr('next',t('Next point','下一条轨迹'));
    attr('projection',t('PCA projection of bimanual trajectories','双手轨迹的主成分投影'));
    function group(row){
      if(!mode) return row[2]-1;
      if(mode===1) return row[3];
      return row[7]===null?2:row[7]<0?1:0;
    }
    function read(index) {
      selected=(index+visible.length)%visible.length;
      const k=visible[selected],p=points[k];
      const dot=$('focus');
      dot.setAttribute('cx',x(p[0]));
      dot.setAttribute('cy',y(p[1]));
      const stats=[[t('Cluster','轨迹簇'),'C'+pad(p[2])],[t('Duration','片段时长'),p[5].toFixed(2)+' s'],
        [t('Path length','轨迹长度'),p[6].toFixed(2)+' m'],[t('Gradient cosine','梯度余弦'),p[7]===null?'—':p[7].toFixed(4)],
        [t('Pair probability × 10⁶','窗对概率 × 10⁶'),p[8].toFixed(2)]];
      $('point').innerHTML='<div class="eyebrow">'+splits[p[3]]+'　/　#'+pad(k+1,4)+'</div><h3>'+skillName(p[4])+'</h3><dl>'+
        stats.map(([key,val])=>'<div><dt>'+key+'</dt><dd>'+val+'</dd></div>').join('')+'</dl><p>'+
        (p[3]?t('This split has no training weight or per-episode gradient score.','验证与测试片段训练权重为零，不计算单条梯度。'):
          t('The combined recipe gives each pair '+(p[8]*.020103).toFixed(3)+'× the uniform probability.',
            '联合配方下，每个窗对被抽中的概率为均匀基线的 '+(p[8]*.020103).toFixed(3)+' 倍。'))+'</p>';
      $('position').textContent=(selected+1)+' / '+visible.length.toLocaleString('en-US');
    }
    function plot() {
      const keep=visible[selected];
      controls.forEach((button,i)=>press(button,i===mode));
      const palette=mode?other:colors;
      const labels=mode===0?colors.map((_,i)=>'C'+pad(i+1)):mode===1?splits:
        [t('Nonnegative','非负'),t('Negative','负值'),t('Unscored','未评分')];
      const sizes=palette.map(()=>0);
      const contours=Array.from({length:7},(_,i)=>'M'+(52+i*88)+' 12V395 M42 '+(28+i*59)+'H607').join('');
      let back='',front='';
      visible=[];
      points.forEach((p,i)=>{
        const pos=' cx="'+x(p[0]).toFixed(2)+'" cy="'+y(p[1]).toFixed(2)+'"';
        if(selector.value && selector.value!==p[4]) {
          back+='<circle'+pos+' r="2.4" fill="#e6e8eb"/>';
          return;
        }
        const g=group(p);
        sizes[g]++;
        visible.push(i);
        front+='<circle'+pos+' r="4" fill="'+palette[g]+'" opacity=".81" stroke="white" stroke-width=".55"/>';
      });
      chart.innerHTML='<path d="'+contours+'" stroke="#e7eaef" fill="none"/><g font-size="14" fill="#5b6370">'+
        '<text x="602" y="420" text-anchor="end">PC1 · '+variance[0]+'% →</text><text transform="translate(19 16) rotate(-90)" text-anchor="end">PC2 · '+variance[1]+'% →</text></g>'+
        back+front+'<circle id="focus" fill="none" stroke="#10151a" stroke-width="2" r="9"/>';
      $('key').innerHTML=labels.map((label,i)=>'<span><i style="background:'+palette[i]+'"></i>'+label+' <b>'+sizes[i]+'</b></span>').join('');
      read(Math.max(0,visible.indexOf(keep)));
    }
    chart.onclick=e=>{
      const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(chart.getScreenCTM().inverse());
      let nearest=Infinity,best=0;
      visible.forEach((k,i)=>{
        const r=points[k],d=(x(r[0])-p.x)**2+(y(r[1])-p.y)**2;
        if(d<nearest){nearest=d;best=i}
      });
      read(best);
    };
    selector.onchange=plot;
    controls.forEach((button,i)=>button.onclick=()=>{mode=i;plot()});
    $('previous').onclick=()=>read(selected-1);
    $('next').onclick=()=>read(selected+1);
    plot();
  }
  function chapterRail() {
    const rail = document.querySelector('.chapter-rail');
    if (!rail || !('IntersectionObserver' in window)) return;
    const links = [...rail.querySelectorAll('a[href^="#"]')];
    const targets = links.map(link => document.getElementById(link.hash.slice(1))).filter(Boolean);
    const byId = new Map(links.map(link => [link.hash.slice(1), link]));
    const observer = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          links.forEach(link => link.removeAttribute('aria-current'));
          byId.get(entry.target.id)?.setAttribute('aria-current','true');
        }
      });
    }, {rootMargin:'-18% 0px -68% 0px', threshold:0});
    targets.forEach(target => observer.observe(target));
  }
  replay();
  transfers();
  gradients();
  samples();
  atlas();
  chapterRail();
})();
