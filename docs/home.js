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
    if(!matchMedia('(prefers-reduced-motion: reduce)').matches && !navigator.connection?.saveData) run();
    new IntersectionObserver(([entry])=>{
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

  function architecture() {
    const nodes=list('[data-node]');
    const files=['file-000.parquet','accepted.jsonl · quarantine.jsonl','subtasks.jsonl · motion_cot.jsonl',
      'tags.jsonl · windows.jsonl','trajectories.jsonl','scores.jsonl','train.jsonl · draws.jsonl','summary.json'];
    function inspect(i) {
      nodes.forEach((node,j)=>press(node,i===j));
      const [input,rule,output,anchor,source]=window.PYRAMID_STAGES[i];
      const l=Number(zh);
      $('node').innerHTML='<div class="eyebrow">'+pad(i+1)+' / 08</div><h3>'+nodes[i].querySelector('b').textContent+'</h3>'+
        '<dl><dt>'+t('Input','输入')+'</dt><dd>'+input[l]+'</dd><dt>'+t('Rule','处理原理')+'</dt><dd>'+rule[l]+
        '</dd><dt>'+t('Output','写入')+'</dt><dd>'+output[l]+'<code>'+files[i]+'</code></dd></dl>'+
        '<p>'+window.PYRAMID_CASES[i][l]+'</p><div class="routes"><a href="'+lab(anchor)+'">'+t('Inspect evidence ↗','查看实测数据 ↗')+
        '</a><a href="'+repo+'/blob/main/pyramid/'+source+'">'+source+' ↗</a></div>';
    }
    nodes.forEach((node,i)=>node.onclick=()=>{
      inspect(i);
      if(matchMedia('(max-width: 780px)').matches) $('node').scrollIntoView({block:'nearest'});
    });
    inspect(2);
  }

  function samples() {
    const cases=[
      ['hifi','HiFi-UMI-2K',25,453,184,t('Take a container out of the microwave','从微波炉取出餐盒'),
        t('One of five proposed subtasks passed, F184–275. At F184–200 the right hand moved 2.08 cm and the gripper closed. The motion description places the action under a table. The video lets us check that conflict.',
        '5 个子任务候选中，F184–275 获准保留。F184–200 右手净移 2.08 cm，夹爪闭合。模型却把局部位置写成了「桌下」。对照原片就能检查这处矛盾。'),'annotation'],
      ['ego','EgoTouch',30,353,133,t('Cabinet door in first person','第一视角下的柜门操作'),
        t('The subtask spans F121–236. The two Motion CoT intervals meet at F152. The camera supports a door closing, but does not confirm every item was put away. No joint or gripper measurements are inferred.',
        'F121–236 是核验通过的子任务。两段 Motion CoT 在 F152 衔接。画面支持柜门关闭，物品是否全部放好仍不明确。关节和夹爪读数留空。'),'annotation'],
      ['aloha','ALOHA Sim',50,400,58,t('Simulated bimanual handoff','仿真双臂交接方块'),
        t('Gripper readings or targets leave range in F58–181, F239–287 and F326–330. Across the clip, 178 of 400 frames exceed the declared range. The original values stay in quarantine.',
        '夹爪读数或目标值在 F58–181、F239–287 和 F326–330 越界。全片 400 帧中有 178 帧超出声明范围，整段隔离并保留原值。'),'quality'],
      ['so101','SO-101',15,597,555,t('A physical single arm','SO-101 系列单臂实拍'),
        t('The source joint units were unconfirmed. The longest unchanged command lasted 2.73 s. We linked this front view after inspection to show what the operator recorded. The original check used joint logs alone.',
        '源关节单位待确认，指令最长连续 2.73 秒未变。质检时只读了关节日志。这里事后补上同一记录的前置相机视频，便于对照实机动作。'),'quality']
    ];
    const subtask=t('Subtask','子任务'), motion='Motion CoT';
    const flags=t('Gripper out of range','夹爪越界');
    const bands=[
      [[184,275,subtask],[184,200,motion]],
      [[121,236,subtask],[133,152,motion],[152,174,motion]],
      [[58,181,flags],[239,287,flags],[326,330,flags]],
      [[555,596,t('Command hold','指令不变')]]
    ];
    const posterFrames=[270,194,269,264];
    $('case-film').innerHTML='<div class="samples">'+cases.map(([id,title])=>
      '<button aria-pressed="false"><img loading="lazy" width="320" height="240" alt="" src="media/samples/'+id+'.jpg"><span>'+title+'</span></button>').join('')+
      '</div><div class="sample-reader"><video playsinline muted controls preload="none" id="sample-video" width="640" height="480"></video><div id="reading"></div></div>';
    const video=$('sample-video');
    const tabs=list('.samples button');
    function open(i,play=false){
      const [id,title,fps,count,f,task,comment,anchor]=cases[i];
      tabs.forEach((b,j)=>press(b,i===j));
      video.pause();
      video.poster='media/samples/'+id+'.jpg';
      video.src='media/samples/'+id+'.mp4';
      video.setAttribute('aria-label',task);
      const qa=['hifi','ego','sim','robot'][i];
      const link=lab(anchor).replace('#','&sample='+qa+'#');
      $('reading').innerHTML='<div class="eyebrow">'+title+'　/　'+count+' '+t('frames','帧')+' · '+fps+' Hz</div><h3>'+task+'</h3><p>'+comment+
        '</p><div class="checkpoint"><button>'+t('Replay from F','从 F')+f+t(' ▶',' 播放 ▶')+'</button><output id="sample-frame">F000</output></div>'+
        '<div class="routes"><a href="'+link+'">'+(i<2?t('Label timeline ↗','标注时间轴 ↗'):t('Quality chart ↗','质检图 ↗'))+
        '</a><a href="'+repo+'/blob/main/docs/media/samples/README.md">'+t('Source & license ↗','来源与许可 ↗')+'</a></div>';
      const ranges=bands[i];
      const rangesBox=document.createElement('div');
      rangesBox.className='ranges';
      rangesBox.innerHTML='<div class="lane"><i></i></div><div class="cue-list"></div>';
      $('reading').querySelector('.checkpoint').before(rangesBox);
      const aim=(target,run)=>{
        video.pause();
        const seek=()=>{
          video.onloadedmetadata=null;
          video.currentTime=(target+.05)/fps;
          if(run) video.play().catch(()=>{});
        };
        if(video.readyState) seek();
        else {video.onloadedmetadata=seek;video.load()}
      };
      ranges.forEach(([a,b,name],j)=>{
        const label=document.createElement('button');
        label.textContent=name+' · F'+a+'–'+b;
        label.onclick=()=>aim(a,false);
        rangesBox.lastChild.append(label);
        const span=document.createElement('span');
        span.style.left=100*a/count+'%';
        span.style.width=100*(b-a+1)/count+'%';
        span.className=i<2&&j?'lower':'';
        rangesBox.firstChild.append(span);
      });
      rangesBox.firstChild.onclick=e=>{
        const bounds=e.currentTarget.getBoundingClientRect();
        aim(clamp(Math.floor((e.clientX-bounds.left)*count/bounds.width),count-1),false);
      };
      const update=n=>{
        $('sample-frame').textContent='F'+pad(n,3);
        rangesBox.firstChild.querySelector('i').style.left=100*n/(count-1)+'%';
        ranges.forEach(([a,b],j)=>rangesBox.lastChild.children[j].classList.toggle('inside',a<=n&&n<=b));
      };
      let shown=false;
      update(posterFrames[i]);
      const display=()=>update(clamp(Math.floor(video.currentTime*fps+.001),count-1));
      video.onplay=video.onseeked=()=>{shown=true;display()};
      video.ontimeupdate=()=>{if(shown) display()};
      $('reading').querySelector('.checkpoint button').onclick=()=>aim(f,true);
      video.onloadedmetadata=null;
      if(play) video.play().catch(()=>{});
    }
    tabs.forEach((b,i)=>b.onclick=()=>open(i,true));
    new IntersectionObserver(([e])=>{if(!e.isIntersecting) video.pause()}).observe(video);
    open(0);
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
  replay();
  architecture();
  samples();
  atlas();
})();
