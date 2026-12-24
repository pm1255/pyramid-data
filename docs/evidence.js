// The text below summarizes the actual two published subtask records.
// scripts/export_evidence.py checks the frame spans and exports the measurements.
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const data = window.EXAMPLES;
  let zh = false, current = Number(new URLSearchParams(location.search).get("sample") === "ego"), selected = 0;
  const t = (english, chinese) => zh ? chinese : english;
  const times = ([a,b], fps) => 'F' + a + '–' + b + ' · ' + (a/fps).toFixed(2) + '–' + (b/fps).toFixed(2) + ' s';
  const en = {右侧为主:'Right dominant', 双侧活动:'Both active', 双侧不同运动:'Different motions',
              平移:'Translation', 平移与转动:'Translate + rotate', 闭合:'Closes', 稳定:'Steady'};
  const label = v => zh ? v : en[v] || v;
  const span = (x, start, width) => 'left:'+(x[0]-start)*100/width+'%;width:'+(x[1]-x[0])*100/width+'%';
  const dots = ([a,b,frames]) => frames.map(f => '<i style="left:'+100*(f-a)/(b-a)+'%"></i>').join('');

  function inspect(index) {
    selected = index;
    const example = data[current], ego = current === 1;
    const segment = (ego ? example.motions : example.windows)[index];
    const motion = example.motions.find(m => m[0] === segment[0] && m[1] === segment[1]);
    for (const b of $('evTimeline').querySelectorAll('button')) {
      b.setAttribute('aria-pressed', String(Number(b.dataset.pick) === selected));
    }
    const caption = !motion ? t('This interval has no verified motion description. We retain its numerical measurements.',
                              '该区间没有通过核验的动作描述，保留可用的数值测量。')
      : ego ? t('The model describes the left hand reaching in to reposition items and the right hand staying still. The contact field has no sensor confirmation.',
                '模型描述左手伸入柜内调整物品，右手保持静止。画面中的接触没有传感器确认。')
      : t('The right gripper reaches in and narrows. The model describes the left hand as still. Its measured net shift was 1.08 cm.',
          '右夹爪伸入并收拢。模型将左手描述为静止，测得左手净移为 1.08 厘米。');
    const evidence = motion ? motion[2].map(f => '<span>'+f+'</span>').join('') : '';
    const measurement = ego
      ? '<p>'+t('Video only. Both displacements, the gripper signal and all four motion labels remain unknown.',
              '仅有视频。双手位移、夹爪读数和四维运动标签均保留为未知。')+'</p>'
      : [t('Left','左手'), t('Right','右手')].map((hand,i)=>
        '<div class="evDist"><span>'+hand+'</span><i><b style="width:'+segment[i+2]*10+'%"></b></i><output>'+segment[i+2].toFixed(2)+' cm</output></div>').join('')
        + '<div class="evTags">'+Object.values(segment[4]).map(v=>'<span>'+label(v)+'</span>').join('')+'</div>';
    $('evRead').innerHTML = `
      <div><small>${times(segment, example.fps)}</small><h3>${motion?'Motion CoT':t('Measurement only','仅有测量')}</h3>
      <p>${caption}</p>${motion?`<div class="evFrames">${t('Evidence frames','证据帧')}${evidence}</div>`:''}</div>
      <div><small>${ego?'EgoTouch · RGB':'HiFi-UMI-2K · XYZ'}</small>
      <h3>${t('Net displacement and window labels','净位移与逐窗标签')}</h3>${measurement}</div>`;
  }

  function show(index, pick=0) {
    current = index;
    const e = data[index], [a,b] = e.goal, ego = index === 1;
    const title = ego ? t('Move items into cabinet · visual candidate','将杂物移动到柜内 · 视觉候选') : t('Take out a container','取出容器');
    const criterion = ego ? t('RGB supports a local door-closing observation; object placement is unverified.','RGB 只支持局部关门观察，物体放置未被证实。') : t('Completion requires the container to leave the microwave.','容器移出微波炉即满足该子任务的完成条件。');
    $('evTabs').innerHTML = [t('HiFi · Microwave','HiFi · 微波炉取物'),t('EgoTouch · Cabinet','EgoTouch · 柜门操作')].map((v,i)=>
      `<button aria-controls="evCase" data-case="${i}" aria-pressed="${i===index}">${v}</button>`).join('');
    $('evHeader').innerHTML = `
      <div><small>${e.frames} ${t('frames','帧')} · ${e.fps} Hz · ${e.measured} ${t('measured windows','个实测窗')}</small>
      <h3>${title}</h3><p>${criterion}</p></div>
      <div class="evStatus">${ego?t('Visual candidates','视觉候选'):t('Verified subtasks','通过核验的子任务')} <b>${ego?'2':'1'} / ${e.candidates}</b>
      <small>${ego?t('Canonical object release is withheld','本体对象层未发布'):t('Outcome recorded as successful','核验结果为成功')}</small></div>`;
    const lane = (label, body) => '<div class="evLane"><span>'+label+'</span><div>'+body+'</div></div>';
    const range = span(e.goal,0,e.frames-1);
    const boxes = e.motions.map((m,i) =>
      `<span style="${span(m,a,b-a)}" title="${times(m,e.fps)}">${dots(m)}</span>`).join('');
    const select = (ego ? e.motions : e.windows).map((w,i)=>
      `<button aria-controls="evRead" aria-label="${times(w,e.fps)}" title="${times(w,e.fps)}" data-pick="${i}" style="${span(w,a,b-a)}">${i+1}</button>`).join('');
    $('evTimeline').innerHTML =
      lane(t('Full episode','整段记录'),`<span class="evGlobal" style="${range}"></span>`) +
      `<div class="evZoom"><b>F${a}</b><span>${t('Subtask detail','子任务展开')} · ${e.goal[2].length} ${t('evidence frames','个证据帧')}</span><b>F${b}</b></div>`+
      lane(t('Subtask','子任务'),`<span class="evGoal">${dots(e.goal)}</span>`) +
      lane('Motion CoT',boxes) + lane(ego?t('Motion','动作区间'):t('Measurement','实测区间'),select);
    $('evNote').textContent = ego
      ? t('The instruction mentions putting items away. The visual check supports a closing door. Whether the items were stored as requested remains unresolved.',
          '指令要求把物品放入柜内，视觉核验支持柜门关闭。物品是否按指令放好仍有待确认。')
      : t('The subtask refers to a microwave. The motion model described the space as “under a table”. We flag that disagreement here. Neither the place nor physical contact is inferred from the gripper closing.',
          '子任务指向微波炉，动作模型却把局部空间描述为“桌下”。两层语义存在分歧。夹爪闭合只能说明开度变化，无法确认位置或物理接触。');
    inspect(pick);
  }
  $('evTabs').onclick = e => {
    const b = e.target.closest('button[data-case]');
    if (b) {show(Number(b.dataset.case)); $('evTabs').children[current].focus({preventScroll:true});}
  };
  $('evTimeline').onclick = e => {
    const b = e.target.closest('button[data-pick]');
    if (b) inspect(Number(b.dataset.pick));
  };
  window.localizeEvidence = chinese => {
    zh = chinese;
    const [distance,angle] = data[0].roundtrip;
    $('roundtrip').textContent = distance.toExponential(2)+' m / '+angle.toExponential(2)+'°';
    show(current,selected);
  };
})();
