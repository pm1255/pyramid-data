(()=>{
  'use strict';
  const {t,repo} = window.publication;
  const base = 'media/annotation/';
  // Verified with python -m scripts.export_annotation_figure ANNOTATION_RUN --check.
  const records = [
    {"name":"hifi","queries":[[184,206,229,252,275],[184,202,220,238,256,275],[184,195,217,242,264,275]],"review":264,"tasks":[89,184,275,360,452],"motion":[13,26,45,56,76,89,100,112,128,146,160,174,184,200,213,228,247,264,275,289,304,314,330,346,360,373,393,412,432,452],"closures":[193,219],"frame":275,"box":[304,56,316,76],"area":168,"missing":0},
    {"name":"ego","queries":[[121,149,178,207,236],[121,144,167,190,213,236],[121,135,162,195,222,236]],"review":195,"tasks":[121,236,352],"motion":[20,42,55,73,88,101,121,133,152,174,199,221,236,251,268,281,302,317,339,352],"closures":[],"frame":0,"box":[218,272,290,352],"area":3630,"missing":271}
  ];

  function image(src, alt, frame, caption, overlay='') {
    return `<div class="af-item">
      <a class="af-image${overlay?' af-detail':''}" href="${base+src}" target="_blank" rel="noopener">
        <span class="af-photo"><img loading="lazy" src="${base+src}" alt="${alt}">${overlay}</span>
        <small>F${frame}</small>
      </a><b>${alt}</b><span>${caption}</span></div>`;
  }

  function strip(label, ends, kept) {
    let from=0;
    const segments=ends.map(to=>{
      const admitted=kept.some(([a,b])=>a===from && b===to);
      const state=admitted?t('published','已发布'):t('candidate / withheld','候选 / 未发布');
      const bar=`<span style="flex:${to-from}" class="${admitted?'af-on':''}" title="F${from}–${to} · ${state}"></span>`;
      from=to;
      return bar;
    }).join('');
    return `<div class="af-strip"><span>${label}</span><div>${segments}</div><output>${kept.length} / ${ends.length}</output></div>`;
  }

  function show(root, index) {
    const r=records[index], e=window.EXAMPLES[index], ego=index===1;
    const [start,end]=e.goal, [x,y,x2,y2]=r.box;
    const height=ego?480:512;
    const times=([a,b])=>`F${a}–${b}`;
    const selected=e.motions.map(times).join(' / ');
    const marker=`<img class="af-mask" src="${base+r.name}-mask.png" loading="lazy" alt="">
      <i style="left:${x/640*100}%;top:${y/height*100}%;width:${(x2-x)/640*100}%;height:${(y2-y)/height*100}%"></i>`;
    const cards=[
      image(`${r.name}-${start}.jpg`,t('4B proposal','4B 提议'),start,
        ego?t('Move miscellaneous items into the cabinet. Object placement is unverified.','将杂物移动到柜内，物体放置未被证实。'):
        t('Take a “reusable container” out of the microwave.','从微波炉取出“可重复使用的容器”。')),
      image(`${r.name}-${r.review}.jpg`,t('8B recheck','8B 复核'),r.review,
        ego?t('Both checks support a local door-closing observation only.','两次核验只支持局部关门观察。'):
        t('Both checks support removing a container. Reusability is unconfirmed.','两次核验均支持“取出容器”，无法判断能否重复使用。')),
      image(`${r.name}-goal.jpg`,t('P1 · Goal image','P1 · 目标图'),end,
        ego?t('Keep the last image. The item’s final location remains unclear.','保留柜门末帧。物品是否放好仍未知。'):
        t('Keep the terminal frame with the accepted subtask.','保留通过核验的子任务末帧。')),
      image(`${r.name}-${ego?'0':'goal'}.jpg`,t('P1 · Mask candidate','P1 · 候选掩码'),r.frame,
        ego?t(`Blue bottle at F0. ${r.missing} frames lack masks, including F${end}.`,
          `F0 圈中蓝色水瓶。含 F${end} 在内的 ${r.missing} 帧缺少掩码。`):
        t(`The ${r.area}-pixel mask lies above the container. Tracking stayed unverified.`,
          `这 ${r.area} 个像素落在餐盒上方，跟踪结果未通过核验。`),marker)
    ];
    root.querySelectorAll('[data-af]').forEach((btn,i)=>btn.setAttribute('aria-pressed',String(i===index)));
    root.querySelector('.af-source').textContent=`${e.frames} ${t('frames','帧')} · ${e.fps} Hz`;
    const target=root.querySelector('.af-body');
    target.dataset.case=r.name;
    target.innerHTML=`<div class="af-key">
      <strong>${t('P0 · Semantic labels','P0 · 语义标注')}</strong>
      <span>${t('Canonical release','本体已发布')}</span><span>${t('Candidate / withheld','候选 / 未发布')}</span>
    </div>
    ${strip(t('Subtask','子任务'),r.tasks,ego?[]:[e.goal])}
    ${strip('Motion CoT',r.motion,ego?[]:e.motions)}
    <div class="af-read"><strong>${times(e.goal)}</strong> · ${ego?t('Move items into cabinet · candidate','将杂物移动到柜内 · 候选'):t('Remove container','取出容器')}
    <span><strong>${selected}</strong> · ${ego?t('Left hand reaches in. Video only.','左手伸入，仅有视频证据。'):
    t(`Right gripper closes, net shift ${e.windows[0][3]} cm.`,`右夹爪收拢，净移 ${e.windows[0][3]} cm。`)}</span></div>
    <div class="af-frames">${cards.join('')}</div>
    <div class="af-note">${ego?t('Visual contact was reported. No sensor contact was published.',
      '模型描述中出现可见接触，传感器接触标签为 0。'):
      t(`Right gripper closures at F${r.closures.join(' and F')} yielded no confirmed contact.`,
      `F${r.closures.join('、F')} 检出右夹爪闭合，确认接触为 0 次。`)}
    <a href="${repo}/blob/main/docs/media/annotation/README.md">${t('Frames & credits','帧号与来源')} ↗</a></div>
    <details class="af-queries">
      <summary>${t('Frames sampled by Qwen3-VL','查看 Qwen3-VL 的采帧记录')}</summary>
      ${r.queries.map((frames,i)=>`<div><b>${[t('4B proposal','4B 提议'),t('8B verification','8B 核验'),t('8B recheck','8B 复核')][i]}</b>
        <span>${frames.map(f=>'F'+f).join(' · ')}</span></div>`).join('')}
      <a href="media/samples/${r.name}.mp4#t=${start/e.fps},${end/e.fps}" target="_blank" rel="noopener">${t('Play the subtask','播放子任务片段')} ↗</a>
    </details>`;
  }

  for (const root of document.querySelectorAll('.annotation-figure')) {
    if(root.closest('[hidden]')) continue;
    root.innerHTML=`<div class="af-tabs" role="group" aria-label="${t('Annotation example','标注实例')}">
      <button type="button" data-af="0">${t('HiFi · Microwave','HiFi · 微波炉')}</button>
      <button type="button" data-af="1">${t('EgoTouch · Locker','EgoTouch · 储物柜')}</button>
      <span class="af-source"></span></div><div class="af-body" aria-live="polite"></div>`;
    root.querySelectorAll('[data-af]').forEach((b,i)=>b.onclick=()=>show(root,i));
    show(root,0);
  }
})();
