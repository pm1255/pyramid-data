// The paper page reads aggregate counts only. See scripts/export_tags.py.
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const stats = window.TAG_STATS;
  const fmt = value => value.toLocaleString('en-US');
  const sum = values => values.reduce((s, x) => s + x, 0);
  const route = Array.from($('route').children);
  const textFields = ['skill', 'object', 'scene', 'context'];
  const traceFields = ['motion', 'coordination', 'direction', 'gripper'];
  const labels = {
    skill: ['Skill', '技能'], object: ['Object', '物体'], scene: ['Scene', '明确场景'],
    context: ['Context', '环境线索'], motion: ['Motion type', '运动形式'],
    coordination: ['Hand activity', '双手活动'], direction: ['Dominant direction', '主轴方向'],
    gripper: ['Gripper change', '夹爪变化']
  };
  const descriptions = {
    skill: ['Verbs in an instruction express intent. A “place” match alone cannot confirm a successful placement.',
            '按指令中的动作词分类。“放置”表示任务意图，是否成功还要核验结果。'],
    object: ['We count objects mentioned in the instruction. They can be a target, tool or container. The first mention may have any of these roles.',
             '统计指令提及的物体。目标、容器、工具都可能命中，首个提及的物体未必是操作目标。'],
    scene: ['Only explicit place names count. Two episodes name a home. We keep the rest unknown, even if an appliance is mentioned.',
            '只采用明确写出的地点。两条指令提到住宅，其余片段保持未知。出现厨具也不推断拍摄地点是厨房。'],
    context: ['A drawer, a shelf or an appliance gives a context cue even if the room is unknown.',
              '从抽屉、搁架或烹饪设备等词提取环境线索。即使房间类型未知，也能保留这些信息。'],
    motion: ['The most frequent known window type represents the episode. A window can include both translation and rotation.',
             '取片段内已知运动窗的众数。一个运动窗可以同时发生平移与转动，也可以两侧运动不同。'],
    coordination: ['Activity follows hand displacement, rotation and gripper changes. Activity on both sides does not establish coordinated intent.',
                   '依据各手的位移、转角和夹爪变化判断活动，取已知窗的众数。双侧活动不能直接证明双手在协作。'],
    direction: ['Each window uses the larger hand displacement and its largest signed component in the initial right-hand frame. Under 5 mm counts as negligible.',
                '在片段起始右手坐标系下，每窗选净移较大的一手，取最大分量的带符号轴。低于 5 毫米记为无显著净移，再按窗取众数。'],
    gripper: ['Events are combined across the entire episode. A closing event alone cannot establish contact or a successful grasp.',
              '汇总整段出现的夹爪事件，出现过张开和闭合就记为“有开有合”。单凭闭合无法证明接触或成功抓取。']
  };
  const en = {
    放置:'Place',打开:'Open',拿取:'Pick up',更换:'Replace',取出:'Take out',关闭:'Close',折叠:'Fold',清理:'Clear',
    放回:'Put back',推动:'Push',擦洗:'Scrub',摆正:'Align',卷起:'Roll up',按压:'Press',盛取:'Scoop',倾倒:'Pour',
    覆盖:'Cover',收纳:'Store',交接:'Hand over',操作设备:'Use device',
    纸巾盒:'Tissue box',相框:'Photo frame',抽屉:'Drawer',锅:'Pot',计算器:'Calculator',台灯:'Desk lamp',桌布:'Tablecloth',
    蒸盘:'Steamer tray',衣物:'Clothing',收纳盒:'Storage box',肥皂盒:'Soap dish',锅盖:'Pot lid',柜中物品:'Cabinet contents',
    笔:'Pen',笔袋:'Pencil case',创可贴:'Adhesive bandage',化妆工具:'Makeup tool',餐盒:'Food container',毛巾:'Towel',
    马桶:'Toilet',马桶刷:'Toilet brush',微波炉:'Microwave',沐浴露:'Body wash',喷瓶:'Spray bottle',托盘:'Tray',文件夹:'Folder',
    棉球:'Cotton ball',柜门:'Cabinet door',牙刷:'Toothbrush',杯子:'Cup',风扇:'Fan',柜子:'Cabinet',长尾夹:'Binder clip',
    方块:'Block',夹爪:'Gripper',按钮:'Button',米饭:'Rice',勺子:'Spoon',电饭锅:'Rice cooker',蔬菜:'Vegetable',面包:'Bread',
    护肤品:'Skincare product',行李箱:'Suitcase',置物架:'Rack',收纳篮:'Basket',手机壳:'Phone case',杂物:'Miscellaneous items',
    住宅:'Home',桌面:'Tabletop',柜屉:'Cabinet or drawer',烹饪设备:'Cooking appliance',储物容器:'Storage container',
    卫浴设施:'Bathroom fixture',冰箱:'Refrigerator',搁架:'Shelf',
    平移与转动:'Translate + rotate',双侧不同运动:'Different motions',平移:'Translation',双侧活动:'Both active',
    右侧为主:'Right dominant',左侧为主:'Left dominant',双侧低活动:'Both low activity',
    无显著净移:'Negligible shift',有开有合:'Opens and closes',闭合:'Closes',张开:'Opens',稳定:'Steady'
  };
  const stages = [
    [
      ['Camera streams, tracked hands or joint records', '相机视频、手持位姿或关节记录'],
      ['Preserve source clocks and units. Anchor eligible UMI hands to the first valid right-hand pose. Keep video-only episodes free of action columns.',
       '保留原始时钟和单位。可对齐的 UMI 双手共用首个有效右手位姿作锚点。纯视频保留原有观测，不补造动作。'],
      ['Parquet, media and frame metadata', 'Parquet、视频与坐标信息'], 'conversion', 'pipeline.py'
    ], [
      ['Converted episodes', '转换后的片段'],
      ['Read the files back. Check timing and decoding, pose continuity and frame recovery, or joint units and actuator limits. Keep all nine flagged episodes for review.',
       '回读文件。分别核查时钟与解码、位姿连续性与坐标还原、关节单位与执行器范围。9 条异常记录保留原值并隔离。'],
      ['Pass and quarantine manifests', '通过清单与隔离清单'], 'quality', 'checks.py'
    ], [
      ['Eligible observations and evidence', '通过源质检的观测与证据'],
      ['Measure motion windows and independently verify visual goals and Motion CoT. One additional episode had no releasable fields. Two episodes have verified semantics.',
       '提取运动窗，独立核验视觉子任务与 Motion CoT。另有 1 条片段没有可发布字段。仅 2 条片段具有核验语义。'],
      ['Measurements, subtasks and motion records', '测量、子任务与动作清单'], 'annotation', 'annotation/driver.py'
    ], [
      ['All instructions + accepted measurements', '全部指令与核验通过的运动测量'],
      ['Match skills, objects, places and context in text. Summarize motion type, hand activity, direction and gripper events across valid windows. Preserve missing values.',
       '提取技能、物体、场景、环境线索。有效窗汇总出运动形式、双手活动、主轴方向和夹爪变化。缺失维度记为未知。'],
      ['Episode and window labels', '片段级与逐窗标签'], 'tags', 'analysis_tags.py'
    ], [
      ['Aligned bimanual UMI episodes', '已对齐且双手运动连续的 UMI 片段'],
      ['Group by source identity, then split 904 / 113 / 113 for training, validation and test. Fit scaling and cluster centres on training data only. Flag near neighbours for review.',
       '按来源标识分组，训练、验证、测试分别为 904、113、113 条。仅用训练集拟合标准化参数和簇中心，标记相似近邻。'],
      ['Split IDs, 12 clusters and neighbours', '分区、12 个轨迹簇及近邻'], 'trace', 'analysis_trajectory.py'
    ], [
      ['20,103 adjacent training pairs', '20,103 对相邻训练窗'],
      ['After 40 warm-up steps, compare each episode gradient with the validation gradient. Keep all 22 negative-cosine episodes. The test split has no role in scoring.',
       '预热 40 步后比较各片段梯度与验证梯度。余弦为负的 22 条片段仍保留。测试集不参与评分。'],
      ['Loss, gradient norm and cosine', '损失、梯度范数和方向余弦'], 'gradient', 'analysis_proxy.py'
    ], [
      ['Primary skills, clusters and gradient scores', '主技能、轨迹簇与梯度分数'],
      ['Compare uniform, coverage, gradient and combined samplers on next-window displacement. Each pair has at most three times the uniform probability.',
       '在下一窗位移预测任务上对比均匀、覆盖、梯度与联合采样。每个窗对的概率最多为均匀基线的 3 倍。'],
      ['Training probabilities and sampled pairs', '训练权重与抽样窗对'], 'results', 'analysis_proxy.py'
    ], [
      ['Validation curves and baseline', '验证曲线和均匀基线'],
      ['Compare the validation winner with uniform on held-out data. No test gain appeared. The next audit should address 38 cross-split neighbour pairs and limited device coverage.',
       '在留出集比较验证优选配方和均匀基线。本轮测试未见提升。后续优先核查 38 对跨分区近邻，并补充独立设备的数据。'],
      ['Test report and collection priorities', '测试报告与补采线索'], 'feedback', 'analysis.py'
    ]
  ];
  const motifs = [
    '<path d="M2 5h8l9 9h9M2 14h26M2 23h8l9-9M30 4h11v20H30zM33 10h5m-5 4h5m-5 4h5"/>',
    '<path d="M1 16h6l5-10 6 17 5-10h4"/><circle cx="33" cy="14" r="9"/><path d="m29 14 3 3 5-6"/>',
    '<path d="M3 3h36v7H3zM3 14h12v6H3zM19 14h20v6H19zM3 25h36"/><path d="M29 2v25" class="highlight"/>',
    '<path d="M2 5h13l10 10-10 10L2 12zM22 4h9l10 10-9 9h-4"/><circle cx="9" cy="10" r="2"/>',
    '<g fill="currentColor" stroke="none">'+[[6,8],[10,5],[12,11],[3,13],[19,18],[23,22],[27,16],[17,24],[36,8],[32,5],[40,4],[39,12]].map(([x,y])=>`<circle cx="${x}" cy="${y}" r="2.3"/>`).join('')+'</g>',
    '<path d="M4 24 28 4m-8 0h8v8M4 24l36-6m-6-4 6 4-5 6"/><path class="highlight" d="M17 13q5 3 5 8"/>',
    '<path d="M3 6h36M3 14h36M3 22h36"/><g fill="currentColor"><circle cx="13" cy="6" r="3"/><circle cx="30" cy="14" r="3"/><circle cx="20" cy="22" r="3"/></g>',
    '<path d="M3 4v21h37M7 6l8 11 8-4 8 6 9-2"/><path class="highlight" d="m7 8 8 4 8 8 8-4 9 6"/>'
  ];
  let locale = 0, selected = 0, dimension = 'object', mode = 'all', percentages = false;
  const t = (english, chinese) => locale ? chinese : english;
  const translate = value => locale ? value : en[value] || value;

  const realCases = [
    ['HiFi A · Both hands use the right-hand pose at F0. The largest position error after recovery was 0.037 µm.',
     'HiFi A 的 453 帧共用第 0 帧的右手坐标系。还原后位置最大误差为 0.037 微米。'],
    ['ALOHA · Gripper values exceeded the declared limits in 178 of 400 frames. We held the episode for review.',
     'ALOHA 的 400 帧中有 178 帧夹爪值越界，整条记录待复核。'],
    ['HiFi A · The container leaves the microwave at F184–275. Only F184–200 has verified Motion CoT.',
     'HiFi A 的取物子任务覆盖第 184–275 帧。其中只有第 184–200 帧的 Motion CoT 通过核验。'],
    ['HiFi A · The most frequent direction is +X. Within F184–200, the right hand leads along −Z.',
     'HiFi A 整段最常见的方向为 +X，但第 184–200 帧由右手主导，主轴方向为 −Z。'],
    ['The 74 training episodes for “take out” span four clusters. Eleven fall into C08, including A and B.',
     '74 条“取出”训练片段分布在四个簇中，A、B 都属于包含 11 条“取出”记录的 C08。'],
    ['A and B share the same skill. Their gradient cosines with validation differ, at 0.340 and 0.561.',
     '同样是从微波炉取出餐盒，A、B 与验证集梯度的余弦分别为 0.340 和 0.561。'],
    ['Under the combined recipe, each pair from A receives 0.869× the uniform probability. B receives 1.145×.',
     '联合配方下，A、B 的单窗对概率分别为均匀基线的 0.869 倍和 1.145 倍。'],
    ['The combined recipe led on validation. Test error rose from 35.4241 to 35.4429 cm².',
     '联合配方在验证集上领先，留出测试误差却从 35.4241 升至 35.4429 cm²。']
  ];
  function selectStage(index) {
    selected = index;
    route.forEach((node,i)=>node.setAttribute('aria-pressed', String(i===index)));
    const [input,rule,output,anchor,source] = stages[index];
    $('routeDetail').innerHTML = `
      <div><small>${t('Input','输入')}</small><b>${input[locale]}</b></div>
      <div><small>${t('Decision','处理规则')}</small>${rule[locale]}</div>
      <div><small>${t('Output','输出')}</small><b>${output[locale]}</b>
        <a href="#${anchor}">${t('View example ↓','查看实例 ↓')}</a>
        <a href="https://github.com/pm1255/pyramid-data/blob/main/pyramid/${source}">${t('Code ↗','源码 ↗')}</a></div>
      <div class="routeExample"><b>${t('In this run','实测案例')}</b>${realCases[index][locale]}</div>`;
  }
  route.forEach((node,i)=>{
    node.insertAdjacentHTML('afterbegin',`<svg aria-hidden="true" viewBox="0 0 44 28">${motifs[i]}</svg>`);
    node.onclick=()=>selectStage(i);
  });
  document.querySelectorAll('.inputs a').forEach(link=>{
    link.onclick=()=>{ $('sources').children[Number(link.dataset.profile)].click() };
  });

  function createFieldButtons(host, keys) {
    $(host).innerHTML = keys.map(key=>`
      <button data-field="${key}" aria-controls="tagHistogram">
        <span>${labels[key][locale]}</span><b>${stats.dimensions[key].all.length}</b>
      </button>`).join('');
    $(host).onclick=e=>{
      const button=e.target.closest('button[data-field]');
      if(button){dimension=button.dataset.field; drawTags()}
    };
  }
  function drawTags(){
    const d=stats.dimensions[dimension], isText=textFields.includes(dimension);
    const rows=d[isText ? mode : 'primary'];
    const total=stats.total;
    document.querySelectorAll('[data-field]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.field===dimension)));
    $('dimensionTitle').textContent=labels[dimension][locale];
    $('tagModes').hidden=!isText;
    for(const button of $('tagModes').children)button.setAttribute('aria-pressed',String(button.dataset.mode===mode));
    $('tagExplanation').innerHTML=`<p>${descriptions[dimension][locale]}</p>
      <div class="tagCoverage">
        <span>${t('Classes','类别')} <b>${rows.length}</b></span>
        <span>${t('Labeled','有标签')} <b>${fmt(d.known)}</b></span>
        <span>${t('Unknown','未知')} <b>${fmt(total-d.known)}</b></span>
        <span>${t('Coverage','覆盖率')} <b>${(d.known/total*100).toFixed(2)}%</b></span>
      </div>`;
    const list=$('tagHistogram');
    const top=rows[0]?.[1]||1;
    list.innerHTML=rows.map(([label,count])=>`
      <div class="labelBar">
        <span>${translate(label)}</span>
        <span class="labelTrack"><i style="width:${100*count/top}%"></i></span>
        <b>${fmt(count)}</b><span>${(count/total*100).toFixed(2)}%</span>
      </div>`).join('');
    list.scrollTop=0;
    $('tagNote').textContent=t('Bar length is relative to the largest class. Percentages use the full sample.','条长相对当前最高频类别缩放，百分比按全部片段计算。')+
      (rows.length>7?t(' Scroll to see every class.','滚动可查看全部类别。'):'');
  }
  function drawCross(){
    const {rows,columns,counts}=stats.cross;
    const totals=columns.map((_,i)=>sum(counts.map(row=>row[i])));
    function rowHTML(label, values,footer=false){
      const subtotal=sum(values);
      const cells=values.map(value=>{
        const ratio=subtotal?value/subtotal:0;
        const bg=footer?'':`style="background:rgba(27,136,113,${ratio*.35})"`;
        return `<td ${bg}>${percentages?(ratio*100).toFixed(1)+'%':fmt(value)}</td>`;
      }).join('');
      return `<tr><th scope="row">${label}</th>${cells}<td>${fmt(subtotal)}</td></tr>`;
    }
    $('crossTable').innerHTML=`<thead><tr><th>${t('Primary skill','主技能')}</th>${columns.map(c=>'<th>'+translate(c)+'</th>').join('')}<th>${t('Episodes','片段数')}</th></tr></thead>
      <tbody>${rows.map((name,i)=>rowHTML(translate(name),counts[i])).join('')}</tbody>
      <tfoot>${rowHTML(t('All','总计'),totals,true)}</tfoot>`;
    Array.from($('crossMode').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===Number(percentages))));
  }
  window.localizeOverview=isChinese=>{
    locale=Number(isChinese);
    selectStage(selected);
    createFieldButtons('textFields',textFields);
    createFieldButtons('traceFields',traceFields);
    $('tagModes').innerHTML=`<button data-mode="all">${t('All matches','全部候选')}</button><button data-mode="primary">${t('First match','只取首项')}</button>`;
    $('tagModes').onclick=e=>{
      if(e.target.dataset.mode){mode=e.target.dataset.mode;drawTags()}
    };
    $('crossMode').innerHTML=`<button>${t('Episode count','片段数')}</button><button>${t('Within skill %','技能内占比')}</button>`;
    $('crossMode').onclick=e=>{
      if(e.target.matches('button')){percentages=e.target===$('crossMode').lastElementChild;drawCross()}
    };
    drawTags();
    drawCross();
  };
})();
