// Four local workspaces share immutable evidence. The site only reads published examples.
(() => {
  'use strict';
  if(!window.publication) return;
  const {zh,t,lang,repo,lab}=window.publication;
  const story=document.body.classList.contains('story');
  const src=path=>repo+'/blob/main/'+path;
  const link=(href,label)=>'<a href="'+href+'">'+label+'</a>';
  const home=id=>(story?'index.html?lang='+lang:'')+'#'+id;
  const method=id=>(story?'':'method.html?lang='+lang)+'#'+id+(zh?'':'-en');
  const number=n=>n.toLocaleString('en-US');
  const pad=n=>String(n).padStart(2,'0');

  // The arrows refer to producer/consumer relationships, not sample counts.
  function system(root){
    const tiers=[
      [t('Physical robot','真机'),'2',t('Joints + commands','关节与指令')],
      ['UMI','1,136',t('Poses + grippers','位姿与夹爪')],
      [t('Simulation','仿真'),'1',t('State + targets','状态与目标')],
      [t('First-person','第一视角'),'2',t('RGB + clock','视频与时钟')]
    ];
    const workspace=[
      [t('Data and QA','数据与质检'), 'frontend/app.js',
        t('Adapters → Episode → Parquet + MP4','适配器 → Episode → Parquet 与视频'),
        t('Read back by profile, verify and merge by source.','分型回读，按来源核实重复片段。'),
        t('1,132 pass　/　9 held','通过 1,132　/　隔离 9'),'manifest.jsonl','inspection'],
      [t('Annotation','自动标注'),'pyramid/annotation/dashboard.py',
        t('Boundaries → measures + visual reviews','边界融合 → 运动测量与视觉复核'),
        t('Admit each field on its own evidence.','分别判断每个字段能否用于监督。'),
        t('1,131 with usable fields','1,131 条含可用字段'),'measurements.jsonl','supervision'],
      [t('Analysis & sampling','分析与配比'),'frontend/analysis.js',
        t('Tags + clusters + gradients → weights','标签、轨迹簇、梯度 → 采样概率'),
        t('Fit on train, select on validation, check held-out data.','训练集拟合，验证集选配方，测试集留出。'),
        t('20,103 training pairs','20,103 对训练窗'),'train.jsonl','study']
    ];
    root.innerHTML='<div class="sys-tiers">'+tiers.map(([name,n,note],i)=>
      '<div><span>'+name+'</span><b style="--tier:'+i+'">'+n+'</b><small>'+note+'</small></div>').join('')+'</div>'+
      '<div class="sys-body"><div class="sys-route">'+workspace.map(([name,path,flow,rule,n,file,target],i)=>
        '<div><header><a href="'+home(target)+'">'+(i+1)+'　'+name+' ↗</a><code>'+file+'</code></header><strong>'+flow+'</strong><span>'+rule+'</span><em>'+n+'</em></div>'
      ).join('')+'</div><div class="sys-branch"><a href="'+home('embodiment')+'">↳　4　Ego2Robot ↗</a><span>'+
      t('Separate RGB path → hand estimates → IK → simulated replay → independent checks','独立 RGB 支路 → 双手估计 → 逆运动学 → 仿真回放 → 独立质检')+
      '</span><b>'+t('Training weight 0','训练权重 0')+'</b></div></div>'+
      '<p class="sys-legend">'+t('Tier width indicates capture type. Counts are unique episodes. The replay branch is outside these six sources.','金字塔宽度仅表示采集层级，数字为去重片段数。回放支路不计入六源统计。')+'</p>';
  }
  function modules(root){
    const rows=[
      [t('Sources','数据来源'),t('5 adapters → 4 capture profiles','5 个适配器 → 4 类采集方式'),
       t('Identify source, camera, clock, units and valid channels. A video carries no invented actions.','登记来源、相机、时间戳、单位和有效位。纯视频不生成动作列。'),
       'model.py','Episode','inventory','architecture'],
      [t('Conversion','格式与坐标'),t('Standardize tools → anchor → serialize','统一工具轴 → 共用锚点 → 写入'),
       t('Both hands and valid absolute targets share the first valid right pose. Store the inverse and masks.','左右手与有效绝对目标共用首个有效右手位姿，保存逆变换和掩码。'),
       'frames.py','meta/source.json','align','coordinates'],
      [t('Source QA','分型质检'),t('Read back → inspect → merge','回读文件 → 按类型检查 → 合并去重'),
       t('Check timing, kinematics or joint limits. Hold nine records. Collapse three matching HiFi duplicates.','查时钟、位姿或关节范围。9 条待复核，3 条同源 HiFi 重复记录在核对后折叠。'),
       'checks.py','quarantine.jsonl','inspection','coordinates'],
      [t('Annotation','自动标注'),t('Measure → propose → review','测量 → 提议 → 独立复核'),
       t('Fuse signals at boundaries. Verify subtask, motion, spatial and contact evidence separately.','融合动作边界，按字段核验子任务、Motion CoT、空间与接触，拒绝的语义不抹去有效测量。'),
       'annotation/driver.py','subtasks.jsonl','supervision','annotation'],
      [t('Release audit','标注证据审计与发布'),t('Evidence → gate → manifest','证据核验 → 发布门控 → 清单'),
       t('Re-read source hashes and verify each field before writing accepted, quarantine and domain manifests.','回读源哈希，逐字段核验后写入 accepted、quarantine 和域标注清单。'),
       'annotation/quality.py','accepted.jsonl + domain_annotations.jsonl','supervision','annotation'],
      [t('Robot replay','本体转换'),t('RGB → hand targets → simulated joints','RGB → 双手目标 → 仿真关节'),
       t('A parallel route checks joint steps, contact and tracking error. Its estimates remain separate.','独立支路检查关节步长、碰撞和跟踪残差。估计动作单独保存。'),
       '../scripts/e2r_rgb_render.py','quality.json','embodiment','embodiment'],
      [t('Labels','离散标签'),t('Text matches + motion windows','指令词表与运动窗分别汇总'),
       t('Preserve all matches and the primary skill. Use only accepted measurements for motion labels.','保存词表候选和首项技能。动作标签只取自已放行测量，缺少证据写未知。'),
       'analysis_tags.py','tags.jsonl','facets','tags'],
      [t('Clustering','轨迹聚类'),t('Group split → 361 features → 12 clusters','来源分组 → 361 维特征 → 12 簇'),
       t('Fit the transform, centres and PCA on training data. Compare neighbours in full space.','只用训练集拟合缩放、簇中心及 PCA。全维度查近邻，标记跨分区候选。'),
       'analysis_trajectory.py','trajectories.jsonl','atlas','sampling'],
      [t('Gradients','样本梯度'),t('Warm up → compare gradients','均匀预热 → 计算方向余弦'),
       t('Compare each training episode with validation at the same checkpoint. Keep all 22 negative cases.','同一参数点比较各训练片段和验证梯度。22 条负余弦样本仍保留。'),
       'analysis_proxy.py','scores.jsonl','alignment-score','sampling'],
      [t('Sampling','数据配比'),t('Multiply → cap → normalize','组合倍率 → 限幅 → 重新分配'),
       t('Combine skill, cluster and gradient factors. Cap mass at three times baseline and sample a pair.','主技能和簇的覆盖系数叠加梯度因子。片段概率至多为基线三倍，再在片段内均匀抽窗对。'),
       'analysis_proxy.py','train.jsonl','study','sampling'],
      [t('Domain Remix ratio','域级 Remix 配比'),t('Loss + success + gradient → bounded autoregressive mix','Loss + 成功率 + 梯度 → 有上限的自回归配比'),
       t('Rank robot and simulation domains against the benchmark gradient, then update proportions round by round.','用 benchmark 梯度比较真机与仿真域，按 loss、成功率和方向相似度逐轮更新比例。'),
       'domain_mixing.py','domain_mix.json','domain-ratio','domain-ratio'],
      [t('Feedback','实验反馈'),t('Validation choice → held-out test','验证选型 → 留出测试'),
       t('Compare four recipes under equal compute. Read error beside validation counts before deciding what to collect.','等预算对比四种配方。把验证误差和样本量放在一起看，确定下一轮补采方向。'),
       'analysis.py','summary.json','study','results']
    ];
    const bands={
      0:[t('Layer 1 · Intake and orchestration','第一层 · 接入与编排'),t('Register source identity, clocks and batch state before any downstream decision.','先登记来源身份、时钟和批次状态，再交给下游判断。')],
      1:[t('Layer 2 · Conversion and source QA','第二层 · 转换与质检'),t('Canonicalize units and coordinates, then read the saved files back.','统一单位和坐标，并回读写出的文件。')],
      3:[t('Layer 3 · Multi-domain annotation','第三层 · 多域自动标注'),t('Choose the evidence path for robot, UMI, simulation or Ego records.','按真机、UMI、仿真或 Ego 选择证据路径。')],
      4:[t('Layer 4 · Evidence audit and publication','第四层 · 标注证据审计与发布'),t('Keep candidates traceable while only field-level evidence enters the release manifest.','保留候选的追溯链，只让字段级证据进入发布清单。')],
      5:[t('Separate branch · Ego2Robot replay','独立支路 · 本体转换'),t('Use robot replay to inspect geometry without changing training labels.','用机器人回放检查几何，不改写训练标签。')],
      6:[t('Layer 5 · Diversity and mixture experiments','第五层 · 多样性衡量与配比'),t('Use labels, trajectories and gradients to test sampling under a fixed budget.','在固定预算下用标签、轨迹和梯度检验配比。')]
    };
    const effects=[
      t('Effect: one episode ID and one source manifest for every downstream module.','效果：下游模块共享同一个片段身份和来源清单。'),
      t('Effect: the saved Parquet, video and coordinate frame can be reproduced from disk.','效果：Parquet、视频和坐标系都能从磁盘回读复现。'),
      t('Effect: pass, review and quarantine explain whether a file is usable before annotation.','效果：pass、review 和 quarantine 先说明文件能否进入标注。'),
      t('Effect: measurements survive a failed semantic proposal, while unsupported claims stay withheld.','效果：语义提议失败时仍保留运动测量，缺证据的判断保持隔离。'),
      t('Effect: accepted and quarantine files explain exactly why a field entered or left the training pool.','效果：accepted 和 quarantine 说明字段为何进入或离开训练池。'),
      t('Effect: three arm models expose reachability and tracking residuals with training weight zero.','效果：三种机械臂模型暴露可达性和跟踪残差，训练权重为零。'),
      t('Effect: label distributions expose intent, object, hand state and motion coverage.','效果：标签分布展示意图、物体、手型和运动覆盖范围。'),
      t('Effect: clusters reveal trajectory variation while preserving source and split identity.','效果：聚类展示轨迹差异，同时保留来源和数据划分身份。'),
      t('Effect: gradient views show local alignment with the benchmark objective.','效果：梯度视图展示样本与 benchmark 目标的局部方向一致性。'),
      t('Effect: sampling choices remain experimental and can be checked on held-out data.','效果：配比保持为实验变量，并在留出数据上检查。'),
      t('Effect: domain loss, simulation success and gradient agreement become a bounded feedback curve; missing metrics return to intake.','效果：域 loss、仿真成功率和梯度一致性形成有上限的反馈曲线，缺少指标时返回接入层。'),
      t('Effect: feedback becomes a collection priority instead of an unexplained score.','效果：结果转成补采优先级，而不是无法解释的分数。')
    ];
    const visuals=[
      t('Visualization: source inventory and episode counts','可视化：来源清单与片段计数'),
      t('Visualization: shared-frame XY/XZ/YZ paths and round-trip readout','可视化：公共坐标 XY/XZ/YZ 轨迹与回算读数'),
      t('Visualization: per-source QA sparklines and review states','可视化：分来源质检条形图与复核状态'),
      t('Visualization: modality contract table and annotation timeline','可视化：模态契约表与标注时间线'),
      t('Visualization: accepted/quarantine gates and field audit','可视化：accepted/quarantine 门控与字段审计'),
      t('Visualization: synchronized replay and three-arm error curves','可视化：同步回放与三种机械臂误差曲线'),
      t('Visualization: discrete-label facets and distribution bars','可视化：离散标签矩阵与分布条形图'),
      t('Visualization: PCA scatter, cluster colors and point inspector','可视化：PCA 散点、轨迹簇和点选检查'),
      t('Visualization: gradient-cosine histogram and sample drill-down','可视化：梯度余弦直方图与样本回溯'),
      t('Visualization: recipe allocation and validation loss curves','可视化：配方分配与验证 loss 曲线'),
      t('Visualization: domain ratio table and autoregressive curve','可视化：域级比例表与自回归曲线'),
      t('Visualization: held-out comparison and next-collection card','可视化：留出对比与下一轮补采卡片')
    ];
    root.innerHTML=rows.map(([name,flow,rule,path,file,dest,section],i)=>{
      const code=path.startsWith('../')?path.slice(3):'pyramid/'+path;
      const band=bands[i]?'<div class="module-layer-band"><b>'+bands[i][0]+'</b><span>'+bands[i][1]+'</span></div>':'';
      const layerKey=i<1?'layer-1':i<3?'layer-2':i<5?'layer-3-4':i===5?'branch':'layer-5';
      return band+'<div class="module-row" id="module-'+pad(i+1)+'" data-layer="'+layerKey+'"><a href="'+home(dest)+'"><small>'+pad(i+1)+'</small>'+name+' ↗</a>'+
        '<div><b>'+flow+'</b><span>'+rule+'</span><em>'+effects[i]+'</em><small class="module-visual">'+visuals[i]+'</small></div><div>'+link(src(code),code.split('/').pop()+' ↗')+
        '<code>'+file+'</code>'+link(method(section),t('Read method','原理与实现'))+'</div></div>';
    }).join('');
  }

  function coordinates(root){
    const data=window.ALIGNMENT, colors=['#1858ba','#b74a17'];
    const hands=[t('Left','左手'),t('Right','右手')];
    root.innerHTML='<div class="xy-chart"></div><div class="xy-toolbar"><button>XY</button><button>XZ</button><button>YZ</button>'+
      '<input type="range" min="0" max="'+(data.frames.length-1)+'" step="1" value="0" aria-label="'+t('Window endpoint','运动窗端点')+'"><output></output></div>'+
      '<div class="xy-cues">'+[0,184,200,275,452].map(n=>'<button data-jump="'+n+'">F'+n+'</button>').join('')+
      '<span></span></div><div class="xy-readout"></div><div class="measure-note">'+t('HiFi A · 31 measured window endpoints, connected in time order. Positions in mm. The left plot reverses the saved transform.','HiFi A · 31 个实测窗端点按时间连线，单位 mm。左图用保存的逆变换还原到源坐标。')+' '+link(src('scripts/export_alignment.py'),t('Figure data ↗','作图数据 ↗'))+'</div>';
    let plane=0,index=0;
    const plot=root.querySelector('.xy-chart'), range=root.querySelector('input');
    const controls=[...root.querySelectorAll('.xy-toolbar button')];
    const cue=root.querySelector('.xy-cues span');
    const bounds=(pts,dim)=>{
      const values=pts.flat().map(row=>row[dim]);
      return [Math.min(...values),Math.max(...values)];
    };
    function draw(){
      const axes=[[0,1],[0,2],[1,2]][plane];
      controls.forEach((b,i)=>b.setAttribute('aria-pressed',i===plane));
      const series=[data.source,data.aligned];
      const extent=Math.max(...series.flatMap(s=>axes.map(d=>{const [a,b]=bounds(s,d);return b-a})));
      const scale=165/Math.max(1,extent);
      plot.innerHTML=series.map((s,j)=>{
        const [a,b]=axes.map(d=>bounds(s,d).reduce((v,u)=>v+u)/2);
        const px=p=>165+(p[axes[0]]-a)*scale, py=p=>111-(p[axes[1]]-b)*scale;
        const grid=Array.from({length:5},(_,i)=>'M'+(49+58*i)+' 14V207M20 '+(19+46*i)+'H308').join('');
        const paths=colors.map((color,h)=>{
          const points=s.map(pair=>px(pair[h]).toFixed(2)+','+py(pair[h]).toFixed(2));
          return '<g stroke="'+color+'" fill="none"><polyline points="'+points.join(' ')+'" stroke-width="1.4" opacity=".42"/>'+
            '<polyline points="'+points.slice(0,index+1).join(' ')+'" stroke-width="2.1"/>'+
            '<circle cx="'+px(s[index][h])+'" cy="'+py(s[index][h])+'" r="5" fill="'+color+'" stroke="white"/></g>';
        }).join('');
        return '<div><strong>'+(j?t('Shared right-hand frame','右手锚点坐标系'):t('Recovered source frame','还原的源坐标系'))+'</strong>'+
          '<svg viewBox="0 0 330 225" role="img" aria-label="'+controls[plane].textContent+'"><path d="'+grid+'" stroke="#dfe3e9" fill="none"/>'+paths+
          '<path stroke="#373d45" stroke-width="2" d="M20 207h'+100*scale+'"/><g fill="#4a515a" font-size="12"><text x="20" y="220">100 mm</text><text x="280" y="220">'+
          'XYZ'[axes[0]]+' →</text><text x="7" y="12">'+ 'XYZ'[axes[1]]+' ↑</text></g></svg></div>';
      }).join('');
      root.querySelector('output').textContent='F'+data.frames[index];
      const d=p=>Math.hypot(...p[0].map((val,i)=>val-p[1][i]));
      cue.textContent=t('Hand separation','双手距离')+'　'+d(data.aligned[index]).toFixed(1)+' mm';
      root.querySelector('.xy-readout').innerHTML=series.map(s=>'<div>'+hands.map((name,h)=>'<span style="color:'+colors[h]+'">'+name+' <code>['+s[index][h].map(n=>n.toFixed(1)).join(', ')+']</code></span>').join('')+'</div>').join('');
      for(const b of root.querySelectorAll('[data-jump]')) b.setAttribute('aria-pressed',data.frames[index]===Number(b.dataset.jump));
    }
    range.oninput=()=>{index=+range.value;draw()};
    controls.forEach((b,i)=>b.onclick=()=>{plane=i;draw()});
    root.querySelectorAll('[data-jump]').forEach(b=>b.onclick=()=>{range.value=data.frames.indexOf(+b.dataset.jump);range.oninput()});
    draw();
  }

  function qa(root){
    const signals=[
      ['hifi','HiFi-UMI',t('Max speed','速度峰值'),'m/s',t('453 states, 452 matching action transitions','453 个状态，452 对相邻动作一致')],
      ['hy','Hy-UMI',t('Max speed','速度峰值'),'m/s',t('Registered tool axes, shared origin','工具轴已登记，共用原点')],
      ['fast','FastUMI',t('Max speed','速度峰值'),'m/s',t('Missing origin and axis evidence','缺少共同原点与轴映射依据')],
      ['ego','EgoTouch',t('Clock drift','时钟偏差'),'μs',t('353 decoded frames, no blackout','353 帧均可解码，无黑屏')],
      ['sim','ALOHA',t('Out of bounds','夹爪越界'),t('frames','帧'),t('178 flagged frames in 400','400 帧中 178 帧越界')],
      ['robot','SO-101',t('Hold intervals','指令不变'),t('steps','次'),t('Longest hold 2.73 s, unknown units','连续 2.73 秒不变，单位待确认')]
    ];
    root.innerHTML=signals.map(([key,name,metric,unit,why])=>{
      const {bins,review,n,hz}=window.QUALITY_PLOT[key];
      const peak=Math.max(...bins);
      const bars=bins.map((v,i)=>'<i title="'+(i+1)+' · '+v+' '+unit+'" style="height:'+Math.max(1,100*v/peak)+'%"></i>').join('');
      return '<a class="qa-spark '+(review?'held':'')+'" href="'+lab('quality').replace('#','&sample='+key+'#')+'"><div><b>'+name+' ↗</b><span>'+n+' F　'+hz+' Hz</span></div>'+
        '<div class="qa-bars" aria-hidden="true">'+bars+'</div><small>'+metric+' · max '+peak+' '+unit+'</small><strong>'+(review?t('Review','待复核'):t('Pass','通过'))+'</strong><span>'+why+'</span></a>';
    }).join('');
  }

  function facets(root){
    const keys=['skill','object','scene','context','motion','coordination','direction','gripper'];
    const names=zh?['技能','物体','明确场景','环境线索','运动形式','双手活动','主轴方向','夹爪开合']:
      ['Skill','Object','Scene','Context','Motion','Hand use','Axis','Gripper'];
    const sample=zh?['取出','餐盒、微波炉','未知','烹饪设备','平移与转动','双侧活动','+X','有开有合']:
      ['Take out','Food container, microwave','Unknown','Appliance','Translate + rotate','Both active','+X','Open + close'];
    const local=zh?['双侧不同运动','右侧为主','−Z','闭合']:['Different motions','Right dominant','−Z','Closing'];
    root.innerHTML='<div class="facet-grid">'+[0,1].map(g=>'<div><header><b>'+
      (g?t('Measured motion','轨迹实测'):t('Instruction cues','指令匹配'))+'</b><span>'+t('Episode A','片段 A')+'</span><span>'+
      (g?'F184–200':t('Known / 1,141','已知 / 1,141'))+'</span></header>'+
      keys.slice(g*4,g*4+4).map((k,i)=>'<button data-axis="'+k+'"><span>'+names[g*4+i]+'</span><b>'+sample[g*4+i]+'</b><span>'+
      (g?local[i]:number(window.TAG_STATS.dimensions[k].known))+'</span></button>').join('')+'</div>').join('')+'</div><div class="facet-chart"></div>';
    const buttons=Array.from(root.querySelectorAll('button'));
    function select(i){
      buttons.forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
      const d=window.TAG_STATS.dimensions[keys[i]];
      const items=d.all.filter(pair=>pair[0]!=='未知');
      root.querySelector('.facet-chart').innerHTML='<b>'+names[i]+'　'+items.length+t(' classes',' 类')+'　·　'+t('known','已知')+' '+number(d.known)+
        '　·　'+t('unknown','未知')+' '+number(1141-d.known)+' ('+(100*(1141-d.known)/1141).toFixed(1)+'%)</b><div>'+items.slice(0,6).map(([text,n])=>
        '<div><span>'+(zh?text:window.PYRAMID_WORDS[text]||text)+'</span><i style="--w:'+100*n/1141+'%"></i><b>'+n+'</b></div>').join('')+
        '</div><small>'+t('Up to six most frequent values. Bar lengths use all 1,141 episodes. Instruction fields allow multiple matches.','展示至多六个高频值，条长以 1,141 条片段为分母。指令允许多项命中。')+'</small>';
    }
    buttons.forEach((b,i)=>b.onclick=()=>select(i));
    select(6);
  }

  function domainRatio(root){
    const rows=[
      {name:t('Robot','真机'),base:.50,recommended:.2463,cosine:.200,action:t('decrease','降低')},
      {name:t('Simulation','仿真'),base:.50,recommended:.7537,cosine:.995,action:t('increase','提升')}
    ];
    const curve=[
      [.50,.50], [.4112,.5888], [.3535,.6465], [.3164,.6836], [.2923,.7077], [.2761,.7239]
    ];
    const W=520,H=190,L=42,R=18,T=16,B=32;
    const x=i=>L+(W-L-R)*i/(curve.length-1), y=v=>T+(1-v)*(H-T-B);
    const lines=curve.map((p,j)=>p.map((v,i)=>(x(i))+','+y(v)).join(' '));
    root.innerHTML='<div class="ratio-grid">'+
      '<div class="ratio-status"><b>'+t('Current batch','当前批次')+'</b><strong>'+t('fallback_first_layer','返回第一层')+'</strong><span>'+t('No robot/simulation benchmark JSON was supplied. The planner requests new domain metrics.','当前批次没有真机/仿真 benchmark JSON，配比器请求补充域级指标。')+'</span><a href="https://github.com/pm1255/pyramid-data/blob/main/docs/domain-ratio.md">'+t('Input contract ↗','输入契约 ↗')+'</a></div>'+
      '<div class="ratio-status ratio-demo"><b>'+t('Executable smoke example','可运行示例')+'</b><strong>'+t('Simulation is increased','仿真域提升')+'</strong><span>'+t('Illustrative robot/simulation metrics. These values validate the update path and are not measured robot results.','演示用真机/仿真指标，用于验证更新路径，不代表真实机器人测量结果。')+'</span><code>domain-ratio --rounds 5</code></div>'+
      '</div>'+ '<div class="ratio-table"><div class="ratio-row ratio-head"><span>'+t('Domain','域')+'</span><span>'+t('Gradient cosine','梯度余弦')+'</span><span>'+t('Base','基础')+'</span><span>'+t('Recommended','建议')+'</span><span>'+t('Action','动作')+'</span></div>'+rows.map(r=>'<div class="ratio-row"><b>'+r.name+'</b><span>'+r.cosine.toFixed(3)+'</span><span>'+Math.round(r.base*100)+'%</span><strong>'+Math.round(r.recommended*100)+'%</strong><em class="'+(r.action===t('increase','提升')?'up':'down')+'">'+r.action+'</em></div>').join('')+'</div>'+
      '<figure class="ratio-curve"><figcaption>'+t('Autoregressive allocation curve','自回归配比曲线')+' · '+t('step 0 → 5','第 0 → 5 轮')+'</figcaption><svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+t('Robot and simulation proportions over rounds','真机与仿真比例随轮次变化')+'"><path d="M'+L+' '+(H-B)+'H'+(W-R)+'" stroke="#d8dfe6"/><path d="M'+L+' '+T+'V'+(H-B)+'" stroke="#d8dfe6"/>'+[0,.25,.5,.75,1].map(v=>'<line x1="'+L+'" x2="'+(W-R)+'" y1="'+y(v)+'" y2="'+y(v)+'" stroke="#e8edf2"/><text x="'+(L-8)+'" y="'+(y(v)+4)+'" text-anchor="end">'+Math.round(v*100)+'%</text>').join('')+lines.map((line,j)=>'<polyline points="'+line+'" fill="none" stroke="'+(j?'#14766d':'#b64c1b')+'" stroke-width="3" stroke-linejoin="round"/>'+curve.map((p,i)=>'<circle cx="'+x(i)+'" cy="'+y(p[j])+'" r="3.5" fill="'+(j?'#14766d':'#b64c1b')+'"/>').join('')).join('')+curve.map((_,i)=>'<text x="'+x(i)+'" y="'+(H-10)+'" text-anchor="middle">'+i+'</text>').join('')+'</svg>'+ '<div class="ratio-legend"><span><i class="robot"></i>'+t('Robot','真机')+'</span><span><i class="sim"></i>'+t('Simulation','仿真')+'</span></div></figure>'+
      '<p class="ratio-note">'+t('The next round writes measured loss, simulation success and optimizer gradients back to the same JSON. If no eligible domain remains, the request returns to Layer 1.','下一轮把真实 loss、仿真成功率和优化器梯度写回同一份 JSON。如果没有合格域，需求返回第一层。')+'</p>';
  }

  const widgets={ 'system-map':system,'module-list':modules,'coord-figure':coordinates,'qa-plot':qa,'facet-figure':facets,'domain-ratio-figure':domainRatio };
  for(const [key,render] of Object.entries(widgets)){
    for(const root of document.querySelectorAll('.'+key)) if(!root.closest('article[hidden]')) render(root);
  }
})();
