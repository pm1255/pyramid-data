// Numeric snapshot only. Verify with python -m scripts.export_corpus <merged run> --check.
(() => {
  'use strict';
  const snapshot = {
    "hifi": {"frames":479707,"passed":1127,"review":0,"failed":0,"n":453,"hz":25,"bins":[0.185,0.184,0.261,0.22,0.187,0.185,0.139,0.06,0.129,0.081,0.136,0.131,0.224,0.282,0.186,0.149,0.083,0.024,0.037,0.04]},
    "hy": {"frames":2530,"passed":3,"review":0,"failed":0,"n":558,"hz":30,"bins":[0.173,0.259,0.284,0.189,0.295,0.123,0.14,0.147,0.115,0.167,0.177,0.165,0.116,0.05,0.054,0.065,0.075,0.078,0.108,0.078]},
    "fast": {"frames":2219,"passed":0,"review":6,"failed":0,"n":412,"hz":20,"bins":[0.047,0.251,0.187,0.356,0.215,0.205,0.485,0.342,0.407,0.393,0.134,0.468,0.625,0.172,0.288,0.419,0.369,0.306,0.313,0.253]},
    "ego": {"frames":681,"passed":2,"review":0,"failed":0,"n":353,"hz":30,"bins":[0.028,0.056,0.056,0.111,0.111,0.111,0.111,0.223,0.223,0.223,0.223,0.223,0.223,0.445,0.445,0.445,0.445,0.445,0.445,0.445]},
    "sim": {"frames":400,"passed":0,"review":1,"failed":0,"n":400,"hz":50,"bins":[0,0,2,20,20,20,20,20,20,2,0,1,20,20,8,0,5,0,0,0]},
    "robot": {"frames":1194,"passed":0,"review":2,"failed":0,"n":597,"hz":15,"bins":[8,0,0,0,7,1,11,4,0,0,9,24,5,1,9,14,23,28,29,30]}
  };
  window.QUALITY_PLOT = snapshot;
  if (window.publication) return;
  const repo = 'https://github.com/pm1255/pyramid-data/blob/main/';
  const hf = 'https://huggingface.co/datasets/';
  const $ = id => document.getElementById(id);
  const fmt = n => n.toLocaleString('en-US');
  const requested = new URLSearchParams(location.search).get('sample');
  let zh = false, active = Object.hasOwn(snapshot, requested) ? requested : 'sim';
  const t = (en, cn) => zh ? cn : en;

  function sources() {
    return {
      hifi: ['UMI', 'HiFi-UMI-2K', 'simple-world-lab/HiFi-UMI-2K',
        t('Bimanual trajectories · 5 videos linked later', '双手轨迹 · 后续关联 5 条视频'), 'HiFi'],
      hy: ['UMI', 'Hy-Embodied-0.5-VLA-Data', 'tencent/Hy-Embodied-0.5-VLA-Data',
        t('Bimanual trajectories · registered axes', '双手轨迹 · 工具轴已登记'), 'Hy-UMI'],
      fast: ['UMI', 'FastUMI-100K', 'IPEC-COMMUNITY/FastUMI_100k_lerobot',
        t('Single and bimanual trajectories', '单手与双手轨迹'), 'FastUMI'],
      ego: [t('Ego', '第一视角'), 'EgoTouch', 'easyminnn/egotouch-lerobot',
        t('Chest camera · task text', '胸前相机视频 · 任务文本'), 'EgoTouch'],
      sim: [t('Simulation', '仿真'), 'ALOHA Sim Transfer Cube', 'lerobot/aloha_sim_transfer_cube_human',
        t('Joints · grippers · video', '关节 · 夹爪 · 视频'), 'ALOHA'],
      robot: [t('Robot', '真机'), 'real_so101_record_v1', 'yangxinye/real_so101_record_v1',
        t('SO-101 joints · gripper', 'SO-101 关节 · 夹爪'), 'SO-101']
    };
  }

  const total = q => q.passed + q.review + q.failed;
  const sum = key => Object.values(snapshot).reduce((s,q) => s + q[key], 0);
  function counts(q) {
    return `<td>${fmt(total(q))}</td><td>${fmt(q.frames)}</td>
      <td class="qaPass">${fmt(q.passed)}</td><td class="${q.review ? 'qaHeld' : ''}">${q.review}</td>`;
  }

  function table() {
    const totals = Object.fromEntries(['passed','review','failed','frames'].map(k => [k, sum(k)]));
    $('datasets').innerHTML = `
      <div class="kicker">00 / ${t('Datasets','数据集')}</div>
      <h2 id="datasetTitle">${t('Four types of data from six sources', '四类数据，六个来源')}</h2>
      <p class="lead">${t(
        'We merged overlapping HiFi inputs and removed three duplicates. The table shows what we actually processed. Select a source name to open its dataset or choose “Example” to inspect its quality checks.',
        '合并两批 HiFi 输入时去掉了 3 条重复片段。下表列出本次实际处理的数据。点击名称打开数据集，点击“实例”查看该来源的质检结果。')}</p>
      <span class="qaScrollHint">${t('Scroll sideways for the counts and examples →','横向滑动查看各类计数和质检实例 →')}</span>
      <div class="overflow" tabindex="0" role="region" aria-labelledby="datasetTitle">
        <table class="qaTable" aria-labelledby="datasetTitle">
          <thead><tr>${[t('Type','类别'), t('Dataset','数据集'), t('Input used','本次输入'), t('Episodes','片段'), t('Frames','帧数'), t('Passed','通过'), t('Review','待复核'),t('QA','质检')].map(h => `<th scope="col">${h}</th>`).join('')}</tr></thead>
          <tbody>${Object.entries(sources()).map(([key, [type,name,url,input]]) => `
            <tr><td>${type}</td><th scope="row"><a href="${hf + url}">${name} ↗</a></th><td>${input}</td>
            ${counts(snapshot[key])}
            <td><a data-sample="${key}" href="#quality" aria-label="${name} · ${t('QA example','质检实例')}">${t('Example','实例')} ↓</a></td></tr>`
          ).join('')}</tbody>
          <tfoot><tr><th colspan="3" scope="row">${t('Total after deduplication','去重后合计')}</th>${counts(totals)}<td></td></tr></tfoot>
        </table>
      </div>
      <p class="caption">${t(
        'These are sample counts. Hy and FastUMI came from intermediate exports. The separate Humanola replay experiment is excluded.',
        '数量仅代表本次样本。Hy 和 FastUMI 采用中间导出数据，Humanola 的本体转换实验单独统计。')}
        <a href="${repo}guides/data-sources.md">${t('Sources and credits','来源与致谢')} ↗</a></p>`;
    $('datasets').querySelectorAll('[data-sample]').forEach(link => {
      link.onclick = () => show(link.dataset.sample);
    });
  }

  function diagnostic(key) {
    const speed = t('Peak tool speed', '末端速度峰值');
    const speedRule = t('Review above 4 m/s', '超过 4 m/s 复核');
    const peak = Math.max(...snapshot[key].bins);
    const cases = {
      hifi: [speed, 'm/s', speedRule,
        t('A reversible coordinate change','坐标变换可逆'),
        t('All 453 states are valid. The largest position error after a round trip was 0.037 µm, below the 10 µm limit. The action agreed with the next pose across all 452 pairs.',
          '453 帧状态全部有效。坐标变换往返后，位置最大误差为 0.037 微米，低于 10 微米的阈值。452 对相邻帧的动作均与后继位姿一致。')],
      hy: [speed, 'm/s', speedRule,
        t('Both hands share the same origin','双手共用同一原点'),
        t('The tool axes are known. Both hands use the first valid right-hand pose as their reference. Across 558 frames, the largest rotation error after a round trip was 0.0000045°, below the 0.001° limit.',
          '工具轴定义已确认，双手以首个有效右手位姿为参考。558 帧中，姿态往返的最大角误差为 0.0000045°，低于 0.001° 的阈值。')],
      fast: [speed, 'm/s', speedRule,
        t('The tool axes are unverified','缺少工具轴依据'),
        t('All 411 neighboring pose pairs passed the action check. The two hands lack a verified common origin and axis mapping. We retain the original coordinates and hold the episode out of training.',
          '411 对相邻位姿通过动作检查。两只手的共同原点和工具轴映射仍缺少依据，保留原坐标，暂不纳入训练。')],
      ego: [t('Peak video clock drift', '视频时间偏差峰值'), 'µs',
        t('Review above ½ frame · fail above 1 frame','超过半帧复核，超过一帧失败'),
        t('353 video frames match the timeline','353 帧视频与时间轴匹配'),
        t('At 30 Hz, half a frame is 16.67 ms. All frames decoded. No dark frames were detected and the longest near-static run lasted one transition. This clip can support visual annotation.',
          '30 Hz 下半帧约为 16.67 毫秒。所有帧解码成功，未检测到黑屏，画面近似静止最长仅持续一个帧间隔。可进入视觉标注。')],
      sim: [t('Out-of-range frames', '夹爪越界帧数'), t('frames','帧'),
        t('Any out-of-range frame triggers review','任一帧越界即复核'),
        t('178 of 400 frames exceed the limits','400 帧中有 178 帧越界'),
        t('We checked gripper states and targets against [0, 1] with a tolerance of 0.00001. A frame counts once even when multiple readings exceed the limits. We kept all values and withheld the episode.',
          '按声明范围 [0, 1] 检查夹爪状态和目标，容差为 0.00001。同一帧多项越界只计一次。保留原始值，整条片段暂不纳入训练。')],
      robot: [t('Unchanged command transitions', '关节指令未变的帧间隔数'), t('intervals','次'),
        t('Review ≥ 1 s of consecutive holds','连续不变至少 1 秒即复核'),
        t('The longest hold lasted 2.73 s','最长连续 2.73 秒指令未变'),
        t('The plot counts all unchanged steps per bin. The decision uses the longest continuous run across bins. Three position jumps and unconfirmed source units also require review.',
          '柱高统计每段中指令未变的次数。判定依据是跨区间计算的最长连续时长。另有 3 处关节位置突变，源数据单位也有待确认。')]
    };
    const [label,unit,rule,title,detail] = cases[key];
    return {label, unit, rule, title, detail, peak};
  }

  function show(key) {
    active = key;
    const q = snapshot[key], d = diagnostic(key);
    const isFrames = key === 'ego' || key === 'sim';
    const length = q.n - (isFrames ? 0 : 1);
    const scale = key === 'robot' || key === 'sim' ? Math.ceil(length / 20) : Math.ceil(d.peak * 10) / 10;
    const [type, name] = sources()[key];
    const edge = i => Math.floor(length * i / 20);
    function value(i) {
      const from = edge(i), to = edge(i + 1) - (isFrames ? 1 : 0);
      return `${t('Frames','帧')} ${from}–${to}  ·  ${q.bins[i]} ${d.unit}`;
    }
    $('qaSources').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.case === key)));
    $('qaCase').innerHTML = `
      <div class="qaChart">
        <div class="qaMeta">${name} · ${q.n} ${t('frames','帧')} · ${q.hz} Hz</div>
        <h3>${d.label} <small>/ ${d.unit}</small></h3>
        <div class="qaPlot">
          <div class="qaTicks"><span>${scale}</span><span>${+(scale / 2).toFixed(2)}</span><span>0</span></div>
          <div class="qaBins ${key === 'sim' || key === 'robot' ? 'qaWarn' : ''}" role="group" aria-label="${d.label}">
            ${q.bins.map((v,i) => `<button aria-pressed="false" aria-label="${value(i)}" tabindex="-1">
              <span style="height:${100 * v / scale}%"></span></button>`).join('')}
          </div>
        </div>
        <div class="qaAxis"><span>0 s</span><span>${t('Episode time','片段时间')}</span><span>${(q.n/q.hz).toFixed(2)} s</span></div>
        <output id="qaReading"></output>
      </div>
      <div class="qaCaseText">
        <div class="qaStatus ${q.review ? 'qaHeld' : 'qaPass'}">${type} · ${q.review ? t('Held for review','待复核') : t('Passed','通过')}</div>
        <h3>${d.title}</h3><p>${d.detail}</p>
        <div class="qaRule">${d.rule}</div>
      </div>`;
    const bars = [...$('qaCase').querySelectorAll('.qaBins button')];
    function select(i) {
      bars.forEach((bar,j) => {
        bar.setAttribute('aria-pressed', String(i === j));
        bar.tabIndex = i === j ? 0 : -1;
      });
      $('qaReading').textContent = value(i);
    }
    bars.forEach((b,i) => {
      b.onclick = b.onfocus = () => select(i);
      b.onkeydown = e => {
        const next = {ArrowLeft:i-1, ArrowRight:i+1, Home:0, End:bars.length-1}[e.key];
        if (next === undefined) return;
        e.preventDefault();
        bars[Math.min(bars.length-1,Math.max(0,next))].focus();
      };
    });
    select(q.bins.indexOf(d.peak));
  }

  window.localizeCorpus = isChinese => {
    zh = isChinese;
    table();
    $('quality').innerHTML = `
      <div class="kicker">02 / ${t('Source-specific quality checks','分型质检')}</div>
      <h2>${t('Why did nine episodes need review?', '为什么有 9 条片段需要复核？')}</h2>
      <p class="lead">${t(
        '1,132 episodes passed, 9 need review and none failed. Six FastUMI episodes lack calibration evidence. The simulator recorded out-of-range values, and two robot recordings lack verified joint units.',
        '1,132 条通过，9 条待复核，0 条失败。6 条 FastUMI 缺少坐标标定依据，1 条仿真记录的夹爪值越界，2 条真机记录的关节单位有待确认。')}</p>
      <div class="paperBox">
        <div id="qaSources" class="switches" role="group" aria-label="${t('Quality examples','质检实例')}">
          ${Object.entries(sources()).map(([key,s]) => `<button data-case="${key}" aria-controls="qaCase">${s[4]}</button>`).join('')}
        </div>
        <div id="qaCase" aria-live="polite"></div>
      </div>
      <p class="caption">${t(
        'Each example uses the first episode of that source in the merged manifest. Select one of the 20 bars for its frame range and measurement. The checks apply to the full recording.',
        '每个实例取该来源在合并清单中的第一条记录。点选 20 个区间中的任一柱，查看帧范围和实测值。质检按完整记录判定。')}
        <a href="${repo}pyramid/checks.py">${t('Rules','质检规则')} ↗</a>
        <a href="${repo}scripts/export_corpus.py">${t('Chart data code','图表统计代码')} ↗</a></p>`;
    $('qaSources').querySelectorAll('button').forEach(b => {
      b.onclick = () => show(b.dataset.case);
    });
    show(active);
  };
})();
