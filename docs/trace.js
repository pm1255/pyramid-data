// Rounded, de-identified statistics. Recheck with python -m scripts.export_trace RUN --check.
(() => {
  'use strict';
  const observations = {
    "groups": {"C02": 16, "C04": 4, "C08": 11, "C10": 43},
    "cases": [
      {"cluster": "C08", "labels": ["取出", "餐盒", "未知", "烹饪设备", "平移与转动", "双侧活动", "+X", "有开有合"], "seconds": 18.08, "metres": 3.04, "cmps": [[11.0, 13.1, 2.7, 2.4, 4.4, 12.1, 4.3, 0.7], [14.3, 16.9, 10.7, 5.6, 11.5, 18.0, 5.1, 1.6]], "windows": 30, "modes": [18, 13, 10], "cosine": 0.3402, "ppm": [49.7438, 46.2367, 46.0756, 43.2181]},
      {"cluster": "C08", "labels": ["取出", "餐盒", "未知", "烹饪设备", "平移与转动", "双侧活动", "-Z", "有开有合"], "seconds": 18.84, "metres": 3.38, "cmps": [[17.8, 13.2, 2.6, 1.9, 3.2, 10.6, 6.4, 1.9], [18.3, 21.5, 7.8, 5.1, 7.2, 16.3, 7.5, 2.3]], "windows": 23, "modes": [14, 9, 9], "cosine": 0.5612, "ppm": [49.7438, 46.2367, 60.7368, 56.9701]},
      {"cluster": "C04", "labels": ["取出", "牙刷", "未知", "未知", "双侧不同运动", "左侧为主", "-Y", "有开有合"], "seconds": 11.16, "metres": 1.81, "cmps": [[1.5, 2.7, 10.6, 17.0, 18.1, 8.5, 23.3, 2.5], [1.9, 1.9, 9.7, 16.1, 5.2, 3.2, 5.4, 1.6]], "windows": 15, "modes": [6, 6, 6], "cosine": 0.2535, "ppm": [49.7438, 56.4444, 41.3468, 47.3446]}
    ]
  };
  const root = document.getElementById('trace');
  const vocabulary = {
    取出:'Take out', 餐盒:'Food container', 未知:'Unknown', 烹饪设备:'Cooking appliance',
    平移与转动:'Translation + rotation', 双侧活动:'Both active', 有开有合:'Open + close',
    牙刷:'Toothbrush', 双侧不同运动:'Different motions', 左侧为主:'Left active'
  };
  let zh = false, other = 1, recipe = 3;
  const tr = (en, cn) => zh ? cn : en;
  const term = key => zh ? key : vocabulary[key] || key;
  const variants = () => [
    tr('Uniform','均匀'), tr('Coverage','覆盖'), tr('Gradient','梯度'), tr('Combined','联合')
  ];

  function switches(key, texts, selected, label) {
    const buttons = texts.map((t,i) => `<button type="button" data-${key}="${i}"
      aria-pressed="${i === selected}" aria-controls="traceResult">${t}</button>`).join('');
    return `<div role="group" aria-label="${label}" class="miniSwitch">${buttons}</div>`;
  }

  function speeds({cmps, seconds, metres}) {
    const units = tr('cm/s','厘米/秒');
    const desc = cmps.map((bins,side) =>
      [tr('Left','左手'),tr('Right','右手')][side] + ' ' + bins.join(', ') + ' ' + units
    ).join(' · ');
    const bars = cmps.map((bins,side) => bins.map((speed,i) =>
      `<rect x="${i*34+side*12+6}" y="${75-speed*3}" width="10" height="${speed*3}" rx="1.5"
        fill="${side ? '#d37239' : '#087769'}"><title>${side ? tr('Right','右手') : tr('Left','左手')} · ${speed} ${units}</title></rect>`
    ).join('')).join('');
    return `<svg viewBox="0 0 272 77" role="img" aria-label="${desc}">
      <path d="M0 0.5h272M0 38h272M0 75h272" stroke="#d6e2dd" fill="none"/>${bars}
      </svg><span class="traceMeasures">${seconds.toFixed(2)} s · ${metres.toFixed(2)} m</span>`;
  }

  function compare() {
    const pair = [observations.cases[0], observations.cases[other]];
    const fields = [
      tr('Skill','技能'), tr('First object','首个物体'), tr('Scene','场景'), tr('Context','环境线索'),
      tr('Motion','运动形式'), tr('Hand activity','双手活动'), tr('Main axis','主轴方向'), tr('Gripper','夹爪变化')
    ];
    const row = (heading, field, style='') => `<tr class="${style}"><th scope="row">${heading}</th>${
      pair.map(rec => `<td>${field(rec)}</td>`).join('')
    }</tr>`;
    const labels = fields.map((label,i) => row(label, rec => {
      const count = rec.modes[i-4];
      const badge = count ? ` <small>${count}/${rec.windows}</small>` : '';
      return term(rec.labels[i]) + badge;
    }, pair[0].labels[i] !== pair[1].labels[i] ? 'traceDiff' : '')).join('');
    const note = other === 1
      ? tr('A and B share a cluster. In A, +X leads −Z by just one window (10 to 9). In B, both-active and right-active windows tie at nine each. The first mode wins a tie.',
           'A、B 同属 C08。A 的 +X 只比 −Z 多一窗（10 比 9）。B 的双侧活动和右侧为主各有 9 窗，并列时取先出现的类别。')
      : tr('C has 6 left-active windows out of 15. Different motions and translation with rotation tie at 6 each. The first mode wins the tie. The cluster uses continuous measurements from both hands.',
           'C 的 15 个窗中有 6 个以左侧活动为主。双侧不同运动、平移与转动各占 6 窗，并列时取先出现的类别。聚类使用双手的连续测量。');
    const explanation = [
      tr('All 20,103 training pairs have equal probability.', '20,103 个训练窗对等概率采样。'),
      other === 1
        ? tr('A and B have the same primary skill and cluster, giving them equal coverage weights.', '主技能和轨迹簇相同，A 和 B 的单窗对覆盖权重相同。')
        : tr('C04 supplies 1,290 training pairs, fewer than the 2,865 from C08. This raises C’s coverage weight.', 'C04 提供 1,290 个训练窗对，少于 C08 的 2,865 个，因此 C 获得更高的覆盖权重。'),
      tr('Larger cosine with the validation gradient increases the relative weight after normalization.', '与验证梯度的余弦越大，归一化后的相对权重越高。'),
      other === 1
        ? tr('Coverage is equal. B gets more weight per pair because its gradient aligns more closely with validation.', '覆盖权重相同。B 的梯度更接近验证梯度，因此分到更高的单窗对权重。')
        : tr('C’s cluster contributes fewer pairs. Its coverage boost outweighs its lower gradient cosine relative to A.', 'C 所在簇贡献的窗对更少。相比 A，C 的覆盖权重增幅抵消了梯度余弦较低的影响。')
    ][recipe];
    const titles = [tr('A · Food container','A · 餐盒'), other === 1 ?
      tr('B · Food container','B · 餐盒') : tr('C · Toothbrush','C · 牙刷')];
    document.getElementById('traceResult').innerHTML = `
      <table aria-label="${tr('Measured training episodes','训练片段实测对比')}">
        <thead><tr><th scope="col">HiFi-UMI-2K</th>${titles.map(t=>`<th scope="col">${t}</th>`).join('')}</tr></thead>
        <tbody>
          ${row(`<span class="traceKey">${tr('Speed','速度')}<small>0–25 cm/s</small>
                 <span>${tr('Left','左手')}</span><span>${tr('Right','右手')}</span></span>`, speeds,'traceSpeed')}
          ${labels}
          ${row(tr('Cluster','轨迹簇'), rec=>rec.cluster, 'traceGroup')}
          ${row(tr('Window pairs','相邻窗对'), rec=>rec.windows-1)}
          ${row(tr('Gradient cosine','梯度余弦'),rec=>'+'+rec.cosine.toFixed(3))}
          ${row(variants()[recipe]+' · '+tr('per pair','单窗对'), rec=>
            `<strong>${(rec.ppm[recipe]/rec.ppm[0]).toFixed(3)}×</strong>
             <small>${(rec.ppm[recipe]/10000).toFixed(6)}%</small>`,'traceWeight')}
        </tbody>
      </table>
      <div class="explain">${note} <b>${explanation}</b></div>`;
  }

  window.localizeTrace = isChinese => {
    zh = isChinese;
    root.innerHTML = `
      <div class="kicker">${tr('05 / Split and cluster','05 / 划分与轨迹聚类')}</div>
      <h2>${tr('One skill, four motion clusters','同样是“取出”，动作有何不同？')}</h2>
      <p class="lead">${tr('We split 1,130 UMI episodes by source recording into 904 training, 113 validation and 113 test episodes. We fit 12 clusters using training motion alone. The 74 training episodes tagged “take out” span four clusters.',
      '按源记录划分 1,130 条 UMI 片段，训练集 904 条，验证和测试集各 113 条。只用训练集的运动特征拟合 12 个簇。训练集中主技能为“取出”的 74 条片段分布在 4 个簇中。')}</p>
      <div class="traceGroups">${Object.entries(observations.groups).map(([k,v])=>
        `<div><b>${k}</b><span>${v}${tr(' episodes',' 条')}</span><i style="width:${100*v/74}%"></i></div>`).join('')}</div>
      <div class="paperBox">
        <div class="traceControls">
          ${switches('pair',[tr('A/B · Same object','A/B · 相同物体'),tr('A/C · Different objects','A/C · 不同物体')],other-1,tr('Choose two episodes','选择对照片段'))}
          ${switches('weight',variants(),recipe,tr('Sampling recipe','采样配方'))}
        </div>
        <div id="traceResult" aria-live="polite"></div>
      </div>
      <p class="caption">${tr('Each chart shows mean hand speeds in eight equal time bins, elapsed time and total path of both hands. Fractions count windows with the displayed label. Gradient cosine compares each episode to validation. Pair weights show the multiplier over uniform and the probability of a single pair, using seed 42.',
      '按时长均分八段绘制双手平均速度，图下给出时长和双手总路程。分数表示命中该标签的窗口数占比。梯度余弦以验证集为参照。单窗对一行给出相对均匀采样的倍率和实际抽样概率，随机种子为 42。')}
      <a href="https://github.com/pm1255/pyramid-data/blob/main/pyramid/analysis_trajectory.py">${tr('Clustering','聚类源码')} ↗</a> ·
      <a href="https://github.com/pm1255/pyramid-data/blob/main/scripts/export_trace.py">${tr('Case selection','样例筛选')} ↗</a></p>`;
    root.onclick = event => {
      const btn = event.target.closest('button');
      if (!btn) return;
      if (btn.hasAttribute('data-pair')) other = 1 + Number(btn.dataset.pair);
      else recipe = Number(btn.dataset.weight);
      for (const el of btn.parentNode.children) el.setAttribute('aria-pressed',String(el === btn));
      compare();
    };
    compare();
  };
})();
