// Recheck aggregate diagnostics with python -m scripts.export_feedback RUN --check.
// Values per primary skill: negative gradients, validation episodes, validation
// pairs, and validation MSE for the selected combined model (not all recipes).
(() => {
  'use strict';
  if (!window.publication || !window.STUDY) return;
  const feedback = {
    "放置": [3, 46, 965, 38.8651], "折叠": [1, 7, 329, 35.4269],
    "拿取": [0, 16, 308, 18.6542], "取出": [0, 12, 344, 29.9818],
    "打开": [0, 6, 193, 10.9457], "更换": [1, 5, 63, 46.4944],
    "推动": [0, 3, 75, 8.4978], "关闭": [0, 3, 79, 22.4076],
    "清理": [2, 9, 103, 72.1593], "卷起": [15, 2, 66, 124.7112],
    "擦洗": [0, 1, 24, 39.7433], "摆正": [0, 3, 55, 28.481],
    "放回": [0, 0, 0, null]
  };
  const {recipes,shares,test} = window.STUDY;
  const {zh} = window.publication;
  const t = (en,cn) => zh ? cn : en;
  const names = {放置:'Place',折叠:'Fold',拿取:'Pick up',取出:'Take out',打开:'Open',
    更换:'Replace',推动:'Push',关闭:'Close',清理:'Clear',卷起:'Roll up',擦洗:'Scrub',摆正:'Align',放回:'Put back'};
  const name = s => zh ? s : names[s];
  const base = recipes.find(r=>r.id==='baseline');
  const labels = {baseline:t('Uniform','均匀'),coverage:t('Coverage','覆盖'),gradient:t('Gradient','梯度'),combined:t('Combined','联合')};
  const rules = {
    baseline:t('Each of 20,103 adjacent window pairs is equally likely. Longer episodes supply more pairs.',
      '20,103 个相邻运动窗对等概率抽样。片段越长，通常能提供的窗对越多。'),
    coverage:t('Increase the sampling probability of rare primary skills and trajectory clusters.',
      '按主技能和轨迹簇在训练窗对中的占比，提高低频组合的抽样概率。'),
    gradient:t('Compare each episode gradient with the validation gradient after 40 warm-up steps. Prefer higher cosines.',
      '均匀预热 40 步，计算各片段与验证集梯度的余弦。越同向的片段获得越大的倍率。'),
    combined:t('Multiply coverage and gradient factors. Normalize and cap each pair at three times its uniform probability.',
      '将技能与轨迹簇的覆盖倍率乘以梯度倍率，再归一化。每个窗对的概率最多为均匀基线的三倍。')
  };
  const pct = x => (100*x).toFixed(2)+'%';
  const diff = x => (x>0?'+':x<0?'−':'')+Math.abs(x).toFixed(4);
  const files = 'https://github.com/pm1255/pyramid-data/blob/main/';

  function mount(root) {
    const get = cls => root.querySelector('.mx-'+cls);
    const all = sel => [...root.querySelectorAll(sel)];
    let recipe = recipes.find(r=>r.id==='combined');
    let selection = '卷起', step = 10, relative = true, expanded = false;
    const focus = new Set(['放置','折叠','取出','清理','卷起','摆正','放回']);
    root.innerHTML = `
      <div class="mx-pick" role="group" aria-label="${t('Sampling recipe','选择采样配方')}">
        ${recipes.map(r=>`<button type="button" data-recipe="${r.id}">${labels[r.id]}</button>`).join('')}
      </div>
      <div class="mx-rule" aria-live="polite"></div>
      <div class="mx-panes">
        <div>
          <div class="mx-title">${t('Probability by primary skill','按主技能汇总抽样概率')}</div>
          <div class="mx-head">
            <span>${t('Skill ↓','点选技能')}</span><span></span>
            <span>${t('Uniform','均匀')}</span><span class="mx-selected">${t('Selected','当前')}</span>
          </div>
          <div class="mx-skills" role="group" aria-label="${t('Inspect a skill','按技能查看梯度和验证数据')}"></div>
          <button type="button" class="mx-more"></button>
          <div class="mx-detail" aria-live="polite"></div>
        </div>
        <div>
          <div class="mx-title">${t('Validation MSE · cm²','验证均方误差 · cm²')}</div>
          <div class="mx-options">
            <span class="mx-uniform">${t('Uniform','均匀')}</span>
            <span class="mx-key"></span>
            <button type="button" class="mx-toggle"></button>
          </div>
          <div class="mx-line"></div>
          <div class="mx-position">
            <input type="range" min="0" max="10" step="1" value="10" aria-label="${t('Validation step','验证步数')}">
            <output></output>
          </div>
          <div class="mx-read" aria-live="polite"></div>
          <div class="mx-scores"></div>
        </div>
      </div>
      <div class="mx-action">
        <strong>${t('Next collection','下一轮采集')}</strong>
        <span>${t('Record roll-up and put-back trials on additional devices. The current validation and test sets contain only HiFi. Audit the 38 cross-split neighbour pairs before another evaluation.',
          '优先在其他设备上补采「卷起」与「放回」。验证和测试目前都只有 HiFi。下一次评估前还要核查 38 对跨分区的相似轨迹。')}</span>
      </div>
      <div class="mx-links">
        <a href="recipes.csv" download>${t('Measured curves CSV ↓','实测曲线 CSV ↓')}</a>
        <a href="${files}pyramid/analysis_proxy.py">${t('Sampler and predictor ↗','采样与试训代码 ↗')}</a>
        <a href="${files}scripts/export_feedback.py">${t('Audit skill results ↗','复核分技能结果 ↗')}</a>
      </div>`;

    function inspect() {
      const s = shares.find(s=>s.name===selection);
      const [negative,clips,pairs,mse]=feedback[selection];
      all('[data-skill]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.skill===s.name));
      const intro=t(`${negative} of ${s.episodes} training episodes have negative gradient cosines.`,
        `${s.episodes} 条训练记录中，${negative} 条与验证梯度的余弦为负。`);
      const valid=clips ? t(`Validation has ${pairs} pairs from ${clips} ${clips===1?'episode':'episodes'}.`,
        `验证集含 ${clips} 条记录、${pairs} 个窗对。`) : t('No validation examples.','验证集未覆盖该技能。');
      const loss=clips && recipe.id==='combined' ?
        t(`Combined validation MSE for this skill is ${mse.toFixed(2)} cm².`,
          `该技能的联合配方验证误差为 ${mse.toFixed(2)} cm²。`) : '';
      get('detail').innerHTML=`<strong>${name(s.name)} · ${pct(s[recipe.id])}</strong>　${intro} ${valid} ${loss}`;
    }

    function distribution(){
      const subset=expanded?shares:shares.filter(s=>focus.has(s.name));
      get('skills').innerHTML=subset.map(s=>{
        const value=s[recipe.id];
        return `<button type="button" data-skill="${s.name}">
          <span>${name(s.name)}</span>
          <span class="mx-bar" style="--orig:${250*s.baseline}%;--mass:${250*value}%" aria-hidden="true"></span>
          <span>${pct(s.baseline)}</span><span class="mx-selected">${pct(value)}</span>
        </button>`;
      }).join('');
      get('more').textContent=expanded?t('− Show seven skills','− 收起到七个技能'):t('+ Show all 13 skills','+ 展开全部 13 个技能');
      get('more').setAttribute('aria-expanded',expanded);
      inspect();
    }

    function read(){
      const value=recipe.curve[step], orig=base.curve[step];
      const mark=get('line').querySelector('.mx-mark');
      mark.setAttribute('transform','translate('+(38+32*step)+' 0)');
      const position=t('Step '+(20*step),'第 '+(20*step)+' 步');
      get('position').querySelector('output').textContent=position;
      get('position').querySelector('input').setAttribute('aria-valuetext',position);
      get('read').innerHTML=`${labels[recipe.id]} <b>${value.toFixed(4)}</b>　${t('Δ vs. uniform','与均匀之差')} <b>${diff(value-orig)}</b>`;
    }

    function plot(){
      // No held-out curve was measured. Only two final test losses are shown.
      const delta=recipe.curve.map((v,i)=>v-base.curve[i]);
      const series=relative?delta:recipe.curve;
      const ref=relative?base.curve.map(()=>0):base.curve;
      const min=relative ? -0.5 : 34, max=relative ? 0.25 : 42;
      const y=v=>12+(max-v)*130/(max-min);
      const ticks=relative?[.2,0,-.2,-.4]:[42,40,38,36,34];
      const points=vs=>vs.map((v,i)=>(38+32*i)+','+y(v)).join(' ');
      get('key').textContent=labels[recipe.id];
      get('toggle').textContent=relative?t('Show MSE','看绝对值'):t('Show difference','看差值');
      get('line').innerHTML=`<div>${relative ? t('Selected − uniform · lower is better','当前配方减均匀基线，越低越好') : t('Lower is better','误差越低越好')}</div>
        <svg viewBox="0 0 374 168" role="img" aria-label="${labels[recipe.id]} · ${t('Validation error by training step','各训练步的验证误差')}">
          ${ticks.map(v=>`<path d="M38 ${y(v)}h320" stroke="#dfe3e9"/><text x="31" y="${y(v)+4}" text-anchor="end">${v}</text>`).join('')}
          ${[0,2,4,6,8,10].map(i=>`<text x="${38+32*i}" y="162" text-anchor="middle">${20*i}</text>`).join('')}
          <polyline points="${points(ref)}" stroke="#b64c1b" stroke-width="2" stroke-dasharray="5 3" fill="none"/>
          <polyline points="${points(series)}" stroke="#164fc3" stroke-width="2" fill="none"/>
          ${series.map((v,i)=>`<circle cx="${38+32*i}" cy="${y(v)}" r="3" fill="#164fc3" stroke="#fff"/>`).join('')}
          <g class="mx-mark"><path d="M0 4V147" stroke="#182434" stroke-dasharray="2 3"/></g>
        </svg>`;
      read();
    }

    function update(){
      all('[data-recipe]').forEach(b=>b.setAttribute('aria-pressed',recipe.id===b.dataset.recipe));
      get('rule').textContent=rules[recipe.id];
      distribution();
      plot();
      const end=test[recipe.id];
      const text=end===undefined?t('Not evaluated','未评估'):end.toFixed(4);
      const note=recipe.id==='combined'?
        t(`Uniform scored ${test.baseline.toFixed(4)} cm² on test. The combined error was ${(end-test.baseline).toFixed(4)} cm² higher.`,
          `均匀基线的测试误差为 ${test.baseline.toFixed(4)} cm²。联合配方高出 ${(end-test.baseline).toFixed(4)} cm²。`):
        t('Only the validation winner and the uniform reference were tested on the held-out split.',
          '留出测试只评估验证集胜出的联合配方与均匀基线。');
      get('scores').innerHTML=`<div><span>${t('Five runs, mean ± SD','五次验证均值 ± 标准差')}</span><b>${recipe.mean.toFixed(3)} ± ${recipe.std.toFixed(3)}</b></div>
        <div><span>${t('Validation wins','验证集胜出次数')}</span><b>${recipe.wins} / 5</b></div>
        <div><span>${t('Test MSE · cm²','留出测试 · cm²')}</span><b>${text}</b></div>
        <div class="mx-note">${note}</div>`;
    }

    get('pick').onclick=e=>{
      const b=e.target.closest('[data-recipe]');
      if(!b) return;
      recipe=recipes.find(r=>r.id===b.dataset.recipe);
      if(recipe===base) relative=false;
      update();
    };
    get('skills').onclick=e=>{
      const b=e.target.closest('[data-skill]');
      if(b){selection=b.dataset.skill;inspect()}
    };
    get('more').onclick=()=>{
      expanded=!expanded;
      if(!expanded&&!focus.has(selection)) selection='卷起';
      distribution();
    };
    get('toggle').onclick=()=>{relative=!relative;plot()};
    const slider=get('position').querySelector('input');
    slider.oninput=()=>{step=Number(slider.value);read()};
    get('line').onclick=e=>{
      const svg=e.target.closest('svg');
      if(!svg)return;
      const x=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse()).x;
      step=Math.max(0,Math.min(10,Math.round((x-38)/32)));
      slider.value=step;
      read();
    };
    update();
  }
  document.querySelectorAll('.mix-figure').forEach(mount);
})();
