// Two independently scaled projections from scripts/export_embodiment.py.
(() => {
  'use strict';
  const root = document.getElementById('embodiment');
  const data = window.EMBODIMENT;
  if (!root || !data) {
    window.localizeEmbodiment = () => {};
    return;
  }
  const {frames, alerts, fps} = data;
  const last = frames.length - 1;
  const worst = frames.map(f => Math.max(f[0], f[1]));
  const peak = worst.indexOf(Math.max(...worst));
  const $ = id => root.querySelector('#eb-' + id);
  const colors = ['#06776b', '#bc5726'];
  const code = 'https://github.com/pm1255/pyramid-data/blob/main/';
  const upstream = '244a4ee02f02b2e93e94a81f27963597e0815ce6';
  let frame = peak, playing = false, handle, chinese = false;
  const tr = (en, zh) => chinese ? zh : en;

  // First two numbers are errors in mm, then 12 points per hand and 10 per arm.
  const at = (frame, offset, j) => frames[frame].slice(offset + j*2, offset + j*2 + 2);
  const midpoint = (p, q) => [(p[0]+q[0])/2, (p[1]+q[1])/2];
  const poly = (pts, color, width) =>
    `<polyline points="${pts.join(' ')}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>`;
  const dot = ([x,y], r, color, line='none', width=0) =>
    `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}" stroke="${line}" stroke-width="${width}"/>`;

  function pose(side, robot) {
    const offset = robot ? 50 + side*20 : 2 + side*24;
    const p = Array.from({length:robot ? 10 : 12}, (_,i) => at(frame, offset, i));
    const col = colors[side], fill = side ? '#ffead7' : '#c6e8de';
    const tip = i => robot ? at(i, offset, 9) : midpoint(at(i,offset,3), at(i,offset,7));
    const trail = Array.from({length:Math.min(36, frame) + 1}, (_,j) => tip(frame-j));
    let result = `<g opacity=".5">${poly(trail, col, .95)}</g>`;
    if (robot) {
      const arm = p.slice(0, 7);
      result += `<ellipse cx="${p[0][0]}" cy="${p[0][1]}" rx="8" ry="2.8" fill="${col}" opacity=".25"/>`;
      result += poly(arm, col, 5.6) + poly(arm, '#fff', 3.8);
      result += [0,1,2,4,5,6].map(j => dot(p[j],j===0 ? 4.4 : 3.1,fill,col,.85) + dot(p[j],1.25,col)).join('');
      for (const finger of [7,8]) {
        // Project an equal extension along the tool axis for both fingertips.
        const center = midpoint(p[7],p[8]);
        const end = p[finger].map((v,i) => v + p[9][i] - center[i]);
        result += poly([p[6],p[finger],end],col,1.45);
      }
    } else {
      result += `<polygon points="${[p[0],p[1],p[4],p[8]].join(' ')}" fill="${fill}" stroke="${col}" stroke-width=".8"/>`;
      for (const start of [1,4,8]) {
        const ray = [p[0],...p.slice(start,start+(start===1 ? 3 : 4))];
        result += poly(ray,col,1.3) + ray.slice(1).map(pt => dot(pt,1.25,'white',col,.7)).join('');
      }
      result += dot(p[0],2.3,col) + `<g stroke-dasharray="1.5 1.5">${poly([p[3],p[7]],col,.9)}</g>`;
    }
    return result + dot(tip(frame),2.05,'#132e35','white',.7);
  }

  function chart() {
    const x = i => 100*i/last, y = v => 16-v;
    const curve = side => `<polyline points="${frames.map((f,i)=>x(i)+','+y(f[side])).join(' ')}"
      stroke="${colors[side]}" stroke-width="1.75" fill="none" vector-effect="non-scaling-stroke"/>`;
    const bands = alerts.map(i => `<rect x="${x(i-.5)}" width="${100/last+.02}" height="16" fill="#ffe9d7"/>`);
    return `<div class="eb-plot">
      <svg viewBox="0 0 100 16" preserveAspectRatio="none" aria-hidden="true">
        ${bands.join('')}
        <path d="M0 6H100" stroke="#995027" stroke-width="1" stroke-dasharray="5 4" vector-effect="non-scaling-stroke"/>
        ${curve(0)}${curve(1)}
      </svg>
      <span class="eb-axis">10 mm</span><i id="eb-pin"></i></div>`;
  }

  function draw() {
    const f = frames[frame];
    $('hands').innerHTML = pose(0,false) + pose(1,false);
    $('panda').innerHTML = pose(0,true) + pose(1,true);
    $('pin').style.left = (frame/last*100)+'%';
    $('clock').textContent = 'F'+frame+' · '+(frame/fps).toFixed(2)+' s';
    $('seek').value = frame;
    $('seek').setAttribute('aria-valuetext', $('clock').textContent);
    $('left').textContent = tr('Left ','左臂 ') + f[0].toFixed(2) + ' mm';
    $('right').textContent = tr('Right ','右臂 ') + f[1].toFixed(2) + ' mm';
    $('reading').classList.toggle('eb-alert',alerts.includes(frame));
    $('reading').textContent = alerts.includes(frame) ? tr('Above 10 mm','超过 10 mm') : tr('Within 10 mm','未超过 10 mm');
  }

  function setPlayback(on) {
    playing = on;
    if (handle !== undefined) cancelAnimationFrame(handle);
    handle = undefined;
    const label = on ? tr('Pause','暂停') : tr('Play','播放');
    $('toggle').setAttribute('aria-label',label);
    $('toggle').title = label;
    $('toggle').innerHTML = `<svg viewBox="0 0 20 20" aria-hidden="true"><path d="${on?'M4 3h4v14H4zM12 3h4v14h-4z':'M5 2l13 8-13 8z'}"/></svg>`;
    if (!on) return;
    if (frame === last) frame = 0;
    let start;
    const first = frame;
    const tick = now => {
      if (!playing) return;
      if (start === undefined) start = now;
      frame = Math.min(last,first + Math.floor((now-start)*fps/1000));
      draw();
      if (frame === last) setPlayback(false);
      else handle = requestAnimationFrame(tick);
    };
    handle = requestAnimationFrame(tick);
  }

  function seek(i) {
    setPlayback(false);
    frame = Math.max(0,Math.min(last,Math.round(i)));
    draw();
  }

  function commands() {
    return `git clone https://github.com/www-Ye/ego2robot_blog.git third_party/ego2robot_blog
git -C third_party/ego2robot_blog checkout --detach ${upstream}
for env in hands vision e2r
do
  uv venv --python 3.12 .venv-$env
  uv pip install --python .venv-$env/bin/python -r requirements-$env.lock
done
.venv/bin/python scripts/fetch_e2r_hands.py
.venv/bin/python -m scripts.run_rgb_robot --movie evidence/hands/demo.mp4 \\
  --output rgb-run --work rgb-work
PYTHONPATH=third_party/ego2robot_blog .venv-e2r/bin/python \\
  -m scripts.export_embodiment rgb-run rgb-work/hands.npz sample.js`;
  }

  window.localizeEmbodiment = zh => {
    chinese = zh;
    const expanded = $('how')?.open;
    const link = (file,name) => `<a href="${code + file}">${name} ↗</a>`;
    const range = 'F' + alerts[0] + '–' + alerts[alerts.length-1];
    const panel = (id, title, text) => `<div class="eb-panel">
      <h3>${title}</h3><small>${text}</small>
      <svg id="eb-${id}" viewBox="0 0 160 92" role="img" aria-label="${title}"></svg></div>`;
    root.innerHTML = `
      <div class="kicker">${tr('Separate experiment / Embodiment transfer','独立实验 / 本体转换')} · Ego2Robot</div>
      <h2>${tr('From a first-person video to two Panda arms','从第一视角视频到双臂 Panda')}</h2>
      <p class="lead">${tr('We used only RGB from a Humanola carrot-slicing clip. The pipeline estimates hand poses, maps each pinch to a gripper target, then solves inverse kinematics and renders two simulated arms. Scrub the two projections together to inspect the motion.',
      '我们从 Humanola 切胡萝卜片段的单目 RGB 画面估计手部姿态，把两手的捏合动作映射为夹爪目标，再求解逆运动学并渲染双臂。拖动时间轴可以对照同一帧的人手与仿真机械臂。')}</p>
      <div class="paperBox">
        <div class="eb-top"><b>Humanola · #004</b><span class="fixed">250 ${tr('frames','帧')} · 30 fps · 8.33 s</span>
          <span class="eb-isolated">${tr('Isolated · training weight 0','独立隔离 · 训练权重 0')}</span></div>
        <div class="eb-pair">
          ${panel('hands',tr('01 · Estimated hand motion','01 · 人手运动估计'),tr('RGB projection · simplified fingers','画面投影 · 简化手指'))}
          ${panel('panda',tr('02 · Simulated Panda arms','02 · 双臂仿真回放'),tr('Joint replay · oblique projection','关节回放 · 斜视投影'))}
        </div>
        <div class="eb-body">
          <div class="eb-row"><h3>${tr('End-effector tracking error','末端跟踪误差')}</h3>
          <span id="eb-reading"></span>
          <div class="row legends"><span id="eb-left"></span><span id="eb-right" class="orange"></span></div></div>
          ${chart()}
          <div class="player">
            <button id="eb-toggle" type="button"></button>
            <input type="range" id="eb-seek" min="0" max="${last}" step="1" aria-label="${tr('Replay frame','回放帧号')}">
            <output id="eb-clock" for="eb-seek" aria-live="off"></output>
          </div>
          <div class="eb-row eb-jumps">
            <span>P95 <b>${data.p95.toFixed(2)} mm</b></span>
            <button id="eb-start">${tr('Start','起点')} · F0</button>
            <button id="eb-alerts">${tr('Review','告警')} · ${range}</button>
            <button id="eb-peak">${tr('Peak','峰值')} · F${peak} · ${worst[peak].toFixed(2)} mm</button>
          </div>
        </div>
        <div class="explain">${tr('The chart compares each simulated end effector with its inferred 3D target. The larger error exceeded our 10 mm review line on nine frames. All 250 states and 249 transitions passed the simulation checks, which allow up to 50 mm of position error.',
        '曲线衡量仿真末端与推断出的三维目标之间的距离。按每帧较大值统计，有 9 帧超过 10 mm 提醒线。仿真检查允许的位置误差上限为 50 mm，250 个状态和 249 对连续动作均通过检查。')}</div>
      </div>
      <p class="caption"><b>${tr('Reading the replay','回放说明')}</b>${tr('Black dots mark pinch centres and simulated tool centres. Both diagrams use quantized measurements from one run at different scales. Camera geometry is estimated. These checks cannot establish object contact, task success or safe hardware execution.',
      '黑点标出捏合中心和仿真末端。两图按不同尺度绘制同一次运行的降精度投影。相机参数来自估计，尚无法验证物体接触、任务成功或真机执行安全。')}</p>
      <p class="caption"><b>${tr('Rejected example','拒绝样例')}</b>${tr('In a 116-frame excerpt of EgoTouch #905, the detector never found both hands together. The pipeline stopped before motion generation and rendering.',
        '从 EgoTouch #905 截取的 116 帧中，没有一帧同时检出双手。流程提前终止，未生成动作或机器人视频。')}</p>
      <div class="eb-row eb-links">${link('scripts/run_rgb_robot.py',tr('Run pipeline','运行入口'))}
        ${link('pyramid/e2r_motion.py',tr('Retarget','本体映射'))}
        ${link('scripts/e2r_rgb_render.py',tr('Render & check','渲染与质检'))}
        ${link('scripts/export_embodiment.py',tr('Project traces','投影导出'))}</div>
      <details class="pairs" id="eb-how">
        <summary>${tr('Reproduce the RGB experiment','复现 RGB 本体转换')}<small>Python 3.12 · MuJoCo · ffmpeg</small></summary>
        <div class="pairBody">
          <p>${tr('Run at the repository root after the','先按')} <a href="${code}guides/quickstart.md">${tr('base setup','基础环境说明')}</a>${tr('. Install Git, uv and ffmpeg. Save the',' 安装 .venv，并准备 Git、uv 和 ffmpeg。把')}
          <a href="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task">MediaPipe Hand Landmarker</a>
          ${tr('model to','模型放到')} <code>.models/hand_landmarker.task</code>${tr(' and the full','，将')}
          <a href="https://huggingface.co/IDEA-Research/grounding-dino-tiny">Grounding DINO Tiny</a>
          ${tr('snapshot in','完整模型放到')} <code>.models/grounding-dino-tiny/</code>${tr('. Use fresh output paths.','。各输出路径应为新路径。')}</p>
          <pre class="terminal"><code>${commands()}</code></pre>
          <p>${tr('The fetcher prepares the first 250 left-camera frames plus a separate reference file. Only the MP4 enters the converter. This tabletop setup requires visible wrists and a 16∶10 frame. The local outputs include',
          '下载脚本准备左目视频前 250 帧和独立的参考文件。转换器只读 MP4。当前桌面配置要求腕带可见、画面比例 16∶10。可在本地查看')}
          <code>rgb-run/comparison.mp4</code> ${tr('and','和')} <code>rgb-run/verification.json</code>${tr('.','。')}</p>
        </div>
      </details>
      <p class="caption">${tr('Input credit','来源')} · <a href="https://huggingface.co/datasets/humanola-inc/egocentric-sample">Humanola, Egocentric Hand-Pose Dataset — Sample Delivery</a>
        (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>) · <a href="https://github.com/www-Ye/ego2robot_blog/tree/${upstream}">Ego2Robot</a> · MuJoCo</p>`;
    if (expanded) $('how').open = true;
    $('toggle').onclick = () => setPlayback(!playing);
    $('seek').oninput = e => seek(Number(e.target.value));
    $('start').onclick = () => seek(0);
    $('alerts').onclick = () => seek(alerts[0]);
    $('peak').onclick = () => seek(peak);
    root.querySelector('.eb-plot').onclick = e => {
      const box = e.currentTarget.getBoundingClientRect();
      seek((e.clientX - box.left)/box.width*last);
    };
    seek(frame);
  };
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && playing) setPlayback(false);
  });
})();
