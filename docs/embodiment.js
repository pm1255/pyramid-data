// Both views use one decoded MP4. Only the tracking error chart is drawn.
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

  const video = $('video');
  const clamp = n => Math.max(0, Math.min(last, n));
  let frame = 0, chinese = false;
  const tr = (en, zh) => chinese ? zh : en;

  // Decode one side-by-side recording. Cropping never swaps sources or clocks.
  const switches = [...$('views').querySelectorAll('button')];
  switches.forEach(btn => btn.onclick = () => {
    $('card').dataset.view = btn.dataset.view;
    switches.forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
  });

  function update(n) {
    frame = clamp(n);
    const [left, right] = frames[frame];
    $('pin').style.left = (frame/last*100)+'%';
    $('clock').textContent = 'F'+frame+' · '+(frame/fps).toFixed(2)+' s';
    $('left').textContent = tr('Left ','左臂 ') + left.toFixed(2) + ' mm';
    $('right').textContent = tr('Right ','右臂 ') + right.toFixed(2) + ' mm';
    $('reading').classList.toggle('eb-alert', alerts.includes(frame));
    $('reading').textContent = alerts.includes(frame) ? tr('Above 10 mm','超过 10 mm') : tr('Within 10 mm','未超过 10 mm');
    $('prev').disabled = frame === 0;
    $('next').disabled = frame === last;
  }

  // Some static hosts return HTTP 200 to byte-range requests. Chromium can
  // decode the entire clip there but reports a seekable range of [0, 0].
  // Only in that case, use the same 6 MB clip as a seekable in-memory URL.
  let loading = false, pending = null, clipURL;
  const supportsSeeking = () => video.seekable.length > 0 &&
    video.seekable.end(video.seekable.length - 1) >= last/fps;
  async function ensureSeeking() {
    if (loading || clipURL || supportsSeeking() || location.protocol === 'file:') return;
    loading = true;
    try {
      const response = await fetch(video.src);
      if (!response.ok) throw new Error('Clip unavailable');
      const bytes = await response.blob();
      if (supportsSeeking()) return;
      const resume = !video.paused;
      const time = video.currentTime;
      const speed = video.playbackRate;
      clipURL = URL.createObjectURL(bytes);
      video.addEventListener('loadedmetadata', () => {
        video.playbackRate = speed;
        if (pending !== null) {
          const target = pending;
          pending = null;
          seek(target);
        } else {
          video.currentTime = time;
          if (resume) video.play().catch(() => {});
        }
      }, {once:true});
      video.src = clipURL;
    } catch {
      pending = null;
      $('error').hidden = false;
    } finally {
      loading = false;
      if (pending !== null && !clipURL && supportsSeeking()) {
        const target = pending;
        pending = null;
        seek(target);
      }
    }
  }
  video.addEventListener('canplay', ensureSeeking, {once:true});
  if (video.readyState >= 3) ensureSeeking();
  function seek(n) {
    video.pause();
    const target = clamp(Math.round(n));
    if (loading || video.readyState < 1 || (!clipURL && !supportsSeeking() && location.protocol !== 'file:')) {
      pending = target;
      if (!clipURL) ensureSeeking();
      return;
    }
    // Seek into the requested frame, away from boundaries rounded by decoders.
    video.currentTime = target === 0 ? 0 : (target + 0.25) / fps;
    update(target);
  }
  const readClock = () => update(Math.floor(video.currentTime * fps + 1e-5));
  $('chart').innerHTML = chart();
  $('chart').onclick = e => {
    const box = e.currentTarget.getBoundingClientRect();
    seek((e.clientX - box.left)/box.width*last);
  };
  $('prev').onclick = () => seek(frame - 1);
  $('next').onclick = () => seek(frame + 1);
  $('start').onclick = () => seek(0);
  $('alerts').onclick = () => seek(alerts[0]);
  $('peak').onclick = () => seek(peak);
  $('slow').onclick = () => {video.playbackRate = video.playbackRate === 0.5 ? 1 : 0.5};
  video.addEventListener('ratechange', () => {
    $('slow').setAttribute('aria-pressed', String(video.playbackRate === 0.5));
  });
  video.addEventListener('seeked', readClock);
  video.addEventListener('pause', readClock);
  video.addEventListener('error', () => { $('error').hidden = false; });
  if (video.error) $('error').hidden = false;
  if (typeof video.requestVideoFrameCallback === 'function') {
    const track = (_, metadata) => {
      if (!video.seeking) update(Math.round(metadata.mediaTime * fps));
      video.requestVideoFrameCallback(track);
    };
    video.requestVideoFrameCallback(track);
  } else {
    video.addEventListener('timeupdate', readClock);
  }

  // Start once on entry. Honor reduced motion, a manual pause and browser policy.
  if ('IntersectionObserver' in window) {
    let started = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    video.addEventListener('play', () => { started = true; });
    video.addEventListener('seeking', () => { started = true; });
    const observer = new IntersectionObserver(entries => {
      const entry = entries[entries.length-1];
      if (!entry.isIntersecting) {
        if (!video.paused) video.pause();
      } else if (!started && entry.intersectionRatio >= 0.5 && !document.hidden) {
        started = true;
        video.muted = true;
        video.play().catch(() => {}); // Native controls remain available.
      }
    }, {threshold:[0, 0.5]});
    observer.observe(video);
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && !video.paused) video.pause();
  });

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
  -m scripts.export_embodiment rgb-run rgb-work/hands.npz sample.js --errors-only`;
  }

  window.localizeEmbodiment = zh => {
    chinese = zh;
    const expanded = $('how')?.open;
    const link = (file,name) => `<a href="${code + file}">${name} ↗</a>`;
    const range = 'F' + alerts[0] + '–' + alerts[alerts.length-1];
    $('p95').textContent = data.p95.toFixed(2) + ' mm';
    $('alerts').textContent = tr('Review','告警') + ' · ' + range;
    $('peak').textContent = tr('Peak','峰值') + ' · F' + peak + ' · ' + worst[peak].toFixed(2) + ' mm';
    $('views').setAttribute('aria-label', tr('Video view','播放视图'));
    $('extra').innerHTML = `
      <p class="caption"><b>${tr('Rejected example','拒绝样例')}</b>${tr('In a 116-frame excerpt of EgoTouch #905, the detector never found both hands together. The pipeline stopped before motion generation and rendering.',
        '从 EgoTouch #905 截取的 116 帧中，没有一帧同时检出双手。流程提前终止，未生成动作或机器人视频。')}</p>
      <div class="eb-row eb-links">${link('scripts/run_rgb_robot.py',tr('Run pipeline','运行入口'))}
        ${link('pyramid/e2r_motion.py',tr('Retarget','本体映射'))}
        ${link('scripts/e2r_rgb_render.py',tr('Render & check','渲染与质检'))}
        ${link('scripts/export_embodiment.py',tr('Tracking data','跟踪数据'))}
        ${link('scripts/verify_replay.py',tr('Verify video','视频校验'))}</div>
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
      <p class="caption"><a href="https://github.com/www-Ye/ego2robot_blog/tree/${upstream}">Ego2Robot</a> · MuJoCo · <a href="https://github.com/www-Ye/ego2robot_blog/tree/${upstream}/ego2robot/robot/xml/panda">Franka Emika Panda</a></p>`;
    if (expanded) $('how').open = true;
    update(frame);
  };
})();
