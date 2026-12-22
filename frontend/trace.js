/* Offline trajectory viewer. The frame numbers in the downsampled data are source indices. */
(() => {
  "use strict";
  const blue = "#285bdf", teal = "#0d9684", muted = "#60728b";
  const axes = ["#d24d52", "#128359", "#336cce"];
  const colors = [blue, teal, "#ad6e18", "#935fc7", "#c95d79", "#4989bc",
    "#657549", "#856154", "#5870a8", "#c54f3a", "#4881a3", "#896283", "#298fa9", "#9b7c30"];
  const style = `
    :host {display:block; min-width:0; width:100%}
    * {box-sizing:border-box}
    section {font:12px/1.45 system-ui,"PingFang SC","Microsoft YaHei",sans-serif; color:#172944;
      background:white; font-variant-numeric:tabular-nums; padding:10px 12px; border:1px solid #e0e7f0;
      border-radius:12px; display:grid; grid-template-columns:minmax(0,1fr); gap:7px}
    header, footer, .key, .row {display:flex; align-items:center; gap:10px; min-width:0}
    header, .row {justify-content:space-between}
    strong {font-size:14px; font-weight:650; white-space:nowrap}
    button, select, input {font:inherit; cursor:pointer; min-width:0; margin:0}
    button, select {height:28px; border:1px solid #dce5f1; border-radius:7px;
      background:white; color:#294d8f; padding:0 8px; white-space:nowrap}
    button:hover, select:hover {background:#f1f6ff}
    :focus-visible {outline:2px solid #285bdf; outline-offset:2px}
    canvas {width:100%; height:210px; display:block; border-radius:7px;
      background:#f8fafe; cursor:crosshair; touch-action:none}
    canvas.orbit {cursor:grab}
    canvas.orbit:active {cursor:grabbing}
    .key, .row {font-size:11px; white-space:nowrap; color:#60728b}
    .key {gap:8px}
    .key span {display:inline-flex; align-items:center; gap:4px}
    i {display:inline-block; height:8px; width:8px; border-radius:50%}
    .warn {font-size:11px; color:#8d5e1c}
    .readout {font-size:11px; color:#405979; white-space:nowrap; overflow:hidden; text-overflow:ellipsis}
    footer button {background:#285bdf; border-color:#285bdf; color:white; min-width:54px}
    footer button:hover {background:#1e4cbf}
    button:disabled, input:disabled {opacity:.5; cursor:default}
    input[type=range] {flex:1 1 30px; height:25px; accent-color:#285bdf}
    output {white-space:nowrap; font-size:11px; color:#324d72}
  `;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const finite = Number.isFinite;

  // Rotated local X, Y, Z expressed in the pose reference frame (quaternion xyzw).
  function basis(p) {
    const length = Math.hypot(...p.slice(3));
    if (length < 1e-8) return null;
    const [x, y, z, w] = p.slice(3).map(n => n / length);
    return [
      [1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)],
      [2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)],
      [2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)]
    ];
  }

  function bounds(hands) {
    const points = hands.flatMap(h => h.track).filter(Boolean);
    if (!points.length) return null;
    const mid = [0,1,2].map(d => {
      const v = points.map(p => p[d]);
      return (Math.min(...v) + Math.max(...v)) / 2;
    });
    const radius = Math.max(...points.map(p => Math.hypot(...mid.map((v,i) => p[i]-v))));
    return {mid, radius: radius || 0.01, floor: Math.min(...points.map(p => p[2]))};
  }

  window.mountTrace = function mountTrace(container, row) {
    const host = document.createElement("div");
    container.replaceChildren(host);
    const root = host.attachShadow({mode:"open"});
    const add = (parent, tag, text, cls) => {
      const item = document.createElement(tag);
      if (text != null) item.textContent = text;
      if (cls) item.className = cls;
      parent.append(item);
      return item;
    };
    add(root, "style", style);
    const card = add(root, "section");
    const {frames = [], pose, joint, grip} = row.trace || {};
    const count = frames?.length, fps = row.fps;
    const unit = row.joint_unit || row.trace?.joint_unit || (row.kind === "sim" ? "rad" : "");
    const unitLabel = unit === "rad" ? "弧度" : unit === "degree" ? "度" : "";
    const sample = pose?.find(v => v?.length === 7 || v?.length === 14);
    const dof = joint?.find(v => v?.length)?.length || 0;
    const spatial = !!sample && (row.kind === "umi" || !dof);
    if (!count || !Array.isArray(frames) || !finite(fps) || fps <= 0 || (!spatial && !dof)
      || frames.some((v,i) => !finite(v) || v < 0 || (i && v <= frames[i-1]))) {
      add(card, "div", "此片段没有可回放的有效轨迹。");
      return () => host.remove();
    }

    const first = frames[0], last = frames[count-1];
    const hands = spatial ? Array.from({length:sample.length/7}, (_,i) => ({
      name:sample.length === 7 ? "末端" : ["左手","右手"][i], color:[blue,teal][i],
      track:frames.map((_,j) => {
        const p = pose[j]?.slice(i*7, i*7+7);
        return p?.length === 7 && p.every(finite) && Math.hypot(...p.slice(3)) > 1e-8 ? p : null;
      })
    })) : [];
    const split = spatial && row.aligned === false && hands.length > 1;
    const panels = spatial ? (split ? hands.map(h => [h]) : [hands])
      .map(group => ({group, range:bounds(group)})) : [];

    const ctrl = new AbortController();
    const listen = (target,event,fn) => target.addEventListener(event,fn,{signal:ctrl.signal});
    let index = 0, yaw = .62, tilt = .58, chosen = -1;
    let animation = 0, playing = false, anchor = 0, startFrame = first;
    let width = 0, height = 0;
    const head = add(card, "header");
    add(head, "strong", spatial ? "末端轨迹" : "关节角趋势");
    const tools = add(head, "div", null, "key");
    if (spatial) {
      add(tools, "span", "拖动旋转");
      const reset = add(tools, "button", "重置视角");
      reset.type = "button";
      listen(reset,"click",() => { yaw = .62; tilt = .58; draw(); });
      const legend = add(card,"div",null,"row");
      const swatches = add(legend,"div",null,"key");
      for (const h of hands) {
        const chip = add(swatches, "span");
        add(chip,"i").style.backgroundColor = h.color;
        chip.append(h.name);
      }
      const triad = add(legend,"div",null,"key");
      add(triad,"span","局部轴");
      axes.forEach((color,j) => { add(triad,"b","XYZ"[j]).style.color = color; });
    } else {
      if (unitLabel) add(tools, "span", unitLabel);
      const picker = add(tools,"select");
      picker.setAttribute("aria-label","选择关节");
      add(picker,"option","全部关节").value = "-1";
      for (let i = 0; i < dof; i++) add(picker,"option",`关节 ${i+1}`).value = String(i);
      listen(picker,"change",() => { chosen = Number(picker.value); draw(); });
    }
    const canvas = add(card,"canvas",null, spatial ? "orbit" : "");
    canvas.tabIndex = 0;
    canvas.setAttribute("aria-label",spatial ? "末端三维轨迹，拖动或用方向键旋转" : "关节角曲线，拖动或用左右键选择采样帧");
    const ctx = canvas.getContext("2d");
    if (spatial && row.aligned === false)
      add(card,"div",split ? "双手参考系未对齐，分图仅供查看原值。" :
        "参考系未对齐，仅供查看原值。","warn");
    const values = add(card,"div",null,"readout");
    const footer = add(card,"footer");
    const play = add(footer,"button","播放");
    play.type = "button";
    const slider = add(footer,"input");
    slider.type = "range"; slider.min = first; slider.max = last; slider.step = 1;
    slider.setAttribute("aria-label","回放进度");
    const position = add(footer,"output");
    play.disabled = slider.disabled = count === 1;

    const label = (text,x,y,color=muted,align="left") => {
      ctx.fillStyle = color; ctx.textAlign = align; ctx.fillText(text,x,y);
    };
    function line(a,b,color,size=1) {
      ctx.strokeStyle = color; ctx.lineWidth = size;
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
    }
    function dot(p,r,color) {
      ctx.beginPath(); ctx.arc(p[0],p[1],r,0,2*Math.PI);
      ctx.fillStyle = color; ctx.fill();
    }
    function path(to,get,color,size) {
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i <= to; i++) {
        const p = get(i);
        if (p) { if (pen) ctx.lineTo(...p); else ctx.moveTo(...p); }
        pen = !!p;
      }
      ctx.lineWidth = size; ctx.strokeStyle = color; ctx.stroke();
    }

    function drawPose() {
      const cs = Math.cos(yaw), sn = Math.sin(yaw), ct = Math.cos(tilt), st = Math.sin(tilt);
      const project = ([x,y,z]) => [x*cs-y*sn, -(x*sn+y*cs)*st-z*ct];
      const w = width / panels.length;
      panels.forEach(({group,range},j) => {
        const x0 = w*j, cx = x0+w/2, cy = height/2;
        if (j) line([x0,10],[x0,height-10],"#dbe3f0");
        if (!range) { label("无有效位姿",cx,cy,muted,"center"); return; }
        const {mid, radius, floor} = range;
        const extent = Math.min(w,height)/2 - 27;
        const screen = p => {
          const [u,v] = project(mid.map((m,k) => (p[k]-m)/radius));
          return [cx+extent*u,cy+extent*v];
        };
        ctx.save();
        ctx.beginPath(); ctx.rect(x0+1,0,w-2,height); ctx.clip();
        for (let k = -4; k <= 4; k++) {
          for (let d = 0; d < 2; d++) {
            const corner = s => screen([mid[0]+(d ? k/4 : s)*radius,
              mid[1]+(d ? s : k/4)*radius,floor]);
            line(corner(-1),corner(1),"#e1e8f2",.85);
          }
        }
        if (split) label(group[0].name,x0+9,16,group[0].color);
        for (const h of group) {
          const at = k => h.track[k] && screen(h.track[k]);
          path(count-1,at,h.color+"42",2);
          path(index,at,h.color,2.25);
        }
        for (const h of group) {
          const pose = h.track[index];
          if (!pose) continue;
          const point = screen(pose);
          const vectors = basis(pose);
          vectors.forEach((axis,k) => {
            const delta = project(axis);
            const tip = point.map((a,i) => a+22*delta[i]);
            line(point,tip,"#fff",4); line(point,tip,axes[k],2.1);
            dot(tip,2.2,axes[k]);
          });
          dot(point,6,"#fff"); dot(point,4,h.color);
        }
        ctx.restore();
      });
    }

    const left = 48, right = 15;
    function drawJoints() {
      const channels = chosen < 0 ? Array.from({length:dof},(_,j) => j) : [chosen];
      let min = Infinity, max = -Infinity;
      for (const sample of joint) {
        for (const j of channels) {
          const v = sample?.[j];
          if (finite(v)) { min = Math.min(min,v); max = Math.max(max,v); }
        }
      }
      if (!finite(min)) { label("无有效关节角",width/2,height/2,muted,"center"); return; }
      const gap = Math.max(.01,(max-min)*.08);
      min -= gap; max += gap;
      const x = frame => left+(width-left-right)*(frame-first)/Math.max(last-first,1);
      const y = val => 16+(height-44)*(max-val)/(max-min);
      for (let k = 0; k <= 4; k++) {
        const v = max-(max-min)*k/4;
        line([left,y(v)],[width-right,y(v)],"#e0e8f2");
        label(v.toFixed(2),left-8,y(v),muted,"right");
      }
      const ticks = width < 420 ? 2 : 4;
      for (let k = 0; k <= ticks; k++) {
        const t = first+(last-first)*k/ticks;
        label((t/fps).toFixed(1)+"s",x(t),height-11,muted,k === ticks ? "right" : "center");
        if (first === last) break;
      }
      const current = x(frames[index]);
      line([current,12],[current,height-26],"#627797",1);
      for (const j of channels) {
        const color = colors[j%colors.length];
        const at = k => finite(joint[k]?.[j]) ? [x(frames[k]),y(joint[k][j])] : null;
        path(count-1,at,color,chosen < 0 ? 1.3 : 2.2);
        const p = at(index);
        if (p) { dot(p,3.4,"white"); dot(p,2.5,color); }
      }
    }

    function draw() {
      if (!width) return;
      ctx.clearRect(0,0,width,height);
      ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.font = "11px system-ui,sans-serif"; ctx.textBaseline = "middle";
      if (spatial) drawPose(); else drawJoints();
      const readout = [];
      if (!spatial) readout.push(chosen < 0 ? `${dof} 个关节 · 可选单关节查看` :
        `关节 ${chosen+1}  ${finite(joint[index]?.[chosen]) ? joint[index][chosen].toFixed(3)+(unitLabel ? " "+unitLabel : "") : "无数据"}`);
      if (spatial && hands.some(h => !h.track[index])) readout.push("当前位姿缺失");
      if (grip?.[index]?.length) {
        const gripValues = grip[index].map(v => finite(v) ? v.toFixed(3) : "—");
        readout.push("夹爪原值  " + gripValues.join(" / "));
      }
      values.hidden = !readout.length;
      values.textContent = readout.join("　");
      slider.value = frames[index];
      position.textContent = `${(frames[index]/fps).toFixed(2)} 秒 · 帧 ${frames[index]}`;
      slider.setAttribute("aria-valuetext",position.textContent);
    }

    function seek(frame) {
      let lo = 0, hi = count-1;
      while (lo < hi) {
        const i = (lo+hi) >> 1;
        if (frames[i] < frame) lo = i+1; else hi = i;
      }
      if (lo && frame-frames[lo-1] < frames[lo]-frame) lo--;
      if (index !== lo) { index = lo; draw(); }
      else slider.value = frames[index];
    }
    function pause() {
      playing = false;
      cancelAnimationFrame(animation);
      play.textContent = "播放";
    }
    function step(now) {
      if (!playing) return;
      const frame = startFrame + (now-anchor)*fps/1000;
      seek(frame);
      if (frame >= last) pause(); else animation = requestAnimationFrame(step);
    }
    listen(play,"click",() => {
      if (playing) return pause();
      if (index === count-1) seek(first);
      playing = true;
      play.textContent = "暂停";
      startFrame = frames[index]; anchor = performance.now();
      animation = requestAnimationFrame(step);
    });
    listen(slider,"input",() => { pause(); seek(Number(slider.value)); });
    listen(slider,"keydown",e => {
      if (["ArrowLeft","ArrowDown","ArrowUp","ArrowRight"].includes(e.key)) {
        e.preventDefault(); pause();
        seek(frames[clamp(index + (["ArrowLeft","ArrowDown"].includes(e.key) ? -1 : 1),0,count-1)]);
      }
    });

    let drag = null;
    function move(e) {
      if (drag?.id !== e.pointerId) return;
      if (spatial) {
        yaw = drag.yaw+(e.clientX-drag.x)*.012;
        tilt = clamp(drag.tilt+(e.clientY-drag.y)*.012,-1.53,1.53);
        draw();
      } else {
        const frac = (e.clientX-canvas.getBoundingClientRect().left-left)/(width-left-right);
        seek(first + (last-first)*clamp(frac,0,1));
      }
    }
    listen(canvas,"pointerdown",e => {
      if (e.button !== 0 || drag) return;
      canvas.setPointerCapture(e.pointerId);
      drag = {id:e.pointerId,x:e.clientX,y:e.clientY,yaw,tilt};
      if (!spatial) { pause(); move(e); }
    });
    listen(canvas,"pointermove",move);
    listen(canvas,"lostpointercapture",() => { drag = null; });
    listen(canvas,"keydown",e => {
      const dx = (e.key === "ArrowRight") - (e.key === "ArrowLeft");
      const dy = (e.key === "ArrowDown") - (e.key === "ArrowUp");
      if (!dx && !dy) return;
      e.preventDefault();
      if (spatial) { yaw += dx*.12; tilt = clamp(tilt+dy*.12,-1.53,1.53); draw(); }
      else { pause(); seek(frames[clamp(index+dx-dy,0,count-1)]); }
    });

    function resize() {
      width = canvas.clientWidth; height = canvas.clientHeight;
      if (!width || !height) return;
      const scale = Math.min(window.devicePixelRatio || 1, 3);
      canvas.width = Math.round(width*scale); canvas.height = Math.round(height*scale);
      ctx.setTransform(scale,0,0,scale,0,0);
      draw();
    }
    const observer = new ResizeObserver(resize);
    observer.observe(canvas);
    resize();
    return () => {
      pause(); ctrl.abort(); observer.disconnect(); host.remove();
    };
  };
})();
