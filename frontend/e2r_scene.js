// Coordinates are MuJoCo metres, +Z up. The orbit only changes the camera.
// Composite on a 2D canvas so orbit, trails and markers work without WebGL.
const colors = ['#11d9af', '#ff985b'];
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];

function matrix([x, y, z, i, j, k, w]) {
  const s = 2 / (i*i + j*j + k*k + w*w);
  return new Float32Array([
    1-s*(j*j+k*k), s*(i*j+w*k), s*(i*k-w*j), 0,
    s*(i*j-w*k), 1-s*(i*i+k*k), s*(j*k+w*i), 0,
    s*(i*k+w*j), s*(j*k-w*i), 1-s*(i*i+j*j), 0,
    x, y, z, 1
  ]);
}

function local(pose, x, y, z) {
  const m = matrix(pose);
  return [0,1,2].map(i => m[i]*x + m[i+4]*y + m[i+8]*z + m[i+12]);
}

const vertex = `
  attribute vec3 position, normal;
  uniform mat4 model, camera;
  varying mediump vec3 n;
  void main() {
    n = (model * vec4(normal, 0.)).xyz;
    gl_Position = camera * model * vec4(position, 1.);
  }`;

const fragment = `
  precision mediump float;
  uniform vec3 view, key, fill, material, tint;
  varying mediump vec3 n;
  void main() {
    vec3 N = normalize(n);
    float diffuse = max(dot(N, key), 0.);
    float bounced = 0.5 + 0.5 * dot(N, fill);
    float sky = 0.5 + 0.5 * N.z;
    float rim = pow(1. - clamp(dot(N, view), 0., 1.), 3.);
    float sheen = max(dot(N, normalize(view + key)), 0.);
    vec3 light = vec3(.33,.38,.47) + vec3(.17,.18,.20) * sky
               + vec3(.53,.49,.43) * diffuse + vec3(.11,.14,.18) * bounced;
    vec3 color = material * light;
    color += vec3(.14,.15,.17) * pow(sheen, 14.) + vec3(.32) * pow(sheen, 74.);
    color += rim * (vec3(.20,.23,.29) + tint * .13) * (.5 + .5 * sky);
    gl_FragColor = vec4(color, 1.);
  }`;

// Keep each link's mesh in its own coordinate system. Both arms share one VBO.
function panda(buffer) {
  const length = new DataView(buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  let offset = 0;
  const parts = head.map(([link, name, count]) => {
    if (!Number.isInteger(link) || link < 0 || link > 10 || count % 3 || count <= 0)
      throw new Error('Panda 网格段错误');
    const part = {link, name, count, offset};
    offset += count * 24;
    return part;
  });
  if (offset + 4 + length !== buffer.byteLength) throw new Error('Panda 网格不完整');
  const layer = document.createElement('canvas');
  const gl = layer.getContext('webgl', {alpha: true, antialias: true, depth: true});
  if (!gl) return null;
  const program = gl.createProgram();
  const mesh = gl.createBuffer();
  const dispose = () => {
    gl.deleteBuffer(mesh);
    gl.deleteProgram(program);
    gl.getExtension('WEBGL_lose_context')?.loseContext();
  };
  try {
    for (const [kind, code] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const s = gl.createShader(kind);
      gl.shaderSource(s, code);
      gl.compileShader(s);
      const error = gl.getShaderInfoLog(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        gl.deleteShader(s);
        throw new Error(error);
      }
      gl.attachShader(program, s);
      gl.deleteShader(s);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS))
      throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh);
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(buffer, 4 + length), gl.STATIC_DRAW);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
  } catch (error) {
    dispose();
    throw error;
  }
  const pos = gl.getAttribLocation(program, 'position');
  const normal = gl.getAttribLocation(program, 'normal');
  gl.enableVertexAttribArray(pos);
  gl.enableVertexAttribArray(normal);
  const loc = name => gl.getUniformLocation(program, name);
  const model = loc('model'), camera = loc('camera'), view = loc('view');
  const key = loc('key'), fill = loc('fill'), material = loc('material'), tint = loc('tint');
  const palette = {
    white: [.958,.975,1], off_white: [.76,.81,.88], black: [.108,.147,.205]
  };
  function render(context, cam, bodies) {
    if (gl.isContextLost()) return false;
    const {width, height} = context.canvas;
    if (width !== layer.width || height !== layer.height) {
      layer.width = width;
      layer.height = height;
    }
    gl.viewport(0, 0, width, height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(camera, false, cam.clip);
    gl.uniform3fv(view, cam.front);
    gl.uniform3fv(key, cam.front.map((v,i) => .57*v + .66*cam.up[i] - .49*cam.right[i]));
    gl.uniform3fv(fill, cam.right);
    for (let arm = 0; arm < 2; arm++) {
      const accent = arm ? [1,.596,.357] : [.067,.851,.686];
      gl.uniform3fv(tint, accent);
      let current = -1;
      for (const p of parts) {
        if (current !== p.link) {
          current = p.link;
          gl.uniformMatrix4fv(model, false, matrix(bodies[current + 11*arm]));
        }
        gl.uniform3fv(material, palette[p.name] || accent);
        gl.vertexAttribPointer(pos, 3, gl.FLOAT, false, 0, p.offset);
        gl.vertexAttribPointer(normal, 3, gl.FLOAT, false, 0, p.offset + 12*p.count);
        gl.drawArrays(gl.TRIANGLES, 0, p.count);
      }
    }
    if (gl.isContextLost()) return false;
    context.drawImage(layer, 0, 0, cam.w, cam.h);
    return true;
  }
  return {render, dispose};
}

// Fit the whole episode once per camera change so scrubbing never moves the view.
function cameraFor(data, w, h, az, el, zoom) {
  const c = Math.cos(az), s = Math.sin(az), u = Math.sin(el), v = Math.cos(el);
  const right = [-s,c,0], up = [-u*c,-u*s,v], front = [v*c,v*s,u];
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  function include(p, r) {
    const x = dot(right,p), y = dot(up,p);
    x0 = Math.min(x0, x-r); x1 = Math.max(x1, x+r);
    y0 = Math.min(y0, y-r); y1 = Math.max(y1, y+r);
  }
  const radii = [.102,.06,.06,.064,.066,.06,.055,.048,.105,.055,.055];
  for (let t = 0; t < data.body.length; t++) {
    data.body[t].forEach((p,i) => include(p, radii[i%11]));
    for (const p of data.target[t]) include(p,.024);
    for (const p of data.actual[t]) include(p,.024);
  }
  const unit = zoom * Math.min((w - Math.min(34, .1*w))/(x1-x0),
                               (h - Math.min(66, .28*h))/(y1-y0));
  const ox = (w - unit*(x0+x1))/2, oy = (h + unit*(y0+y1))/2;
  const project = p => [ox+unit*dot(p,right), oy-unit*dot(p,up), dot(p,front)];
  const clip = new Float32Array([
    ...[0,1,2].flatMap(i => [2*unit/w*right[i], 2*unit/h*up[i], -.5*front[i], 0]),
    2*ox/w-1, 1-2*oy/h, 0, 1
  ]);
  return {project, clip, front, right, up, w, h, unit, tilt: u};
}

function line(ctx, a, b, width, color) {
  ctx.beginPath();
  ctx.moveTo(a[0],a[1]);
  ctx.lineTo(b[0],b[1]);
  ctx.lineWidth = width;
  ctx.strokeStyle = color;
  ctx.stroke();
}

function circle(ctx, x, y, r, color, width = 0) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI*2);
  if (width) {
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  } else {
    ctx.fillStyle = color;
    ctx.fill();
  }
}

function floor(ctx, cam, bases) {
  const {w, h, project, unit, tilt} = cam;
  const bg = ctx.createRadialGradient(w*.49,h*.39,0,w*.5,h*.45,Math.max(w,h)*.67);
  bg.addColorStop(0, '#20344a');
  bg.addColorStop(.72, '#101b2b');
  bg.addColorStop(1, '#0c1625');
  ctx.fillStyle = bg;
  ctx.fillRect(0,0,w,h);
  const [x,y] = project([.15,0,0]);
  const fade = ctx.createRadialGradient(x,y,0,x,y,Math.max(w,h)*.69);
  fade.addColorStop(0,'rgba(140,187,227,.21)');
  fade.addColorStop(.72,'rgba(130,169,207,.075)');
  fade.addColorStop(1,'rgba(140,187,227,0)');
  for (let i=-20; i<=20; i++) {
    const n = i/10;
    const width = i%5 ? .62 : 1.05;
    line(ctx,project([n,-2,0]),project([n,2,0]),width,fade);
    line(ctx,project([-2,n,0]),project([2,n,0]),width,fade);
  }
  for (let arm = 0; arm < 2; arm++) {
    const [cx,cy] = project(bases[arm*11]);
    ctx.save();
    ctx.translate(cx,cy);
    ctx.scale(1,tilt);
    const r = .118*unit;
    const halo = ctx.createRadialGradient(0,0,0,0,0,r*1.9);
    halo.addColorStop(0,'#020816');
    halo.addColorStop(.48,'#030b18cc');
    halo.addColorStop(.59,colors[arm]+'46');
    halo.addColorStop(1,colors[arm]+'00');
    circle(ctx,0,0,r*1.9,halo);
    circle(ctx,0,0,r*1.16,colors[arm]+'70',1.8);
    ctx.restore();
  }
}

function shadows(ctx, cam, bodies) {
  for (const start of [0,11]) {
    for (const id of [0,2,4,6,8]) {
      const [x,y,z] = bodies[start+id];
      const [cx,cy] = cam.project([x-z*.12,y+z*.12,0]);
      const r = cam.unit * (.16 + .28*z);
      ctx.save();
      ctx.translate(cx,cy);
      ctx.scale(1,cam.tilt);
      const shadow = ctx.createRadialGradient(0,0,0,0,0,r);
      shadow.addColorStop(0,id === 0 ? '#030611dc' : '#03081850');
      shadow.addColorStop(1,'#03081800');
      circle(ctx,0,0,r,shadow);
      ctx.restore();
    }
  }
}

// Canvas fallback. Positions come from the same rigid bodies as the GPU path.
// Joint 1/2 and joint 5/6 are concentric on Panda. Do not add artificial links.
function linkage(ctx, cam, bodies) {
  const {project, unit, tilt} = cam;
  const items = [];
  const dark = ['#111827','#37465a','#172536','#080e19'];
  const light = ['#a6b7ca','#ffffff','#e3ebf1','#8195ac'];
  function rod(a,b,r,metal) {
    const p = project(a), q = project(b);
    items.push({depth:(p[2]+q[2])/2, paint() {
      const dx = q[0]-p[0], dy = q[1]-p[1], len = Math.hypot(dx,dy);
      if (len < .01) return;
      const radius = r * unit;
      const side = dx < dy ? -1 : 1;
      const nx = -dy/len*radius*side, ny = dx/len*radius*side;
      const g = ctx.createLinearGradient(p[0]-nx,p[1]-ny,p[0]+nx,p[1]+ny);
      metal.forEach((color,i) => g.addColorStop([0,.31,.59,1][i],color));
      line(ctx,p,q,2*radius+1.3,'#02152880');
      line(ctx,p,q,2*radius,g);
    }});
  }
  function joint(point,r,metal,accent) {
    const [x,y,d] = project(point);
    const size = unit*r;
    items.push({depth:d+r*.54, paint() {
      const g = ctx.createRadialGradient(x-size*.35,y-size*.52,0,x,y,size);
      g.addColorStop(0,metal[1]);
      g.addColorStop(.55,metal[2]);
      g.addColorStop(1,metal[3]);
      circle(ctx,x,y,size,g);
      if (accent) circle(ctx,x,y,size*.74,accent+'ce',1.25);
    }});
  }
  for (const arm of [0,1]) {
    const b = bodies.slice(arm*11,arm*11+11);
    const root = local(b[0],0,0,.058);
    const neck = local(b[0],0,0,.132);
    const palm = local(b[8],0,0,.022);
    const [x,y] = project(root);
    const radius = unit*.091;
    const cyl = ctx.createLinearGradient(x-radius,y,x+radius,y);
    light.forEach((c,i) => cyl.addColorStop(i/3,c));
    ctx.fillStyle = cyl;
    ctx.fillRect(x-radius,y,2*radius,unit*.058*cam.up[2]);
    for (const [p,col] of [[b[0],cyl],[root,'#e6edf6']]) {
      ctx.beginPath();
      ctx.ellipse(x,project(p)[1],radius,radius*tilt,0,0,2*Math.PI);
      ctx.fillStyle = col;
      ctx.fill();
    }
    rod(root,neck,.066,dark);
    rod(neck,b[1],.051,light);
    rod(b[2],b[3],.05,light);
    rod(b[3],b[4],.051,dark);
    rod(b[4],b[5],.047,light);
    rod(b[6],b[7],.048,light);
    rod(b[7],palm,.042,dark);
    joint(b[1],.056,light);
    joint(b[3],.055,dark);
    joint(b[4],.055,light);
    joint(b[5],.053,light);
    joint(b[7],.045,dark,colors[arm]);
    rod(local(b[8],0,-.069,.02),local(b[8],0,.069,.02),.032,light);
    for (const i of [9,10]) {
      const tip = local(b[i],0,.006,.052);
      rod(palm,b[i],.02,dark);
      rod(b[i],tip,.011,light);
      joint(tip,.01,dark);
    }
  }
  items.sort((a,b) => a.depth-b.depth);
  ctx.lineCap = 'round';
  for (const item of items) item.paint();
}

function markers(ctx, cam, paths, data, frame, visible) {
  ctx.lineCap = ctx.lineJoin = 'round';
  if (visible) {
    for (const arm of [0,1]) {
      const color = colors[arm];
      const path = paths[arm];
      ctx.beginPath();
      for (let i = 0; i < path.length; i++) {
        if (i === 0) ctx.moveTo(path[i][0],path[i][1]);
        else ctx.lineTo(path[i][0],path[i][1]);
      }
      ctx.strokeStyle = '#05112090';
      ctx.lineWidth = 4;
      ctx.stroke();
      ctx.strokeStyle = color + 'ac';
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.beginPath();
      for (let i = 0; i <= frame; i++) ctx.lineTo(path[i][0],path[i][1]);
      ctx.strokeStyle = color + '42';
      ctx.lineWidth = 6;
      ctx.stroke();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.25;
      ctx.stroke();
    }
  }
  for (const arm of [0,1]) {
    const color = colors[arm];
    const p = cam.project(data.actual[frame][arm]);
    const goal = paths[arm][frame];
    const gap = Math.hypot(goal[0]-p[0],goal[1]-p[1]);
    if (gap > 6) {
      ctx.setLineDash([3,3]);
      line(ctx,p,goal,1.5,color);
      ctx.setLineDash([]);
      circle(ctx,goal[0],goal[1],4.5,'#06102196',3);
      circle(ctx,goal[0],goal[1],4.5,color,1.65);
    }
    const [x,y] = p;
    circle(ctx,x,y,10,color+'3a');
    circle(ctx,x,y,6.5,'#102132bf');
    circle(ctx,x,y,5,color);
    circle(ctx,x,y,2.1,'#ffffff');
  }
}

export function scene(canvas, buffer, data) {
  const ctx = canvas.getContext('2d');
  let robot;
  try {
    if (buffer?.byteLength) robot = panda(buffer);
  } catch (error) {
    console.warn('Panda 三维网格不可用，改用关节视图。', error);
  }
  const base = document.createElement('canvas');
  const ground = base.getContext('2d');
  const previous = {cursor:canvas.style.cursor, touchAction:canvas.style.touchAction};
  canvas.style.touchAction = 'none';
  canvas.style.cursor = 'grab';
  const events = [], fingers = new Map();
  const initial = {az: -.31, el:.41, zoom:1};
  let {az,el,zoom} = initial;
  let cam, paths, frame = 0, showTrails = true, disposed = false, pending = 0;
  let width = 0, height = 0, pixelRatio = 0;
  function render() {
    if (disposed) return;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    if (width !== w || height !== h || pixelRatio !== ratio) {
      width = w; height = h; pixelRatio = ratio;
      canvas.width = base.width = Math.round(w*ratio);
      canvas.height = base.height = Math.round(h*ratio);
      cam = null;
    }
    if (!cam) {
      cam = cameraFor(data,w,h,az,el,zoom);
      paths = [0,1].map(arm => data.target.map(pair => cam.project(pair[arm])));
      ground.setTransform(ratio,0,0,ratio,0,0);
      floor(ground,cam,data.body[0]);
    }
    ctx.setTransform(1,0,0,1,0,0);
    ctx.drawImage(base,0,0);
    ctx.setTransform(ratio,0,0,ratio,0,0);
    const bodies = data.body[frame];
    shadows(ctx,cam,bodies);
    if (!robot?.render(ctx,cam,bodies)) linkage(ctx,cam,bodies);
    markers(ctx,cam,paths,data,frame,showTrails);
  }

  function updateView() {
    cam = null;
    if (!disposed && !pending) pending = requestAnimationFrame(() => {
      pending = 0;
      render();
    });
  }
  function on(name,handler,options) {
    canvas.addEventListener(name,handler,options);
    events.push(() => canvas.removeEventListener(name,handler,options));
  }
  function distance() {
    const [a,b] = fingers.values();
    return Math.hypot(a[0]-b[0],a[1]-b[1]);
  }
  on('pointerdown', e => {
    if (e.button !== 0 || fingers.size >= 2) return;
    canvas.setPointerCapture(e.pointerId);
    fingers.set(e.pointerId,[e.clientX,e.clientY]);
    canvas.style.cursor = 'grabbing';
  });
  on('pointermove', e => {
    const prev = fingers.get(e.pointerId);
    if (!prev) return;
    const d = fingers.size === 2 ? distance() : 0;
    fingers.set(e.pointerId,[e.clientX,e.clientY]);
    if (d) zoom = clamp(zoom*distance()/d,.55,3.2);
    else {
      az -= (e.clientX-prev[0])*.009;
      el = clamp(el+(e.clientY-prev[1])*.008,.095,Math.PI/2);
    }
    updateView();
  });
  for (const name of ['pointerup','pointercancel','lostpointercapture']) on(name, e => {
    fingers.delete(e.pointerId);
    if (!fingers.size) canvas.style.cursor = 'grab';
  });
  on('wheel',e => {
    e.preventDefault();
    const factor = e.deltaMode === 1 ? 14 : e.deltaMode === 2 ? height : 1;
    zoom = clamp(zoom*Math.exp(-e.deltaY*factor*.0015),.55,3.2);
    updateView();
  },{passive:false});
  const observer = typeof ResizeObserver !== 'undefined' && new ResizeObserver(updateView);
  if (observer) observer.observe(canvas);
  window.addEventListener('resize',updateView);
  render();
  return {
    draw(i) {
      frame = clamp(Math.floor(Number(i) || 0),0,data.body.length-1);
      render();
    },
    reset() {
      ({az,el,zoom} = initial);
      updateView();
    },
    top() {
      az = Math.PI;
      el = Math.PI/2;
      zoom = 1;
      updateView();
    },
    trails(enabled) {
      showTrails = !!enabled;
      render();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      if (pending) cancelAnimationFrame(pending);
      if (observer) observer.disconnect();
      for (const off of events) off();
      for (const id of fingers.keys()) {
        if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
      }
      fingers.clear();
      window.removeEventListener('resize',updateView);
      Object.assign(canvas.style, previous);
      robot?.dispose();
      base.width = base.height = 0;
    }
  };
}
