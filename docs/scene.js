// An original two-link, fixed-base kinematic illustration. All signals are synthetic.
(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const stops = [0,115,177,405,495,600];
  const names = [['Reach','接近'],['Grip','夹取'],['Carry','搬运'],['Lower','下放'],['Open','释放']];
  const motions = [
    ['Lower the open fingers','张开夹爪并下降'],
    ['Close around the block','合拢夹爪，夹住方块'],
    ['Lift and move right','抬起方块，向右移动'],
    ['Lower onto the target','下降至目标位置'],
    ['Release and withdraw','松开夹爪并抬起']
  ];
  let zh=0, clock=309, playing=false, previous=0, lastPhase=-1, loop;
  function pose(t) {
    function f(start,end) {
      const v=Math.min(1, Math.max(0,(t-start)/(end-start)));
      return v*v*(3-2*v);
    }
    const height=70*(1-f(0,115))+84*(f(177,278)-f(405,495))+69*f(543,600);
    const width=14*(1-f(115,177)+f(495,543));
    const x=300+162*f(240,405);
    return {height,width,x,y:188-height,block:259-(t>=177&&t<=495 ? height : 0)};
  }
  const table = Array.from({length:16},(_,i)=> {
    const y = 181+i*10;
    return '<path d="M0 '+y+'h630"/><path d="M'+(i*63-155)+' 355l170-180"/>';
  }).join('');
  const joint=(r)=>`<g stroke="#234047" stroke-width="1">
   <circle r="${r}" cx="4" cy="2" fill="#34535b"/><circle r="${r}" fill="url(#housing)"/>
   <circle r="${r*.69}" fill="#344f55"/><circle r="${r*.48}" fill="#1d363f" stroke="#93ada9"/>
   <circle r="${r*.25}" fill="#bed1cc"/><path d="M-3 0h6"/>
   <path d="M${-r*.81} 0 A${r*.81} ${r*.81} 0 0 1 0 ${-r*.81}" fill="none" stroke="#fff" stroke-width="2.5"/></g>`;
  const segment=(n,w)=>`<g stroke-linejoin="round">
    <path d="M0 -${w} L${n-21} -${w-3} Q${n+16} 0 ${n-14} ${w+6} L0 ${w+8}Z" fill="#27464e"/>
    <path d="M-2 -${w} Q${n/2} -${w+5} ${n} -${w-3} V${w-3} Q${n/2} ${w+4} -2 ${w} Z" fill="url(#metal)" stroke="#43646b" stroke-width="1.4"/>
    <path d="M19 -${w-4} Q${n/2} -${w} ${n-18} -${w-7}" fill="none" stroke="#fff" stroke-width="3"/>
    <path d="M${n-44} -${w-1}v${w*2-1}" stroke="#128171" stroke-width="8"/>
    <path d="M26 -${w}v${2*w} M${n-35} -${w-1}v${w*2-2}" stroke="#688482" stroke-width="1.4"/>
    <path d="M38 -5h${n*.29} M38 0h${n*.29} M38 5h${n*.29}" stroke="#74908d" stroke-width="1.4"/>
  </g>`;
  const stopsGrid=[300,462].map((x,i)=>`<g transform="translate(${x} 278)">
    <path d="M-51 9l18-23h83L32 9Z" fill="${i?'#bddbd0':'#e5e6d8'}" stroke="${i?'#318476':'#8c9c8b'}" stroke-dasharray="4 3"/>
    <text x="0" y="32" fill="#436461" text-anchor="middle" font-size="12" font-family="monospace">${i?'B':'A'}</text>
  </g>`).join('');
  el('arm').innerHTML=`<defs>
   <linearGradient id="metal" x2="0" y2="1"><stop stop-color="#d0dfdf"/><stop offset=".25" stop-color="#fcfffd"/><stop offset=".62" stop-color="#e6eeee"/><stop offset="1" stop-color="#93abae"/></linearGradient>
   <linearGradient id="housing" x1="0" x2="1" y1=".3" y2=".7"><stop stop-color="#a4b8b7"/><stop offset=".28" stop-color="#fff"/><stop offset=".57" stop-color="#edf4f2"/><stop offset="1" stop-color="#849d9f"/></linearGradient>
   <linearGradient id="deck" x2="0" y2="1"><stop stop-color="#ddede7" stop-opacity="0"/><stop offset="1" stop-color="#b7d1c8" stop-opacity=".65"/></linearGradient>
   <radialGradient id="shadow"><stop stop-color="#345555" stop-opacity=".46"/><stop offset="1" stop-color="#345555" stop-opacity="0"/></radialGradient>
  </defs>
  <path d="M0 181H630V342H0Z" fill="url(#deck)"/>
  <g fill="none" stroke="#83ada4" stroke-width=".75" opacity=".33">${table}</g>
  <g fill="none" stroke-width="1.6" stroke-linecap="round" transform="translate(550 252)">
    <path d="M0 0v-47l-3 6m3-6 3 6" stroke="#266baa"/><path d="M0 0h44l-6-3m6 3-6 3" stroke="#d0673b"/><path d="M0 0l-20 21 6-2m-6 2 1-6" stroke="#25816e"/>
    <g fill="#496860" font-family="monospace" font-size="11"><text x="-4" y="-53">z</text><text x="49" y="4">x</text><text x="-30" y="31">y</text></g>
  </g>
  <ellipse cx="168" cy="279" rx="115" ry="19" fill="url(#shadow)"/>
  <g stroke="#284b52" stroke-width="1.5">
    <path d="M87 266q57-21 118 0v12c-18 13-97 13-118 0z" fill="#233e48"/>
    <ellipse cx="146" cy="266" rx="59" ry="12" fill="#bed0cf"/>
    <path d="M103 263l12-47h62l12 47c-8 12-75 12-86 0" fill="url(#housing)"/>
    <path d="M106 252q40 10 80 0l-2-8q-38 10-76 0Z" fill="#108777"/>
  </g>
  ${stopsGrid}<ellipse id="boxShadow" cy="277" rx="42" ry="9" fill="url(#shadow)"/>
  <path d="M300 259V192Q300 175 321 175H441Q462 175 462 193V259" fill="none" stroke="#bb5b22" stroke-dasharray="4 5" stroke-width="1.5"/>
  <g id="link1">${segment(156,24)}</g><g id="link2">${segment(188,19)}</g>
  <g transform="translate(146 218)">${joint(33)}</g><g id="elbow">${joint(30)}</g>
  <g id="cube" stroke="#ab4a19" stroke-linejoin="round">
    <path d="M-21-13h32v31h-32z" fill="#ef8747"/><path d="M-21-13l10-8h32l-10 8z" fill="#ffc183"/>
    <path d="M11-13l10-8v31l-10 8z" fill="#c25c26"/><path d="M-20-12h30v29" stroke="#ffd098" fill="none"/>
  </g>
  <g id="wrist">
    <path d="M-13 0h26v37h-26z" fill="url(#housing)" stroke="#24424a" stroke-width="2"/>
    <path d="M-15 24h30v6h-30z" fill="#0b7669"/>
    <rect x="-39" y="33" rx="5" width="78" height="14" stroke="#0e2e38" fill="#38565f"/>
    <path d="M-32 40h64" stroke="#829c9f" stroke-width="3"/>
    <g fill="#17363f" stroke="#17363f">
      <g id="jawL"><path d="M-7 43h14v9h-2v25h-8v-22h-4z"/><path d="M4 63v14" stroke="#55bda6" stroke-width="3"/></g>
      <g id="jawR"><path d="M-7 43h14v9h-2v25h-8v-22h-4z"/><path d="M4 63v14" stroke="#55bda6" stroke-width="3"/></g>
    </g>${joint(22)}
  </g>`;
  const trace=(key,scale)=>Array.from({length:151},(_,i)=>[4+392*i/150,87-pose(4*i)[key]*scale].join(',')).join(' ');
  el('plot').innerHTML=`<g stroke="#dfe8e3">${[11,36,61,87].map(y=>'<path d="M4 '+y+'h392"/>').join('')}</g>
  <g stroke-width="2.7" fill="none"><polyline points="${trace('height',.89)}" stroke="#067667"/><polyline points="${trace('width',3.3)}" stroke="#d47034"/></g>
  <g id="axisTime"><path d="M0 3v91" stroke="#345456" stroke-dasharray="3 3"/><circle id="hDot" r="4.5" fill="#087565" stroke="white"/><circle id="wDot" r="4.5" fill="#d47034" stroke="white"/></g>`;
  const move=(id,x,y,angle=0)=>el(id).setAttribute('transform',`translate(${x} ${y}) rotate(${angle})`);
  function draw(){
    const p=pose(clock),dx=p.x-146,dy=p.y-218,d=Math.hypot(dx,dy);
    const a=Math.atan2(dy,dx)-Math.acos((156**2+d*d-188**2)/(2*156*d));
    const ex=146+156*Math.cos(a),ey=218+156*Math.sin(a);
    move('link1',146,218,a*180/Math.PI);
    move('link2',ex,ey,Math.atan2(p.y-ey,p.x-ex)*180/Math.PI);
    move('elbow',ex,ey); move('wrist',p.x,p.y);move('cube',p.x,p.block);
    move('jawL',-26-p.width,0);el('jawR').setAttribute('transform',`translate(${26+p.width} 0) scale(-1 1)`);
    el('boxShadow').setAttribute('cx',p.x);el('boxShadow').setAttribute('opacity',p.block/259);
    move('axisTime',4+392*clock/600,0);move('hDot',0,87-p.height*.89);move('wDot',0,87-p.width*3.3);
    const phase=stops.slice(1).findIndex(v=>clock<v);
    const i=phase===-1?4:phase;
    if(lastPhase!==i){
      el('subgoal').textContent=['Move the block from A to B','将方块从 A 移到 B'][zh];
      el('motion').textContent=motions[i][zh];
      Array.from(el('phaseBars').children).forEach((b,k)=>b.setAttribute('aria-pressed',String(i===k)));
      lastPhase=i;
    }
    el('timestamp').textContent=(clock/100).toFixed(2)+' s';
    el('frame').textContent='F '+String(Math.floor(clock/4)).padStart(3,'0')+' / 150';
    el('scrub').value=Math.round(clock);
  }
  function tick(now) {
    if(!playing)return;
    if(previous)clock=(clock+Math.min(65,now-previous)/10)%600;
    previous=now;draw();loop=requestAnimationFrame(tick);
  }
  function play(state) {
    playing=state;previous=0;cancelAnimationFrame(loop);
    el('play').innerHTML='<svg viewBox="0 0 20 20"><path d="'+(playing?'M4 3h4v14H4zM12 3h4v14h-4z':'M5 2l13 8-13 8z')+'"/></svg>';
    el('play').setAttribute('aria-label',playing?['Pause','暂停'][zh]:['Play','播放'][zh]);
    if(playing)loop=requestAnimationFrame(tick);
  }
  window.localizeDiagram=isChinese=>{
    zh=Number(isChinese);lastPhase=-1;
    el('phaseBars').innerHTML=names.map((pair,i)=>`<button data-i="${i}" style="flex:${i===2?1.55:1}">${pair[zh]}</button>`).join('');
    draw();play(playing);
  };
  el('phaseBars').onclick=e=>{
    if(!e.target.matches('button'))return;
    const i=Number(e.target.dataset.i);
    play(false);clock=(stops[i]+stops[i+1])/2;draw();
  };
  el('scrub').oninput=e=>{play(false);clock=Number(e.target.value);draw()};
  el('play').onclick=()=>play(!playing);
  document.addEventListener('visibilitychange',()=>{if(document.hidden)play(false)});
  // Start in the carry pose so static readers see both the block and the destination.
  window.localizeDiagram(false);
})();
