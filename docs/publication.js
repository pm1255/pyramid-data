(() => {
  'use strict';
  const url = new URL(location.href);
  const episode = document.body.classList.contains('episode');
  const article = document.body.classList.contains('story');
  const zh = url.searchParams.has('lang') ? url.searchParams.get('lang') === 'zh' :
    /^zh/i.test(navigator.language);
  const lang = zh ? 'zh' : 'en';
  const t = (en,cn) => zh ? cn : en;
  const repo = 'https://github.com/pm1255/pyramid-data';
  const path = (file, hash = '') => file + '?lang=' + lang + (hash ? '#' + hash : '');
  const home = (hash) => path('index.html', hash);
  const lab = (hash) => path('explorer.html', hash);
  const legacy = ['datasets','conversion','quality','annotation','tags','trace','gradient',
    'results','feedback','reproduce','cross','tagCode','overviewChecks','demo'];
  if (!article && !episode && legacy.includes(url.hash.slice(1))) {
    location.replace(lab(url.hash === '#demo' ? 'annotation' : url.hash.slice(1)));
    return;
  }
  document.documentElement.lang = lang;
  document.title = episode ? t('EgoTouch 905 · Full annotations · Pyramid','第一视角视频完整标注 · EgoTouch 905 · Pyramid') : article ? t('Pyramid · Architecture, annotation and sampling','Pyramid 具身数据平台 · 架构、自动标注与数据配比')
    : t('Pyramid · Open embodied data platform','Pyramid · 具身数据平台');
  document.querySelectorAll('article[lang]').forEach(e => e.hidden = e.lang !== lang);
  if (zh) document.querySelectorAll('[data-zh]').forEach(e => e.textContent=e.dataset.zh);
  for (const el of document.querySelectorAll('a[href]')) {
    if (/^(index|explorer|method|ego)\.html(#|$)/.test(el.getAttribute('href'))) {
      const dest = new URL(el.href);
      dest.searchParams.set('lang',lang);
      el.href=dest.href;
    }
  }
  const brand = '<a class="brand" href="'+home('')+'"><img alt="" src="mark.svg" width="28" height="26">Pyramid</a>';
  const item = (target, text) => '<a href="'+target+'">'+text+'</a>';
  const mast = document.getElementById('mast');
  mast.innerHTML = brand + '<nav>' +
    item(article || episode ? home('cases') : '#cases', t('Examples','案例')) +
    item(article || episode ? home('pipeline') : '#architecture', t('Architecture','平台结构')) +
    item(lab('datasets'),t('Explorer','实验数据')) +
    item(path('method.html'),t('Blog','技术博客')) +
    '</nav><div class="utility">' + item(repo,'GitHub ↗') +
    '<button id="language">' + t('中文','EN') + '</button></div>';
  document.getElementById('language').onclick = () => {
    const next = new URL(location.href);
    next.searchParams.set('lang',zh ? 'en' : 'zh');
    if (article && next.hash) next.hash = next.hash.slice(1).replace(/-en$/,'') + (zh ? '-en' : '');
    location.assign(next.href);
  };
  document.getElementById('end').innerHTML=brand + item(repo+'/blob/main/guides/data-sources.md',t('Data & credits','数据与致谢')) +
    item(repo+'/blob/main/CITATION.cff',t('Cite','引用')) + item(repo+'/blob/main/LICENSE',t('Code · MIT','代码 · MIT')) +
    item('https://github.com/pm1255','pm1255 ↗');
  window.publication = {zh,t,repo,lang,lab};
  const current = document.querySelector('article[lang="'+lang+'"]');
  const layerNames = {
    'layer-1': ['Layer 1 · Intake and orchestration','第一层 · 接入与编排'],
    'layer-2': ['Layer 2 · Conversion and source QA','第二层 · 转换与质检'],
    'layer-3-4': ['Layers 3–4 · Annotation and evidence release','第三、四层 · 标注与证据发布'],
    'layer-4': ['Layer 4 · Evidence audit and publication','第四层 · 标注证据审计与发布'],
    'branch': ['Separate branch · Ego2Robot replay','独立支路 · Ego2Robot 回放'],
    'layer-5': ['Layer 5 · Diversity and mixture experiments','第五层 · 多样性衡量与配比'],
    'all': ['Five-layer chain · Full evidence path','五层主链 · 全链路证据']
  };
  current?.querySelectorAll('section[data-layer]').forEach(section => {
    const labels = layerNames[section.dataset.layer];
    if (!labels || section.querySelector(':scope > .layer-badge')) return;
    const badge = document.createElement('p');
    badge.className = 'layer-badge';
    badge.textContent = labels[zh ? 1 : 0];
    section.prepend(badge);
  });
  document.querySelectorAll('body.episode section[data-layer]').forEach(section => {
    const labels = layerNames[section.dataset.layer];
    if (!labels || section.querySelector(':scope > .layer-badge')) return;
    const badge = document.createElement('p');
    badge.className = 'layer-badge';
    badge.textContent = labels[zh ? 1 : 0];
    section.prepend(badge);
  });
  if (!article) return;
  const headings = [...current.querySelectorAll('h2[id]')];
  const contents = document.createElement('aside');
  contents.className = 'contents';
  contents.innerHTML = '<b>'+t('In this article','本文目录')+'</b>'+headings.map(h=>item('#'+h.id,h.textContent)).join('');
  if (matchMedia('(max-width:920px)').matches) current.querySelector('header').after(contents);
  else current.before(contents);
  if(matchMedia('(max-width:920px)').matches) {
    const toggle = document.createElement('details');
    toggle.className='toc-toggle';
    toggle.innerHTML='<summary>'+t('Article contents','展开文章目录')+'</summary>';
    contents.before(toggle);
    toggle.append(contents);
    contents.querySelector('b').hidden=true;
  }
  const links = [...contents.querySelectorAll('a')];
  const track = () => {
    const section = headings.filter(h => h.getBoundingClientRect().top < 125).pop() || headings[0];
    links.forEach(a => a.classList.toggle('active',a.hash==='#'+section.id));
  };
  window.addEventListener('scroll',track,{passive:true});
  track();
  if (location.hash) {
    const target=location.hash.slice(1).replace(/-en$/,'')+(zh?'':'-en');
    document.getElementById(target)?.scrollIntoView();
  }
})();
