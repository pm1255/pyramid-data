(() => {
  'use strict';
  const url = new URL(location.href);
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
  if (!article && legacy.includes(url.hash.slice(1))) {
    location.replace(lab(url.hash === '#demo' ? 'annotation' : url.hash.slice(1)));
    return;
  }
  document.documentElement.lang = lang;
  document.title = article ? t('How a demonstration becomes a training example · Pyramid','一条演示如何成为训练样本 · Pyramid')
    : t('Pyramid · Open embodied data platform','Pyramid · 具身数据平台');
  document.querySelectorAll('article[lang]').forEach(e => e.hidden = e.lang !== lang);
  if (zh) document.querySelectorAll('[data-zh]').forEach(e => e.textContent=e.dataset.zh);
  for (const el of document.querySelectorAll('a[href]')) {
    if (/^(index|explorer|method)\.html(#|$)/.test(el.getAttribute('href'))) {
      const dest = new URL(el.href);
      dest.searchParams.set('lang',lang);
      el.href=dest.href;
    }
  }
  const brand = '<a class="brand" href="'+home('')+'"><img alt="" src="mark.svg" width="28" height="26">Pyramid</a>';
  const item = (target, text) => '<a href="'+target+'">'+text+'</a>';
  const mast = document.getElementById('mast');
  mast.innerHTML = brand + '<nav>' +
    item(article ? home('pipeline') : '#pipeline', t('Architecture','平台结构')) +
    item(lab('datasets'),t('Explorer','实验数据')) +
    item(path('method.html'),t('Technical article','技术博客')) +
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
  if (!article) return;
  const current = document.querySelector('article[lang="'+lang+'"]');
  const headings = [...current.querySelectorAll('h2[id]')];
  const contents = document.createElement('aside');
  contents.className = 'contents';
  contents.innerHTML = '<b>'+t('In this article','本文目录')+'</b>'+headings.map(h=>item('#'+h.id,h.textContent)).join('');
  current.before(contents);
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
