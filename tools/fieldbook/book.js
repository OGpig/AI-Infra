(() => {
  'use strict';
  history.scrollRestoration = 'manual';
  const $ = s => document.querySelector(s);
  const all = s => Array.from(document.querySelectorAll(s));
  const side = $('#side'), search = $('#search'), hits = $('#hits'), panel = $('#contents');
  const nav = $('nav'), mobile = matchMedia('(max-width:945px)');
  const entries = all('article header, article section').map(element => {
    const id = element.id || element.parentNode.id;
    const toc = nav.querySelector('a[href="#'+id+'"]');
    const num = id.slice(1,3);
    const title = element.querySelector('h2').textContent;
    const label = id.startsWith('q') ? id.slice(1).replace('-','.') : num;
    const content = (element.querySelector('.answer') || element).textContent.replace(/\s+/g,' ');
    return {id, label, element, title, toc, num, content, key:(label+' '+title+' '+content).toLowerCase()};
  });
  const menu = open => {
    const state = mobile.matches && open;
    document.body.classList.toggle('menu',state);
    $('#show').setAttribute('aria-expanded',state);
    $('#reader').inert = state;
  };
  $('#show').onclick = () => {menu(true); search.focus()};
  $('#hide').onclick = $('#shade').onclick = () => menu(false);
  mobile.addEventListener('change', () => menu(false));
  side.addEventListener('click', e => {
    if(e.target.closest('a')) menu(false);
  });

  function filter() {
    const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
    hits.replaceChildren();
    panel.scrollTop = 0;
    nav.hidden = !!terms.length;
    hits.hidden = !terms.length;
    if (!terms.length) return;
    const results = entries.filter(e => terms.every(t => e.key.includes(t)));
    const caption = document.createElement('div');
    caption.className = 'group';
    caption.textContent = results.length ? results.length+' 处匹配' : '未找到结果，试试「解码」或「mlock」';
    hits.append(caption);
    for(const {id,label,title,content} of results) {
      const a = document.createElement('a');
      a.href = '#'+id;
      a.textContent = label+'  '+title;
      const span = document.createElement('span');
      const text = content.toLowerCase(), term = terms.find(t => text.includes(t));
      if(term) {
        const offset = text.indexOf(term), start = Math.max(0,offset-14);
        const mark = document.createElement('mark');
        mark.textContent = content.slice(offset,offset+term.length);
        span.append((start?'…':'')+content.slice(start,offset), mark, content.slice(offset+term.length,offset+term.length+36)+'…');
      } else span.textContent = content.slice(0,42)+'…';
      a.append(span); hits.append(a);
    }
  }
  search.oninput = filter;
  document.addEventListener('keydown',e => {
    if(e.key==='/' && !e.ctrlKey && !e.metaKey && !e.altKey && !e.target.matches('input,textarea')) {
      e.preventDefault(); menu(true); search.focus(); search.select();
    } else if(e.key==='Escape') {
      if(search.value){search.value='';filter()}
      else {search.blur();menu(false)}
    } else if(e.key==='Enter' && e.target===search && !e.isComposing) hits.querySelector('a')?.click();
  });
  for(const pre of all('pre')){
    const wrap = document.createElement('div'), cap = document.createElement('div'), button = document.createElement('button');
    wrap.className='listing'; cap.className='cap';
    cap.textContent=(pre.firstElementChild?.className.replace('language-','')||'text').toUpperCase();
    button.textContent='复制';
    button.onclick=async()=>{
      try {await navigator.clipboard.writeText(pre.textContent);button.textContent='已复制'}
      catch {
        const range = document.createRange();range.selectNodeContents(pre);
        getSelection().removeAllRanges(); getSelection().addRange(range);
        button.textContent='已选中，请手动复制';
      }
      setTimeout(()=>button.textContent='复制',2200);
    };
    cap.append(button);pre.before(wrap);wrap.append(cap,pre);
  }
  $('#print').onclick=()=>window.print();
  $('#font').onclick=()=>{
    const item = current?.element, before = item?.getBoundingClientRect().top;
    const big = document.body.classList.toggle('large');
    $('#font').setAttribute('aria-pressed',big);
    if(item)scrollBy(0,item.getBoundingClientRect().top-before);
    update();
  };
  let current, scheduled=false;
  function update() {
    scheduled=false;
    const pos = scrollY, max=document.documentElement.scrollHeight-innerHeight;
    $('#progress').style.width=Math.min(100,100*pos/Math.max(max,1))+'%';
    let active;
    for(const item of entries){
      if(item.element.getBoundingClientRect().top>105)break;
      active=item;
    }
    if(active===current)return;
    current?.toc.removeAttribute('aria-current');
    current=active;
    const crumb=$('#crumb');
    crumb.textContent = active ? active.label+'   /   '+active.title : '阅读指南';
    crumb.href = active ? '#'+active.id : '#top';
    if(!active)return;
    active.toc.setAttribute('aria-current','location');
    const group=active.toc.closest('details');
    group.open=true;
    if(!nav.hidden && !mobile.matches && !panel.matches(':hover')){
      const rect=active.toc.getBoundingClientRect(), box=panel.getBoundingClientRect();
      if(rect.bottom>box.bottom || rect.top<box.top)panel.scrollTop+=rect.top-box.top-75;
    }
  }
  function schedule(){if(!scheduled){scheduled=true;requestAnimationFrame(update)}}
  window.addEventListener('scroll',schedule,{passive:true});
  window.addEventListener('resize',schedule);
  window.addEventListener('load',()=>{
    const target=document.getElementById(location.hash.slice(1));
    requestAnimationFrame(()=>{
      if(target)target.scrollIntoView();
      update();
    });
  });
  update();
})();
