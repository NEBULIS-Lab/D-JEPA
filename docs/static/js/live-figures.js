/* SVG glyphs, hatches and clip IDs are local to each drawing. */
(() => {
  const topics = {
    overview: [['Candidate futures',0,0,.29,.45],['Distance mismatch',.29,0,.475,.45],['Aligned choice',.765,0,.235,.45],['Task coverage',0,.46,1,.54]],
    alignment: [['Candidate set',0,0,.67,.235],['Predictor adaptation',0,.24,.30,.76],['Relational alignment',.305,.24,.365,.76],['Set interaction',.68,0,.32,1]],
    composition: [['Ordinal evidence',0,0,.49,.51],['Set interaction',.50,0,.50,.78],['Calibrated composition',0,.79,1,.21],['Aligned order',0,.51,.49,.27]],
    representation: [['Temporal transport',0,0,.518,1],['Ordinal realization',.525,0,.475,1]]
  };
  // Trace short existing connectors, in fractional paper coordinates, not
  // synthetic trajectories. The final frame is always the unmarked artwork.
  const traces = {
    'Candidate futures': [[.134,.100],[.171,.100]],
    'Distance mismatch': [[.576,.317],[.611,.269]],
    'Aligned choice': [[.827,.148],[.878,.148]],
    'Predictor adaptation': [[.147,.449],[.147,.478],[.147,.533]],
    'Relational alignment': [[.573,.569],[.573,.623]],
    'Calibrated composition': [[.339,.926],[.432,.926]],
    'Aligned order': [[.514,.671],[.484,.671]],
    'Temporal transport': [[.192,.886],[.262,.886]],
    'Ordinal realization': [[.594,.655],[.594,.692],[.679,.692],[.679,.782]]
  };
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  function el(tag, cls='', label='') {
    const n=document.createElement(tag); n.className=cls;n.textContent=label;return n;
  }
  function button(label,fn){const b=el('button','',label);b.type='button';b.onclick=fn;return b;}
  const cache=new Map();
  function source(url){
    if(!cache.has(url)) cache.set(url,fetch(url).then(r=>{
      if(!r.ok)throw Error('Unavailable');return r.text();
    }).then(s=>{
      const svg=new DOMParser().parseFromString(s,'image/svg+xml').documentElement;
      if(svg.localName!=='svg')throw Error('Invalid SVG');return svg;
    }).catch(err=>{cache.delete(url);throw err;}));
    return cache.get(url);
  }
  async function draw(host,url,alt,steps){
    const svg=document.importNode(await source(url),true);
    const shadow=host.attachShadow({mode:'open'}),style=el('style');
    style.textContent=':host{display:block;width:100%;line-height:0;background:white}:host>svg{display:block;width:100%;height:auto;background:white}';
    svg.setAttribute('role','img');svg.setAttribute('aria-label',alt);
    shadow.append(style,svg);
    let timer,overlay,trace;
    function stop(){clearTimeout(timer);overlay?.remove();trace?.remove();overlay=null;}
    function focus(i){
      stop();if(!steps||i<0||i>=steps.length)return;
      const [,x,y,w,h]=steps[i],{width:W,height:H}=svg.viewBox.baseVal;
      overlay=document.createElementNS(svg.namespaceURI,'path');
      overlay.setAttribute('d',`M0 0H${W}V${H}H0Z M${x*W} ${y*H}h${w*W}v${h*H}h-${w*W}Z`);
      overlay.setAttribute('fill-rule','evenodd');overlay.setAttribute('fill','#faf8fc');
      overlay.setAttribute('opacity','.78');svg.append(overlay);
      if(!reduce.matches){
        overlay.animate([{opacity:0},{opacity:.78}],{duration:320});
        const pts=traces[steps[i][0]];
        if(pts){
          trace=document.createElementNS(svg.namespaceURI,'path');
          trace.setAttribute('d',pts.map(([a,b],j)=>(j?'L':'M')+(a*W)+' '+(b*H)).join(' '));
          trace.setAttribute('fill','none');trace.setAttribute('stroke','#8851a7');
          trace.setAttribute('stroke-width',String(W*.004));trace.setAttribute('stroke-linecap','round');
          trace.setAttribute('pathLength','1');trace.setAttribute('stroke-dasharray','1');
          svg.append(trace);trace.animate([{strokeDashoffset:1},{strokeDashoffset:0}],{duration:850,easing:'ease-out'});
        }
      }
    }
    function play(update=()=>{}){
      stop();if(reduce.matches){update(-1);return;}
      if(steps){
        const next=i=>{focus(i);update(i);if(i<steps.length)timer=setTimeout(()=>next(i+1),1450);};
        next(0);return;
      }
      const marks=[...svg.querySelectorAll('g[id^="axes_"] > g, g[id^="axes_"] > image')].filter(g=>
        /^(PathCollection|LineCollection|PolyCollection|QuadMesh|PolyQuadMesh|AxesImage|image|matplotlib\.collections|line2d)/.test(g.id) ||
        (/^patch_/.test(g.id)&&g.firstElementChild?.hasAttribute('clip-path')));
      marks.push(...svg.querySelectorAll('[data-field="cells"]'));
      for(const [i,g] of marks.entries()){
        g.getAnimations().forEach(a=>a.cancel());
        g.animate([{opacity:0,clipPath:'inset(0 100% 0 0)'},{opacity:1,clipPath:'inset(0 0% 0 0)'}],
          {duration:680,delay:Math.min(i*48,320),easing:'ease-out',fill:'backwards'});
      }
    }
    return {focus,play,stop};
  }
  const dlg=el('dialog','vector-dialog'),title=el('h2'),tools=el('div','vector-tools');
  title.id='vector-view-title';dlg.setAttribute('aria-labelledby',title.id);
  const view=el('div','vector-scroll'),nav=el('div','vector-steps'),head=el('div','vector-head');
  let active,frame,trigger,generation=0,scale=1,base=0;
  function zoom(z){
    scale=Math.max(1,Math.min(6,z));frame.style.width=(base*scale)+'px';
    fit.textContent=scale===1?'Fit':Math.round(scale*100)+'% · Fit';
    view.scrollTo(0,0);
  }
  const fit=button('Fit',()=>zoom(1)),more=button('Zoom +',()=>zoom(scale+.5));
  const sync=i=>Array.from(nav.children).forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
  tools.append(button('Replay',()=>active?.play(sync)),fit,more,button('Close ×',()=>dlg.close()));
  head.append(title,tools);dlg.append(head,nav,view);document.body.append(dlg);
  dlg.addEventListener('close',()=>{generation++;active?.stop();active=null;view.replaceChildren();trigger?.focus({preventScroll:true});});
  dlg.addEventListener('click',e=>{if(e.target===dlg){const r=dlg.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dlg.close();}});
  async function inspect(link,img,steps){
    const id=++generation;trigger=link;
    const fig=link.closest('figure');title.textContent=(fig.querySelector('figcaption strong')||fig.querySelector('figcaption')).textContent;
    nav.replaceChildren();frame=el('div','vector-frame');const stage=el('div');frame.append(stage);
    view.replaceChildren(frame);dlg.showModal();tools.lastChild.focus();
    base=Math.min(view.clientWidth,innerHeight*.6*img.width/img.height)||view.clientWidth;zoom(1);
    try{
      const drawing=await draw(stage,link.href,img.alt,steps);
      if(id!==generation)return;active=drawing;
      steps?.forEach(([label],i)=>nav.append(button(label,()=>{active.focus(i);sync(i);})));
      if(steps)nav.append(button('Full diagram',()=>{active.stop();sync(steps.length);}));
      sync(steps?.length??-1);
    }catch{const a=el('a','','Open full-size drawing');a.href=link.href;stage.append(a);}
  }
  const load=new IntersectionObserver(entries=>entries.forEach(async e=>{
    if(!e.isIntersecting)return;const link=e.target;load.unobserve(link);
    const img=link.querySelector('img'),host=el('span','vector-drawing');
    try{const drawing=await draw(host,link.href,img.alt,topics[link.closest('figure').dataset.figure]);
      img.replaceWith(host);drawing.play();
    }catch{/* The static SVG remains a usable fallback. */}
  }),{threshold:.1});
  for(const link of document.querySelectorAll('.paper-artwork>a,.figure-strip figure>a,.diagnostic-panel>a')){
    const img=link.querySelector('img');if(!img||!link.href.endsWith('.svg'))continue;
    const info={alt:img.alt,width:Number(img.getAttribute('width')),height:Number(img.getAttribute('height'))};
    const steps=topics[link.closest('figure').dataset.figure];
    link.setAttribute('aria-haspopup','dialog');link.setAttribute('aria-label','Enlarge: '+img.alt);
    link.addEventListener('click',e=>{if(e.metaKey||e.ctrlKey||e.shiftKey||e.altKey||location.protocol==='file:')return;
      e.preventDefault();inspect(link,info,steps);});
    load.observe(link);
  }
})();
