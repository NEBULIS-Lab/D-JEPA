/* Render data and method definitions directly into the document. */
(() => {
 const el=(tag,cls='',str='')=>{const e=document.createElement(tag);e.className=cls;e.textContent=str;return e};
 const btn=(label,fn)=>{const b=el('button','',label);b.type='button';b.addEventListener('click',fn);return b};
 const prefers=matchMedia('(prefers-reduced-motion: reduce)');
 function render(trigger){
  const label=trigger.getAttribute('aria-label').replace(/^Enlarge: /,''),id=trigger.dataset.drawing;
  return trigger.closest('.paper-artwork')?DJNative.diagram(id,label):DJNative.plot(id,label);
 }
 function animateMarks(svg){if(prefers.matches)return;
  for(const [i,m] of [...svg.querySelectorAll('.measure')].entries()){
   const a=m.tagName==='rect'&&Number(m.getAttribute('height'))>18;
   m.style.transformBox='fill-box';m.style.transformOrigin='center bottom';
   m.animate(a?[{opacity:.1,transform:'scaleY(.05)'},{opacity:1,transform:'scaleY(1)'}]:[{opacity:.08},{opacity:1}],{duration:530,delay:Math.min(275,i*17),fill:'backwards',easing:'ease-out'})
  }
 }
 function scene(svg,active){
  svg.toggleAttribute('data-focused',active>=0);
  for(const region of svg.querySelectorAll('[data-focus-step]'))region.classList.toggle('current',Number(region.dataset.focusStep)===active);
  for(const g of svg.querySelectorAll('[data-part]')){
   const n=Number(g.dataset.part);g.classList.toggle('lit',active===n&&n>=0);g.classList.toggle('rest',active>=0&&n>=0&&n!==active);
  }
  for(const [i,g] of [...svg.querySelectorAll('[data-stage]')].entries()){
   g.classList.toggle('lit',i===active);g.classList.toggle('rest',active>=0&&i!==active);
  }
 }
 function trace(svg,select=()=>{},finish=()=>{}){
  const n=svg.querySelectorAll('[data-stage]').length;let i=0,timer,deadline,remaining,paused=false,finished=false;
  const stop=()=>{clearTimeout(timer);finished=true;svg.removeAttribute('data-held');scene(svg,-1);select(-1);finish()};
  const arm=()=>{deadline=performance.now()+remaining;timer=setTimeout(next,remaining)};
  const next=()=>{if(i>=n){stop();return}scene(svg,i);select(i++);remaining=2750;arm()};
  stop.toggle=()=>{if(finished||!n)return false;paused=!paused;svg.toggleAttribute('data-held',paused);
   if(paused){clearTimeout(timer);remaining=Math.max(0,deadline-performance.now())}else arm();return paused};
  if(!prefers.matches){if(!n)animateMarks(svg);else next()}
  return stop;
 }
 const dlg=el('dialog','vector-dialog'),head=el('div','vector-head'),title=el('h2'),tools=el('div','vector-tools'),nav=el('div','vector-steps'),view=el('div','vector-scroll'),frame=el('div','vector-frame');
 title.id='vector-view-title';dlg.setAttribute('aria-labelledby',title.id);dlg.id='drawing-viewer';head.append(title,tools);view.append(frame);dlg.append(head,nav,view);document.body.append(dlg);
 const readout=el('output','vector-readout'),picker=el('div','vector-picker');let marks=[],at=-1;
 function mark(i){if(!marks.length)return;marks[at]?.classList.remove('inspected');at=(i+marks.length)%marks.length;marks[at].classList.add('inspected');readout.textContent=marks[at].querySelector('title').textContent}
 const prev=btn('‹',()=>mark(at-1)),next=btn('›',()=>mark(at+1));prev.setAttribute('aria-label','Previous data mark');next.setAttribute('aria-label','Next data mark');readout.setAttribute('aria-live','polite');picker.append(prev,readout,next);dlg.append(picker);
 frame.addEventListener('pointerover',e=>{const m=e.target.closest('.measure');if(m&&marks.includes(m))mark(marks.indexOf(m))});
 dlg.addEventListener('keydown',e=>{if(marks.length&&['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();mark(at+(e.key==='ArrowLeft'?-1:1))}});
 let trigger,svg,zoom=1,stop=()=>{};
 function scale(){if(!svg||!dlg.open)return;const {width,height}=svg.viewBox.baseVal;const w=Math.min(view.clientWidth,(innerHeight*(innerWidth<650?.54:.65))*width/height);frame.style.width=Math.max(1,w*zoom)+'px';fit.textContent=zoom===1?'Fit':Math.round(100*zoom)+'% · Fit'}
 const fit=btn('Fit',()=>{zoom=1;scale();view.scrollTo(0,0)}),plus=btn('Zoom +',()=>{zoom=Math.min(6,zoom+.5);scale()}),close=btn('Close ×',()=>dlg.close());
 const state=i=>[...nav.children].forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
 const hold=btn('Pause',()=>{hold.textContent=stop.toggle?.()?'Resume':'Pause'});hold.hidden=true;
 const replay=btn('Replay',()=>{stop();hold.textContent='Pause';hold.hidden=!nav.childElementCount||prefers.matches;stop=trace(svg,state,()=>{hold.hidden=true})});tools.append(replay,hold,fit,plus,close);
 addEventListener('resize',scale);dlg.addEventListener('close',()=>{if(dlg.open)return;stop();frame.replaceChildren();svg=null;trigger?.focus({preventScroll:true})});
 dlg.addEventListener('click',e=>{if(e.target===dlg){const r=dlg.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dlg.close()}});
 function open(b){stop();hold.hidden=true;trigger=b;svg=render(b);frame.replaceChildren(svg);nav.replaceChildren();marks=[...svg.querySelectorAll(".measure")];at=-1;picker.hidden=!marks.length;if(marks.length)mark(0);const f=b.closest('figure');title.textContent=(f.querySelector('figcaption strong')||f.querySelector('figcaption')).textContent;
  const stages=[...svg.querySelectorAll('[data-stage]')];stages.forEach((g,i)=>nav.append(btn(g.dataset.stage,()=>{stop();scene(svg,i);state(i)})));
  if(stages.length)nav.append(btn('Full diagram',()=>{stop();scene(svg,-1);state(stages.length)}));
  replay.hidden=prefers.matches;zoom=1;dlg.showModal();scale();state(stages.length);close.focus({preventScroll:true});
 }
 const timers=new WeakMap(),seen=new WeakSet();
 const observer='IntersectionObserver' in window?new IntersectionObserver(entries=>{for(const e of entries){const b=e.target;if(e.intersectionRatio>=.30&&!seen.has(b)){seen.add(b);timers.set(b,trace(b.firstElementChild))}else if(!e.isIntersecting){timers.get(b)?.();timers.delete(b)}}},{threshold:[0,.30]}):null;
 for(const b of document.querySelectorAll('.native-open')){b.setAttribute('aria-controls',dlg.id);b.append(render(b));b.addEventListener('click',()=>open(b));observer?.observe(b)}
})();
