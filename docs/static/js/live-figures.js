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
 function scene(svg,active,elapsed=0){
  svg.toggleAttribute('data-focused',active>=0);
  svg.style.setProperty('--seek',elapsed+'ms');
  for(const part of svg.querySelectorAll('[data-cue]'))
   part.classList.toggle('active-cue',Number(part.dataset.cue)===active);
  for(const region of svg.querySelectorAll('[data-focus-step]'))
   region.classList.toggle('current',Number(region.dataset.focusStep)===active);
 }
 // Each operation has its own dwell. The same clock drives the mask, the
 // animated paths and the step picker, including when a preview is enlarged.
 function trace(svg,select=()=>{},finish=()=>{},position={}){
  const stages=[...svg.querySelectorAll('[data-stage]')];
  let i=position.index??0,timer,deadline,remaining,paused=false,blocked=false,finished=false;
  const stop=()=>{
   clearTimeout(timer);finished=true;svg.removeAttribute('data-held');
   scene(svg,-1);select(-1);finish();
  };
  const arm=()=>{deadline=performance.now()+remaining;timer=setTimeout(()=>show(i+1),remaining)};
  function show(index,elapsed=0){
   if(index>=stages.length){stop();return}
   i=index;remaining=Number(stages[i].dataset.dwell)-elapsed;
   scene(svg,i,elapsed);select(i);arm();
  }
  function sync(){
   if(finished||!stages.length)return;
   const freeze=paused||blocked;
   if(svg.hasAttribute('data-held')===freeze)return;
   svg.toggleAttribute('data-held',freeze);
   if(freeze){clearTimeout(timer);remaining=Math.max(0,deadline-performance.now())}
   else arm();
  }
  stop.toggle=()=>{paused=!paused;sync();return paused};
  stop.block=value=>{blocked=value;sync()};
  stop.position=()=>{
   if(finished||!stages.length)return;
   const left=paused||blocked?remaining:Math.max(0,deadline-performance.now());
   return {index:i,elapsed:Number(stages[i].dataset.dwell)-left};
  };
  if(!prefers.matches){
   if(stages.length)show(i,position.elapsed);
   else animateMarks(svg);
  }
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
 function run(position){
  stop();hold.textContent='Pause';hold.hidden=!nav.childElementCount||prefers.matches;
  stop=trace(svg,i=>state(i<0?nav.childElementCount-1:i),()=>{hold.hidden=true},position);
 }
 const replay=btn('Replay',()=>run());tools.append(replay,hold,fit,plus,close);
 addEventListener('resize',scale);dlg.addEventListener('close',()=>{if(dlg.open)return;stop();frame.replaceChildren();svg=null;trigger?.focus({preventScroll:true})});
 dlg.addEventListener('click',e=>{if(e.target===dlg){const r=dlg.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dlg.close()}});
 function open(b){stop();hold.hidden=true;trigger=b;svg=render(b);frame.replaceChildren(svg);nav.replaceChildren();marks=[...svg.querySelectorAll(".measure")];at=-1;picker.hidden=!marks.length;if(marks.length)mark(0);const f=b.closest('figure');title.textContent=(f.querySelector('figcaption strong')||f.querySelector('figcaption')).textContent;
  const stages=[...svg.querySelectorAll('[data-stage]')];stages.forEach((g,i)=>nav.append(btn(g.dataset.stage,()=>{stop();scene(svg,i);state(i)})));
  if(stages.length)nav.append(btn('Full diagram',()=>{stop();scene(svg,-1);state(stages.length)}));
  replay.hidden=prefers.matches;zoom=1;dlg.showModal();scale();state(stages.length);close.focus({preventScroll:true});
  visibility();
  if(stages.length&&!prefers.matches){
   const position=previews.get(b)?.position();
   if(position||!previews.has(b))run(position);
  }
 }
 const previews=new Map(),visible=new Set();
 function visibility(){
  for(const [b,player] of previews)
   player.block(!visible.has(b)||document.hidden||dlg.open);
  stop.block?.(document.hidden);
  if(!dlg.open&& !document.hidden&&!prefers.matches){
   for(const b of visible){
    if(previews.has(b))continue;
    const sibling=b.closest('.method-pair')?.querySelector('.native-open');
    if(sibling&&sibling!==b&&visible.has(sibling)&&previews.get(sibling)?.position())continue;
    previews.set(b,trace(b.firstElementChild,undefined,()=>queueMicrotask(visibility)));
   }
  }
 }
 document.addEventListener('visibilitychange',visibility);
 dlg.addEventListener('close',visibility);
 prefers.addEventListener('change',()=>{
  if(prefers.matches){
   for(const player of previews.values())player();
   previews.clear();stop();hold.hidden=true;
  }
  replay.hidden=prefers.matches;visibility();
 });
 const observer='IntersectionObserver' in window?new IntersectionObserver(entries=>{
  for(const e of entries){
   if(e.intersectionRatio>=.30)visible.add(e.target);
   else if(!e.isIntersecting)visible.delete(e.target);
  }
  visibility();
 },{threshold:[0,.30]}):null;
 for(const b of document.querySelectorAll('.native-open')){
  b.setAttribute('aria-controls',dlg.id);b.append(render(b));
  b.addEventListener('click',()=>open(b));observer?.observe(b);
 }
})();
