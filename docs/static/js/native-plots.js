/* Data marks share the paper's observations, units, encodings and interval endpoints. */
(() => {
 const D=window.DJMeasurements, ns='http://www.w3.org/2000/svg';
 const E=(p,t,a={},s)=>{const n=document.createElementNS(ns,t);for(const [k,v] of Object.entries(a))n.setAttribute(k,v);if(s!=null)n.textContent=s;if(p)p.append(n);return n};
 const tx=(p,x,y,s,z=12,anchor='middle',extra={})=>E(p,'text',{x,y,'text-anchor':anchor,'dominant-baseline':'middle','font-size':z,...extra},s);
 const ln=(p,x1,y1,x2,y2,stroke='var(--axis)',w=1,extra={})=>E(p,'line',{x1,y1,x2,y2,stroke,'stroke-width':w,...extra});
 const box=(p,x,y,w,h,fill,extra={})=>E(p,'rect',{x,y,width:w,height:h,fill,...extra});
 const dot=(p,x,y,r,fill,extra={})=>E(p,'circle',{cx:x,cy:y,r,fill,...extra});
 const pal=['var(--td)','var(--lewm)','var(--ours)'],red='var(--fail)',ink='var(--ink)',v=D;
 const tip=(p,s)=>{E(p,'title',{},s);p.classList.add('measure');return p};
 const uniq=a=>[...new Set(a)], f=(n,k=2)=>Number(n).toFixed(k), str=n=>Number(n.toFixed(2)).toString();
 const rows=k=>D[k]?.rows?.map(a=>Object.fromEntries(D[k].cols.map((h,i)=>[h,a[i]])))||[];
 function plot(id,alt){
 const s=E(null,'svg',{viewBox:'0 0 300 255',class:'native-plot',role:'img','aria-label':alt});E(s,'title',{},alt);
 const r=rows(id), l=70,t=36,b=204,rr=280,W=rr-l,H=b-t;
 let X,Y;
 function axes(xmin,xmax,ymin,ymax,xt=[],yt=[],xl='',yl='',left=true){
   X=n=>l+(n-xmin)/(xmax-xmin)*W;Y=n=>b-(n-ymin)/(ymax-ymin)*H;
   ln(s,l,b,rr,b);if(left)ln(s,l,t,l,b);
   for(const val of xt){let [n,a]=Array.isArray(val)?val:[val,str(val)];ln(s,X(n),b,X(n),b+4);tx(s,X(n),b+15,a)}
   for(const val of yt){let [n,a]=Array.isArray(val)?val:[val,str(val)];if(left)ln(s,l-3,Y(n),l,Y(n));tx(s,l-6,Y(n),a,12,'end')}
   tx(s,(l+rr)/2,244,xl,14);if(yl)tx(s,16,(b+t)/2,yl,14,'middle',{transform:'rotate(-90 16 '+(b+t)/2+')'});
 }
 function bar(x,a,width,color,label){return tip(box(s,X(x-width/2),Y(a),X(x+width/2)-X(x-width/2),Y(0)-Y(a),color),label)}
 function path(points,col,extra={}){return E(s,'polyline',{points:points.map(([x,y])=>[X(x),Y(y)].join(',')).join(' '),fill:'none',stroke:col,'stroke-width':2,...extra})}
 function legend(items){const step=260/items.length;items.forEach(([label,col],i)=>{ln(s,20+i*step,16,34+i*step,16,col,3);tx(s,38+i*step,16,label,11,'start')})}
 function mat(labels,headers,vals,formatter,caption,split=false){
  const x=91,y=46,cw=60,ch=split?27:Math.min(40,160/labels.length);
  headers.forEach((h,j)=>tx(s,x+(j+.5)*cw,24,h,13));
  vals.forEach((row,i)=>{const yy=y+i*ch+(split?(i>=2?38:12):0);
   tx(s,x-6,yy+ch/2,labels[i],13,'end');
   row.forEach((value,j)=>{let g=E(s,'g');tip(g,labels[i]+' · '+headers[j]+': '+formatter(value));box(g,x+j*cw,yy,cw-2,ch-1,'var(--ours)',{opacity:split?.11+.45*value:.08+.45*value/100});tx(g,x+(j+.5)*cw,yy+ch/2,formatter(value),14,'middle',{'font-weight':j===1?650:450})})
  });if(split){tx(s,19,44,'Within-start',11,'start');tx(s,19,123,'Pooled',11,'start')}if(caption)tx(s,180,232,caption,14)
 }
 const names=['Clean','Blur','Noise','Dark','Object','Goal','Pusher'];
 if(id==='decision_local_ranking_a'){
  axes(0,.26,-.5,1.6,[0,.1,.2],[[1,'A: fail'],[0,'B: success']],'','','');
  D.pair.forEach((o,i)=>{const x=X(+o.rms_distance),y=Y(1-i),col=i?pal[2]:red,g=tip(E(s,'g'),o.label+': '+o.rms_distance);ln(g,l,y,x,y,col,2.8);if(i)dot(g,x,y,5,col);else{ln(g,x-4,y-4,x+4,y+4,col,3);ln(g,x-4,y+4,x+4,y-4,col,3)}tx(g,x,y-15,f(o.rms_distance,4),14,'end')});
 }else if(id==='decision_local_ranking_b'){
  axes(-.8,.35,-.5,1.6,[-.8,-.4,0],[[1,'LeWM'],[0,'TD-JEPA']],'','',false);
  box(s,X(0),t,X(.35)-X(0),H,red,{opacity:.07});ln(s,X(0),t,X(0),b,red,1,{'stroke-dasharray':'3 3'});
  for(const [m,n,j] of D.gaps){tip(dot(s,X(n),Y((m==='LeWM'?1:0)+j),2.4,n>0?red:pal[2],{opacity:.73}),m+' · gap '+f(n,4))}
  D.margin_summary.forEach((o,i)=>{const y=Y(1-i);ln(s,X(o.q25),y,X(o.q75),y,ink,3.6);ln(s,X(o.median),y-4,X(o.median),y+4,'var(--paper)',2);tx(s,rr,y-26,o.failed_preferred+'/'+o.starts,13,'end',{fill:red})});
 }else if(id==='decision_local_ranking_c'){
  axes(-.5,2.5,0,64,[[0,'All 63'],[1,'Top 16'],[2,'Top 4']],[0,25,50]);legend([['LeWM',pal[1]],['TD-JEPA',pal[2]]]);
  D.pair_error_summary.forEach(o=>{const a=o.model==='LeWM',x=[63,16,4].indexOf(o.candidates)+(a?-.17:.17),v=o.mean_inversion_percent;bar(x,v,.30,a?pal[1]:pal[2],o.model+': '+f(v)+'% · '+o.mixed_starts+' mixed starts');tx(s,X(x),Y(v)-(a?17:8),f(v,1),11)});
 }else if(id==='decision_local_ranking_d'){
  const vv=['within_start_spearman_mean','pooled_spearman'].flatMap(metric=>['LeWM','TD-JEPA'].map(model=>['all_deployable','top_16','top_4'].map(scope=>D.marks.find(r=>r.metric===metric&&r.scope===scope&&r.model===model).value)));mat(['LeWM','TD-JEPA','LeWM','TD-JEPA'],['All 63','Top 16','Top 4'],vv,x=>f(x),'',true);
 }else if(['pusht_independent_success','reacher_formal_success','held_out_shape_success'].includes(id)){
  const grp=id.startsWith('held'),labs=grp?['I','T','Sq.','Avg.']:['TD','LeWM','Ours'];axes(-.5,labs.length-.5,0,grp?100:108,labs.map((a,i)=>[i,a]),[0,50,100],grp?'Held-out shape':'','Success (%)');
  if(grp)legend([['Native',pal[0]],['Fusion',pal[1]],['D-JEPA',pal[2]]]);
  for(const [i,o] of r.entries()){
   const j=grp?['frozen_native','calibrated_rank_fusion','d_jepa'].indexOf(o.method):i,x=grp?uniq(r.map(o=>o.group)).indexOf(o.group)+(j-1)*.24:i,a=grp?o.percent:o.value;
   bar(x,a,grp?.22:.62,pal[j],(o.label||o.method)+' · '+o.successes+'/'+o.n+' ('+f(a)+'%)'+(o.ci95?' · 95% interval '+o.ci95.map(v=>f(v)).join('–'):''));
   if(o.ci95){let [lo,hi]=o.ci95;ln(s,X(x),Y(lo),X(x),Y(hi),ink);for(const q of o.ci95)ln(s,X(x)-4,Y(q),X(x)+4,Y(q),ink)}
  }
 }else if(id==='appearance_success'||id==='multiple_predictive_geometries'){
  const a=id==='appearance_success';mat(a?names:['DINO','JEPA','Fusion','Ours'],a?['N','F','D']:['Low','Rate','High'],a?uniq(r.map(o=>o.group)).map(g=>['frozen_native','calibrated_rank_fusion','d_jepa'].map(m=>r.find(o=>o.group===g&&o.method===m).percent)):r.map(o=>[o.ci95[0],o.value,o.ci95[1]]),x=>f(x,a?0:1),'Success (%)');
 }else if(id==='alignment_ablation'||id==='deployment_latency'||id==='held_out_shape_pairs'||id==='appearance_pairs'){
  const a=id==='alignment_ablation',d=id==='deployment_latency',h=id==='held_out_shape_pairs',labs=a?['Plasticity','Relations','Combined']:d?['Relations','Combined','Ordinal']:h?['I','Small T','Square']:names;
  axes(a?72:h?-13:0,a?96:d?60:h?28:17,-.5,r.length-.5,a?[72,84,96]:d?[0,30,60]:h?[-10,0,20]:[0,6,12],labs.map((z,i)=>[r.length-i-1,z]),a?'Success (%)':d?'Latency (ms)':h?'Paired starts':'Net gains','',false);
  if(h){legend([['Loss',red],['Gain',pal[2]]]);ln(s,X(0),t,X(0),b)}
  r.forEach((o,i)=>{const y=Y(r.length-i-1),g=tip(E(s,'g'),labs[i]+': '+(o.ci95?f(o.value)+'% · 95% interval '+o.ci95.map(x=>f(x)).join('–'):d?f(o.value)+' ms':o.gains+' gains / '+o.losses+' losses')),col=i===0?'var(--soft)':pal[2];
   if(a){ln(g,X(o.ci95[0]),y,X(o.ci95[1]),y,col,3);o.ci95.forEach(v=>ln(g,X(v),y-4,X(v),y+4,col,1.5));dot(g,X(o.value),y,5,col)}
   else if(d)box(g,l,y-6,X(o.value)-l,12,col);
   else if(h){box(g,X(-o.losses),y-8,X(0)-X(-o.losses),16,red);box(g,X(0),y-8,X(o.gains)-X(0),16,pal[2]);tx(g,X(-o.losses)-3,y,o.losses,12,'end');tx(g,X(o.gains)+3,y,o.gains,12,'start')}
   else{let n=o.gains-o.losses;ln(g,l,y,X(n),y,'var(--soft)',3);dot(g,X(n),y,4,pal[2]);tx(g,X(n)+6,y,'+'+n,12,'start')}
   if(a||d)tx(g,rr,y-12,f(o.value,1),12,'end')
  });
 }else if(['granular_threshold_success','candidate_budget','ordinal_recovery'].includes(id)){
  const gr=id.startsWith('granular'),bu=id==='candidate_budget',ms=uniq(r.map(o=>o.method));
  axes(gr?.05:0,gr?.25:bu?65:62,0,gr?70:104,gr?[.06,.18,.24]:bu?[8,16,32,63]:[0,32,62],gr?[0,35,70]:[0,50,100],gr?'Chamfer threshold':bu?'Candidate budget':'Rank error',bu||gr?'Success (%)':'Recovered (%)');
  if(gr)[.12,.18].forEach(v=>ln(s,X(v),t,X(v),b,'var(--line)',1,{'stroke-dasharray':'4 3'}));
  let legs=[];ms.forEach((m,i)=>{const a=r.filter(o=>o.method===m),c=m==='LeWM'?pal[1]:m==='TD-JEPA'||i===0&&!bu?pal[0]:pal[2],pts=a.map(o=>[gr?o.threshold:bu?o.candidate_budget:o.max_rank_error,gr?100*o.successes/o.n:bu?o.mean_percent:o.cumulative_percent]);legs.push([gr?(i?'D-JEPA':'DINO-WM'):m.replace(' native distance',''),c]);
   if(bu){const ar=[...a.map(o=>[o.candidate_budget,o.min_percent]),...a.slice().reverse().map(o=>[o.candidate_budget,o.max_percent])];E(s,'polygon',{points:ar.map(([x,y])=>X(x)+','+Y(y)).join(' '),fill:c,opacity:.16})}
   let st=(!bu&&!gr)?pts.flatMap(([x,y],j)=>j?[[x,pts[j-1][1]],[x,y]]:[[x,y]]):pts;tip(path(st,c,{'stroke-dasharray':(!gr&&c!==pal[2])?'5 3':'none'}),m);
   pts.forEach(([x,y],i)=>tip(dot(s,X(x),Y(y),bu||gr?3:1.5,c),m+' · '+str(x)+': '+f(y)+'%'+(bu?' · seed range '+f(a[i].min_percent)+'–'+f(a[i].max_percent):'')))
  });legend(legs);
 }else if(id==='granular_paired_cost'||id==='latent_geometry'){
  const g=id.startsWith('granular'),lims=a=>{let mn=Math.floor(Math.min(...a)),mx=Math.ceil(Math.max(...a));return [mn,mx]};
  let xx=g?[0,Math.max(...r.flatMap(o=>[o.baseline,o.ours]))*1.06]:lims(r.flatMap(o=>[o.before_x,o.after_x,o.goal_x])),yy=g?xx:lims(r.flatMap(o=>[o.before_y,o.after_y,o.goal_y]));
  if(!g){const dx=Math.max(xx[1]-xx[0],(yy[1]-yy[0])*W/H);const mid=(xx[1]+xx[0])/2,ym=(yy[1]+yy[0])/2;xx=[mid-dx/2,mid+dx/2];yy=[ym-dx/2*H/W,ym+dx/2*H/W]}
  let ticks=([a,b])=>Array.from({length:3},(_,i)=>[a+i*(b-a)/2,str(a+i*(b-a)/2)]);axes(...xx,...yy,ticks(xx),ticks(yy),g?'DINO-WM cost':'Shared PC 1',g?'D-JEPA cost':'Shared PC 2');
  if(g){ln(s,l,b,rr,t,'var(--axis)',1,{'stroke-dasharray':'4 3'});r.forEach(o=>tip(dot(s,X(o.baseline),Y(o.ours),3.1,pal[2],{opacity:.8}),o.start_id+' · '+f(o.baseline,4)+' → '+f(o.ours,4)))}
  else{r.forEach(o=>{if(o.learned_rank<=8||o.baseline_selected)ln(s,X(o.before_x),Y(o.before_y),X(o.after_x),Y(o.after_y),'var(--axis)',1);tip(box(s,X(o.before_x)-2,Y(o.before_y)-2,4,4,o.baseline_selected?pal[0]:'none',{stroke:pal[0]}),'Before · candidate '+o.candidate_id);tip(dot(s,X(o.after_x),Y(o.after_y),2.6,pal[2],{opacity:.75}),'After · candidate '+o.candidate_id)});const a=r.find(o=>o.ours_selected);tx(s,X(a.after_x),Y(a.after_y),'★',17);tx(s,X(r[0].goal_x),Y(r[0].goal_y),'+',18)}
 }else if(id==='temporal_transport'){
  const cap=D[id].color_limits[1],x=74,y=30,w=149,h=177;
  r.forEach(o=>{const v=o.mean_signed_coefficient;tip(box(s,x+(o.future_step-1)*w/5,y+(o.learned_rank-1)*h/63,w/5+.05,h/63+.05,v<0?pal[2]:'var(--soft)',{opacity:Math.abs(v)/cap}),'Rank '+o.learned_rank+' · step '+o.future_step+': '+v.toExponential(4))});
  [1,32,63].forEach(n=>tx(s,x-6,y+(n-.5)*h/63,n,12,'end'));[1,3,5].forEach(n=>tx(s,x+(n-.5)*w/5,222,n));tx(s,145,245,'Future step',14);tx(s,19,123,'Learned rank',14,'middle',{transform:'rotate(-90 19 123)'});
  for(let i=0;i<60;i++)box(s,237,y+i*h/60,9,h/60+.12,i<30?'var(--soft)':pal[2],{opacity:Math.abs(i-29.5)/30});
  [.0006,0,-.0006].forEach(v=>tx(s,250,y+h*(1-v/cap)/2,Math.round(v*10000),11,'start'));tx(s,252,15,'×10⁻⁴',12);
 }else throw Error('Unknown plot '+id);
 return s;
 }
 window.DJNative={E,tx,ln,box,dot,plot};
})();
