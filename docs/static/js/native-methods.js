/* Paper-layout schematics. Boxes, tokens, paths and functions below are DOM
   primitives. Images are small individual observation crops, never diagram layers. */
(() => {
 const {E,tx,ln,box,dot}=DJNative;
 let serial=0;
 const ink='var(--ink)',accent='var(--ours)',gold='var(--gold)',green='var(--good)',axis='var(--axis)',blue='var(--blue)';
 function diagram(id,alt){
  const dims={overview:[810,544],alignment:[860,530],composition:[703,550],representation:[850,345]};
  const [w,h]=dims[id],sid='dj-flow-'+serial++,s=E(null,'svg',{viewBox:'0 0 '+w+' '+h,class:'native-method',role:'img','aria-label':alt});
  E(s,'title',{},alt);const defs=E(s,'defs'),mk=E(defs,'marker',{id:sid,viewBox:'0 0 8 8',refX:7,refY:4,markerWidth:6,markerHeight:6,orient:'auto-start-reverse'});E(mk,'path',{d:'M0 0 L8 4 L0 8 Z',fill:axis});
  let p=s;
  const step=label=>p=E(s,'g',{'data-stage':label});
  const text=(x,y,label,size=12,a='middle',attrs={})=>tx(p,x,y,label,size,a,attrs);
  const multi=(x,y,lines,size=12,lh=size+3,attrs={})=>String(lines).split('|').forEach((z,i,arr)=>text(x,y+(i-(arr.length-1)/2)*lh,z,size,'middle',attrs));
  const panel=(x,y,w,h,title,col=axis)=>{box(p,x,y,w,h,col,{rx:9,'fill-opacity':.043,stroke:col,'stroke-width':1.4,'stroke-dasharray':'4 3'});if(title)text(x+w/2,y+17,title,15,'middle',{'font-weight':680,fill:ink})};
  const node=(x,y,w,h,label,col=axis,size=12)=>{box(p,x,y,w,h,col,{rx:5,'fill-opacity':.12,stroke:col,'stroke-width':1});multi(x+w/2,y+h/2,label,size);};
  const arr=(...pts)=>{const d=pts.map(([x,y],i)=>(i?'L':'M')+x+' '+y).join(' ');E(p,'path',{d,fill:'none',stroke:axis,'stroke-width':1.5,'marker-end':'url(#'+sid+')',class:'wire'});E(p,'path',{d,fill:'none',stroke:accent,'stroke-width':2.4,pathLength:100,'stroke-dasharray':'9 110',class:'pulse'})};
  const pic=(name,x,y,ww,hh)=>E(p,'image',{href:'static/images/recorded-insets/'+name+'.webp',x,y,width:ww,height:hh,preserveAspectRatio:'xMidYMid meet'});
  const sig=(x,y,n,dx=11)=>{for(let i=0;i<n;i++){const c=[blue,accent,gold,green][i%4];box(p,x+i*dx,y,dx-2,12,c,{rx:1,'fill-opacity':.26+(i%3)*.15,stroke:axis,'stroke-width':.45})}};
  if(id==='overview'){
   step('Observed mismatch');panel(5,6,221,239,'PushT · shared decision');pic('context',18,33,77,45);pic('goal',133,33,77,45);arr([96,55],[130,55]);text(56,84,'Context',11);text(174,84,'Goal',11);
   for(let i=0;i<2;i++){const y=98+i*67;node(16,y,199,60,'',i?green:gold);text(25,y+13,i?'B · succeeds':'A · fails',12,'start',{'font-weight':650});for(let j=0;j<3;j++){pic('pair-'+i+'-'+j,33+j*62,y+21,42,34);if(j<2)arr([76+j*62,y+37],[90+j*62,y+37])}}
   step('Decision neighborhood');panel(234,6,368,239,'Closer in prediction, worse in action',accent);
   text(418,40,'Predicted future → goal distance',13);node(301,54,235,28,'d(A, goal) < d(B, goal)',accent,13);
   for(let i=0;i<22;i++){const x=252+(i*43)%146,y=121+(i*29)%96;dot(p,x,y,3.7,axis,{opacity:.55})}
   dot(p,323,164,19,'none',{stroke:accent});arr([344,164],[401,164]);
   for(const radius of [20,36,55])dot(p,464,164,radius,'none',{stroke:accent,'stroke-dasharray':'4 3',opacity:.85});text(464,165,'✦',20);dot(p,485,145,6,gold);dot(p,504,199,6,green);text(507,121,'A · fails',11);text(533,213,'B · succeeds',11);
   step('Geometry write-back');panel(610,6,195,239,'Decision alignment',accent);
   text(708,39,'Relational learning',12);
   ['Frozen','Adapt','Project'].forEach((a,i)=>{node(618+i*63,52,52,22,a,i?accent:blue,10);if(i<2)arr([670+i*63,63],[679+i*63,63])});
   text(708,93,'Geometry write-back',12);
   for(let i=0;i<7;i++){const x=644+i*21;dot(p,x,120,4.1,i<3?axis:accent);if(i>0)E(p,'path',{d:'M644 117 Q'+((644+x)/2)+' '+(118-i*6)+' '+x+' 117',fill:'none',stroke:i<3?axis:accent,'stroke-width':.9})}
   arr([710,126],[710,135]);node(630,137,156,20,'Native goal distance',green,10);
   text(709,171,'PushT · successes / 256',11);
   [['D-JEPA',225,accent],['LeWM',214,blue],['TD-JEPA',197,axis]].forEach(([label,n,c],i)=>{let y=190+18*i;text(667,y,label,10,'end');box(p,673,y-3,83*n/256,6,c,{rx:3});text(781,y,n,10,'end')});
   step('Task coverage');panel(5,255,800,282,'Executed tasks');
   const labs=[['Object pushing','PushT','PushObj'],['Reaching','Reacher','Reach-Wall'],['Goal-conditioned','Two-Room','PointMaze'],['Arm manipulation','RoboTwin','Dual-object'],['Granular shaping','Cube','Granular'],['Physical robots','Take pen','Stack cube'],['Driving','Navigating','Driving']];
   labs.forEach(([title,a,b],i)=>{const x=13+i*113;panel(x,288,103,238,'');text(x+51,303,title,10.5);pic('task-'+i+'-0',x+11,316,81,74);text(x+51,401,a,11);pic('task-'+i+'-1',x+11,416,81,77);text(x+51,510,b,11)});
  }else if(id==='alignment'){
   step('Candidate set');panel(5,5,565,116,'①  Complete counterfactual candidate set');pic('granular-start',24,32,77,62);pic('granular-goal',129,32,77,62);text(62,106,'Context',11);text(168,106,'Goal',11);text(113,65,'+',18);text(224,65,'+',18);
   text(391,42,'Candidate actions',12);['a₁','a₂','a₃','a₄','···','a₆₂','a₆₃'].forEach((a,i)=>{const x=247+44*i;node(x,55,36,22,a,axis,12);arr([x+18,78],[x+18,87]);for(let k=0;k<3;k++)ln(p,x+4,90+k*4,x+31,90+k*4,axis,1.5)});
   step('Predictive plasticity');panel(5,132,242,391,'②A  Predictive plasticity',accent);
   node(16,168,100,28,'Context encoder');node(128,168,107,28,'Action encoder');arr([66,196],[66,211],[123,211]);arr([182,196],[182,211],[124,211],[124,222]);node(16,223,218,31,'Frozen predictor blocks 1–5');arr([125,255],[125,266]);node(16,267,218,28,'Final block 6 · trainable',accent);arr([125,295],[125,306]);node(16,307,218,28,'Prediction projection',accent);
   arr([125,336],[125,348]);node(16,349,218,66,'',blue,12);text(125,364,'Candidate future latents',12);text(125,381,'63 candidates × 5 steps × 192',11);for(let i=0;i<4;i++)for(let j=0;j<3;j++){const c=[accent,blue,gold,green][i];box(p,93+i*15,390+j*6,15,6,c,{stroke:axis,'stroke-width':.45,'fill-opacity':.25+.08*j})}text(125,436,'Training constraints',12,'middle',{'font-weight':650});node(16,448,103,30,'Decision supervision|Boundary ordering',accent,9);node(129,448,105,30,'Rank preservation|Latent consistency',accent,9);
   step('Relational alignment');panel(255,132,316,391,'②B  Relational alignment',gold);
   node(265,169,121,39,'Frozen world model|5-step futures',blue);node(405,169,152,39,'Per-candidate|descriptor',gold);arr([386,190],[402,190]);node(265,227,121,37,'Future-to-goal|predictive costs',blue);arr([326,209],[326,225]);node(405,225,152,40,'',gold);text(481,237,'Dense difference vectors',11);sig(431,248,10,10);node(405,278,152,30,'Within-set ordinal ranks',gold,11);arr([386,245],[396,245],[396,291],[403,291]);arr([482,309],[482,319],[412,319],[412,329]);
   ['Shared descriptor encoder   386 → 64','Set Transformer   ·   2 layers, 4 heads','Bounded correction head   64 → 8 → 1'].forEach((a,i)=>{node(270,330+i*42,285,31,a,i===1?gold:accent,12);if(i<2)arr([412,362+i*42],[412,370+i*42])});arr([412,446],[412,473]);node(270,476,285,32,'Ordinal base + bounded correction = aligned score',gold,10.5);
   step('Set interaction and head');panel(582,5,272,518,'Set Transformer & correction head',accent);
   node(597,38,241,36,'Multi-head self-attention',blue,14);
   ['Q','K','V'].forEach((a,i)=>{node(606+i*78,88,60,26,a,blue);arr([636+i*78,115],[636+i*78,124],[716,124])});arr([716,125],[716,136]);node(598,137,240,36,'Scaled dot product → softmax → values',blue,11);arr([716,174],[716,188]);node(598,189,240,30,'Concatenate heads → linear',blue);
   panel(596,238,149,269,'Set layer');panel(752,238,91,269,'Head');
   ['Layer norm','Self-attention','Residual add','Layer norm','FFN 64→128→64','Residual add'].forEach((a,i)=>{node(605,272+i*37,131,25,a,accent,11);if(i<5)arr([670,298+i*37],[670,307+i*37])});
   ['hᵢ','64 → 8','GELU','8 → 1','tanh','Δᵢ'].forEach((a,i)=>{node(758,272+i*37,78,25,a,gold,11);if(i<5)arr([796,298+i*37],[796,307+i*37])});arr([736,469],[746,469],[746,284],[756,284]);
  }else if(id==='composition'){
   step('Ordinal evidence');panel(6,7,333,271,'②C  Multi-geometry alignment',blue);text(169,43,'Scale-free ordinal structure',14);
   ['LeWM','TD-JEPA','JEPA-WM','DINO-WM'].forEach((m,i)=>{const y=66+49*i;node(15,y,78,29,m,[gold,accent,blue,green][i],12);arr([96,y+15],[113,y+15]);['1','2','3','4','···','63'].forEach((a,j)=>node(116+j*34,y+2,29,25,a,[gold,accent,blue,green][i],11))});text(170,258,'Source ranks retain within-set preferences',11);
   step('Set interaction');panel(350,7,347,298,'Permutation-equivariant set interaction',accent);
   for(let i=0;i<7;i++){const x=374+i*49;for(let j=i+1;j<7;j+=2)E(p,'path',{d:'M'+x+' 88 Q'+(x+(j-i)*24)+' '+(32+4*i)+' '+(374+j*49)+' 88',fill:'none',stroke:axis,'stroke-width':.85});dot(p,x,91,9,accent,{opacity:.3+.08*i});for(let k=0;k<4;k++)box(p,x-7,112+k*8,14,7,[blue,gold,accent,green][k],{'fill-opacity':.38});text(x,158,i===6?'63':i+1,11);arr([x,170],[x,195])}
   node(365,196,317,42,'Shared set-interaction block',accent,14);for(let i=0;i<7;i++){const x=374+i*49;arr([x,239],[x,261]);text(x,279,i===6?'Δ₆₃':'Δ'+(i+1),13)}
   step('Candidate ordering');panel(6,287,333,139,'④  Decision-aligned candidate ordering',green);panel(350,315,347,111,'Per-candidate descriptor',blue);
   [['Native',['a₁₄','a₃','a₂₇','···','a₇']],['Aligned',['a₃₂','a₈','a₁','···','a₁₀']]].forEach(([label,ids],i)=>{let y=327+i*43;text(15,y+11,label,11,'start');ids.forEach((q,j)=>node(76+j*50,y,43,25,q,i&&!j?green:axis,12))});text(170,408,'Candidate identities stay fixed',11);
   sig(371,353,12);text(521,360,'+',17);sig(541,353,4,22);multi(523,394,'Two 192-D differences + four ordinal coordinates|388 dimensions per candidate',12);
   step('Calibrated composition');panel(6,438,691,105,'③  Calibrated composition',gold);
   node(15,476,122,46,'Plasticity|Adapted futures',accent);arr([138,498],[153,498]);node(155,476,150,46,'Fixed relational readout|of adapted futures',gold,11);arr([306,498],[325,498]);node(328,476,174,46,'Sufficient calibrated|plastic advantage?',gold);arr([503,498],[521,498]);node(522,476,162,46,'Accept proposal or|retain relational choice',green,12);
  }else if(id==='representation'){
   step('Transport coefficient');panel(3,4,432,335,'A. Learned temporal transport');panel(448,4,399,335,'B. Exact ordinal realization');
   ['Ranks','Gate','Time'].forEach((a,i)=>{node(15+71*i,42,52,29,a);arr([41+71*i,72],[41+71*i,90])});
   panel(15,92,180,180,'Coefficient network',blue);['Concat','Linear  5 → 32','GELU','Linear  32 → 1','tanh / bound'].forEach((a,i)=>{node(31,116+30*i,149,22,a,blue,11);if(i<4)arr([105,139+i*30],[105,145+i*30])});arr([104,272],[104,285]);node(23,287,151,35,'Signed transport|coefficient',axis,11);
   step('Matched-step update');node(243,40,77,38,'WM1|future',green);node(334,40,79,38,'WM2|future',green);arr([281,79],[281,90],[318,90],[318,98]);arr([374,79],[374,90],[318,90]);node(274,99,91,34,'Difference',green);arr([319,134],[319,151]);node(271,152,98,35,'L₂ normalize',green);arr([310,188],[310,203],[249,203],[249,282]);arr([175,304],[210,304]);node(211,284,76,39,'Scale|direction');arr([288,304],[306,304]);node(307,283,119,40,'Residual add to|WM future');arr([369,282],[369,254]);node(328,212,88,40,'Transported|future',gold);
   step('Aligned rank → radius');node(458,40,108,44,'Final aligned|score');arr([512,85],[512,115]);node(459,116,106,36,'Strict ranking');arr([512,153],[512,182]);node(459,183,106,39,'Ordinal radius|πᵢ / (K + 1)',accent);arr([512,223],[512,246],[585,246],[585,269]);
   step('Native goal distance');node(578,40,85,44,'Terminal|future',green);node(671,40,77,44,'Goal|latent',green);arr([620,85],[620,99],[650,99],[650,115]);arr([709,85],[709,99],[650,99]);node(599,116,101,37,'Subtract',green);arr([650,154],[650,182]);node(591,183,118,39,'RMS normalize',green);arr([650,223],[650,246],[585,246]);
   node(545,270,79,48,'Scale unit|direction');arr([625,294],[641,294]);node(642,270,82,48,'Add goal|center');arr([725,294],[739,294]);node(740,269,99,50,'Realized|terminal future',gold,12);
   [[blue,'Learnable'],[green,'Geometry'],[axis,'Deterministic'],[gold,'Output']].forEach(([c,a],i)=>{box(p,725,123+i*24,15,11,c,{'fill-opacity':.4,stroke:c});text(747,129+i*24,a,9.5,'start')});
  }else throw Error('Unknown architecture '+id);
  return s;
 }
 window.DJNative.diagram=diagram;
})();
