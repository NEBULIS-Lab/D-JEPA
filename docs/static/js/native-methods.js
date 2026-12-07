/* Paper-layout schematics. Boxes, tokens, paths and functions below are DOM
   primitives. Images are small individual observation crops, never diagram layers. */
(() => {
 const {E}=DJNative;
 let serial=0;
 // Focus windows in the original viewBox coordinates. A single luminance mask
 // fades the finished drawing, so layered fills, glyphs and photos stay together.
 const windows={
  overview:[[[21,15,280,296]],[[309,15,496,296]],[[814,15,229,296]],[[6,340,1047,379]]],
  alignment:[[[4,4,614,129]],[[4,145,266,428]],[[286,145,331,428]],[[639,15,271,203],[649,251,151,311]],[[809,251,96,273]]],
  composition:[[[13,40,349,251]],[[375,40,357,285]],[[375,335,357,112]],[[13,301,347,146]],[[6,466,734,113]]],
  representation:[[[14,47,222,338]],[[259,47,246,338]],[[541,46,128,222]],[[684,46,167,222]],[[617,311,369,74]]]
 };
 // Text on bright tokens must use dark ink even in night mode. A few white
 // source glyphs are exceptions in the other direction (ochre badge / arrow).
 function nightInk(id,stage,x,y,rotation,label){
  if(id==='alignment'){
   if(stage===0&&x<250&&label==='···')return 'deep';
   if(stage===2&&x>540&&x<580&&y>424&&y<443)return 'deep';
   if(stage===3&&y>546&&x<790)return 'deep';
  }
  if(id==='composition'){
   if(stage===2&&x>610&&x<632&&label==='4')return 'deep';
   if(rotation===180||(stage===4&&x<30&&label==='3'))return 'bright';
  }
  return '';
 }
 // Each beat belongs to a label in the original plate. Delays follow the
 // computation, not the (often unrelated) paint order of the PDF.
 const beats={
  overview:[[],[/Native predictive latent geometry/,/Decision neighborhood/,/a1 closer|a2 farther/],[/Relational Learning/,/Geometry Write/,/Native Deployment/],[]],
  alignment:[[/^context$|^goal$/,/candidate actions/],[/Predictor Block 6/,/Prediction Projection/,/192 latent dimensions/],[/dense difference vectors|set ordinal ranks/,/Shared Descriptor Encoder/,/Equivariant Set Transformer/,/Rank Correction Head/],[/^Q$|^K$|^V$/,/^Scale$/,/^SoftMax$/,/^Concat$/],[/64→8/,/^GELU$/,/8→1/,/^tanh$/,/Scalar corrections/]],
  composition:[[/^LeWM$|^TD$|^DINO$/,/Ordinal ladder/,/Compare/],[/Shared set/,/^Δ$/],[/LeWM difference|JEPA  difference/,/4 ordinal coordinates/,/388/],[/Native predictive/,/order \(output\)/,/Selected action/],[/adapted futures/,/aligned ordinal scores/,/advantage\?/,/plastic proposal/]],
  representation:[[/^Gate$|^Time$/,/^Concat$/,/5→32/,/^GELU$/,/32→1/,/Tanh \/ Bound/],[/^WM2$|^WM$/,/Difference/,/Normalize/,/^Scale$/,/Residual add/,/Transported/],[/Final aligned/,/Strict ranking/,/Ordinal radius/],[/^Terminal$|^Goal$/,/Subtract/,/RMS Normalize/],[/Scale unit/,/Add goal/,/Realized/]]
 };
 // Keep the original paint order even when a tour stage spans several panels.
 function measured(id,alt){
  const {size:[w,h],ops,stages,icons}=window.DJArchitecture[id],uid='arc'+serial++;
  const s=E(null,'svg',{id:uid,viewBox:'0 0 '+w+' '+h,class:'native-method paper-layout',role:'img','aria-label':alt});
  E(s,'title',{},alt);const defs=E(s,'defs');stages.forEach(label=>E(s,'desc',{'data-stage':label},label));
  const colors=new Map(),paint=c=>{if(!colors.has(c)){
   let rgb=c.match(/\w\w/g).map(x=>parseInt(x,16)),l=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2];
   // Dark paper stock, distinct tinted panel surfaces, and silver linework.
   const dark=rgb.map((v,i)=>Math.round(Math.min(247,Math.max(18,[227,224,236][i]-.74*l+.86*(v-l)))));
   colors.set(c,'rgb('+dark.join(',')+')');
  }return 'var(--c'+c.slice(1)+')'};
  icons.forEach(([iw,ih,paths],i)=>{const group=E(defs,'symbol',{id:uid+'icon'+i,viewBox:'0 0 '+iw+' '+ih,preserveAspectRatio:'none'});
    paths.forEach(([c,a,d])=>E(group,'path',{d,fill:paint(c),opacity:a}))});
  const art=E(s,'g',{class:'diagram-art'}),maskId=uid+'focus';
  const mask=E(defs,'mask',{id:maskId,maskUnits:'userSpaceOnUse',x:0,y:0,width:w,height:h,style:'mask-type:luminance'});
  E(mask,'rect',{width:w,height:h,class:'focus-floor'});
  art.style.setProperty('--stage-mask','url(#'+maskId+')');
  let previous=-2,parent=art;
  ops.forEach(([kind,stage,...z],i)=>{
   if(stage!==previous){parent=E(art,'g',{'data-part':stage});previous=stage}
   const [a,b,c,d,e,f,g,j]=z;
   const pulse=()=>{const [x,y]=a.slice(1).match(/-?[\d.]+/g).slice(0,2).map(Number);
    const along=(id==='composition'&&stage===4)?x/w:(id==='alignment'&&stage===3)?1-y/h:y/h;
    return E(parent,'path',{d:a,fill:'none',stroke:'var(--ours)','stroke-width':1.7,pathLength:100,'stroke-dasharray':'11 111',class:'pulse',style:'--travel-delay:'+Math.round(along*440)+'ms','aria-hidden':'true'})};
   if(kind==='fill'){
    const size=a.match(/-?[\d.]+/g)?.map(Number)||[];
    const xx=size.filter((_,j)=>j%2===0),yy=size.filter((_,j)=>j%2===1);
    const small=xx.length&&Math.max(...xx)-Math.min(...xx)<25&&Math.max(...yy)-Math.min(...yy)<25;
    const swatch=b.match(/\w\w/g).map(x=>parseInt(x,16));
    const signal=small&&Math.max(...swatch)-Math.min(...swatch)>35;
    E(parent,'path',{d:a,fill:paint(b),class:signal?'signal-mark':'','fill-rule':c?'evenodd':'nonzero','fill-opacity':d,style:signal?'--source-ink:'+b:''});
    // Office encodes many arrows as filled polygons, rather than stroked lines.
    if(!a.includes('C')&&a.length<550&&parseInt(b.slice(1,3),16)<140){
     const nums=a.match(/-?[\d.]+/g).map(Number),xs=nums.filter((_,j)=>!(j%2)),ys=nums.filter((_,j)=>j%2);
     const dx=Math.max(...xs)-Math.min(...xs),dy=Math.max(...ys)-Math.min(...ys);
     if(Math.min(dx,dy)<=10&&Math.max(dx,dy)>9&&Math.max(dx,dy)>2*Math.min(dx,dy))pulse();
    }
   }
   if(kind==='stroke'){
    const at={d:a,fill:'none',stroke:paint(b),'stroke-width':c,'stroke-linejoin':['miter','round','bevel'][Number(e)]||'round','stroke-linecap':['butt','round','square'][Number(f)]||'butt'};
    if(d.length){at['stroke-dasharray']=d.join(' ');at.class='paper-dash'}E(parent,'path',at);
    if((c>=.5&&/^M[^MCLZ]+L[^MCLZ]+$/.test(a))||(id==='composition'&&stage===1&&/^M[^MCLZ]+C[^MCLZ]+$/.test(a)))pulse();
   }
   if(kind==='text'){
    const serif=/Cambria|Times|Math/i.test(e),family=serif?'Cambria Math, STIX Two Math, Georgia, serif':'Arial, Liberation Sans, sans-serif';
    const rgb=f.match(/\w\w/g).map(x=>parseInt(x,16)),tinted=Math.max(...rgb)-Math.min(...rgb)>36;
    E(parent,'text',{transform:'translate('+a+' '+b+') rotate('+c+')',x:g.join(' '),y:0,'font-family':family,'font-size':d,'font-weight':/bold/i.test(e)?700:400,'font-style':/italic/i.test(e)?'italic':'normal',style:'white-space:pre;--source-ink:'+f,class:tinted?'tinted-label':Math.max(...rgb)<165?'paper-label':'','data-night-ink':nightInk(id,stage,a,b,c,j),fill:paint(f)},j);
    const chain=beats[id][stage]||[],beat=chain.findIndex(test=>test.test(j));
    if(beat>=0&&c===0){const width=Math.max(d*.5,g[g.length-1]+d*.44);
     E(parent,'path',{d:'M'+a+' '+(b+d*.19)+'h'+width,pathLength:1,class:'operation-beat',style:'--beat:'+Math.round(180+beat*1120/Math.max(1,chain.length-1))+'ms','aria-hidden':'true'})}
   }
   if(kind==='pusht'){
    const cp=E(defs,'clipPath',{id:uid+'pose'+i});if(f)E(cp,'path',{d:f});
    const host=E(parent,'g',f?{'clip-path':'url(#'+uid+'pose'+i+')'}:{});
    const label=b<100?(a<120?'Context':'Goal state'):(b<210?'Candidate A':'Candidate B');
    const delay=b<100?(a<120?50:225):a<110?440:a<160?650:a<210?925:1200;
    const q=E(host,'svg',{x:a,y:b,width:c,height:d,viewBox:'0 0 '+e[0]+' '+e[1],class:'pusht-pose',style:'--beat:'+delay+'ms',preserveAspectRatio:'none','aria-label':label});
    E(q,'title',{},label+' · goal footprint, T-block and pusher');
    e[2].forEach((path,k)=>{if(path)E(q,'path',{d:path,'fill-rule':'evenodd',class:['pose-goal','pose-block','pose-pusher'][k]})});
   }
   if(kind==='photo'){let cut={};if(f){const cp=E(defs,'clipPath',{id:uid+'photo'+i});E(cp,'path',{d:f});cut={'clip-path':'url(#'+uid+'photo'+i+')'}}E(parent,'image',{x:a,y:b,width:c,height:d,href:'static/images/recorded-insets/'+e,preserveAspectRatio:'none',...cut})}
   if(kind==='ring'){const ref=uid+'halo'+i,gr=E(defs,'radialGradient',{id:ref});
    e.forEach(([col,alpha],k)=>E(gr,'stop',{offset:k/(e.length-1),'stop-color':paint(col),'stop-opacity':alpha,class:'distance-ink',style:'--source-ink:'+col}));
    E(parent,'ellipse',{cx:a,cy:b,rx:c,ry:d,fill:'url(#'+ref+')',class:'radius-band',style:'--beat:'+Math.round(c*12)+'ms'})}
   if(kind==='icon')E(parent,'use',{href:'#'+uid+'icon'+e,x:a,y:b,width:c,height:d});
   if(kind==='mini'){
    const q=E(parent,'svg',{x:a,y:b,width:c,height:d,viewBox:e==='relations'?'0 0 194 48':'0 0 130 21',overflow:'visible'});
    const line=(path,col,width=.7,extra={})=>E(q,'path',{d:path,fill:'none',stroke:paint(col),'stroke-width':width,...extra});
    const shape=(path,col,st)=>E(q,'path',{d:path,fill:paint(col),stroke:paint(st),'stroke-width':.55});
    const label=(x,y,t,size=6.4)=>E(q,'text',{x,y,'font-size':size,'text-anchor':'middle','font-family':'Arial, sans-serif',class:'paper-label',fill:paint('#22212a')},t);
    if(e==='relations'){
     [[1,'Frozen','#cbd3df','#8795a7'],[51,'Trainable','#dea9e0','#b464be'],[100,'Projection','#dea9e0','#b464be']].forEach(([x,t,col,st],i)=>{
      shape('M'+x+' 10l7 -5h30l-7 5Z',col,st);shape('M'+(x+30)+' 10l7 -5v24l-7 5Z',col,st);
      E(q,'rect',{x,y:10,width:30,height:24,fill:paint(col),stroke:paint(st),'stroke-width':.55});label(x+15,i?23:19,t);
      if(!i){line('M14 25v-2a2 2 0 0 1 4 0v2','#596574',1);E(q,'rect',{x:12.5,y:24.5,width:7,height:5,rx:.6,fill:paint('#596574')})}
      if(i<2)shape('M'+(x+35)+' 18h7v-2l7 4-7 4v-2h-7Z','#f2dfee','#28252b');
     });
     line('M137 21h11V11h14M148 21v13h14M186 13h6v16h-6','#171717',.9);
     shape('M160 9l5 2-5 2Z M160 32l5 2-5 2Z M188 11l-4 2 4 2Z M188 27l-4 2 4 2Z','#171717','#171717');
     shape('M169 12l5-10 5 10Z','#f5bf35','#39323a');E(q,'circle',{cx:174,cy:32,r:5,fill:paint('#83bc72'),stroke:paint('#39323a'),'stroke-width':.6});label(174,19,'a1',6);label(174,45,'a2',6);
    }else{
     [11,30,49,82,101,120].forEach((x,i)=>E(q,'circle',{cx:x,cy:15,r:5,fill:paint(i<3?'#c9c1b1':'#d2bdd1'),stroke:paint('#514856'),'stroke-width':.6}));
     line('M0 15h130','#393039',.55,{'stroke-dasharray':'2 2'});
     for(let i=0;i<3;i++){const x=11+19*i,end=82+19*i,path='M'+x+' 10Q'+(x+24)+' -7 '+end+' 8';line(path,'#79717a',.85,{'stroke-dasharray':'2.3 1'});shape('M'+end+' 8l-5-1 2-3Z','#79717a','#79717a');E(q,'path',{d:path,fill:'none',stroke:'var(--ours)','stroke-width':1.35,pathLength:100,'stroke-dasharray':'11 111',class:'pulse',style:'--travel-delay:'+(250+i*210)+'ms','aria-hidden':'true'})}
    }
   }
   if(kind==='gradient'||kind==='pattern'){
    const ref=uid+'paint'+i;
    if(kind==='gradient'){const gr=E(defs,'linearGradient',{id:ref,x2:b?'0%':'100%',y2:b?'100%':'0%'});c.forEach((v,k)=>E(gr,'stop',{offset:k/2,'stop-color':paint(v)}))}
    else{const pt=E(defs,'pattern',{id:ref,width:c,height:c,patternUnits:'userSpaceOnUse'});
     E(pt,'use',{href:'#'+uid+'icon'+b,width:c,height:c})}
    E(parent,'path',{d:a,fill:'url(#'+ref+')'})
   }
  });
  const outlines=E(s,'g',{'aria-hidden':'true',class:'focus-edges','pointer-events':'none'});
  windows[id].forEach((regions,step)=>regions.forEach(([x,y,width,height])=>{
   const bounds={x,y,width,height,rx:8,'data-focus-step':step};
   E(mask,'rect',{...bounds,fill:'white'});
   E(outlines,'rect',{...bounds,'vector-effect':'non-scaling-stroke'});
  }));
  const vars=dark=>[...colors].map(([c,night])=>'--c'+c.slice(1)+':'+(dark?night:c)).join(';');
  E(defs,'style',{},'#'+uid+'{'+vars(false)+'}:root[data-theme="dark"] #'+uid+'{'+vars(true)+'}');
  return s;
 }
 window.DJNative.diagram=measured;
})();
