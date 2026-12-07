/* Paper-layout schematics. Boxes, tokens, paths and functions below are DOM
   primitives. Images are small individual observation crops, never diagram layers. */
(() => {
 const {E}=DJNative;
 let serial=0;
 // Keep the original paint order even when a tour stage spans several panels.
 function measured(id,alt){
  const {size:[w,h],ops,stages,icons}=window.DJArchitecture[id],uid='arc'+serial++;
  const s=E(null,'svg',{id:uid,viewBox:'0 0 '+w+' '+h,class:'native-method paper-layout',role:'img','aria-label':alt});
  E(s,'title',{},alt);const defs=E(s,'defs');stages.forEach(label=>E(s,'desc',{'data-stage':label},label));
  const colors=new Map(),paint=c=>{if(!colors.has(c)){
   let rgb=c.match(/\w\w/g).map(x=>parseInt(x,16)),l=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2];
   const dark=rgb.map((v,i)=>Math.round(Math.min(248,Math.max(15,[235,229,242][i]-.79*l+.65*(v-l)))));
   colors.set(c,'rgb('+dark.join(',')+')');
  }return 'var(--c'+c.slice(1)+')'};
  icons.forEach(([iw,ih,paths],i)=>{const group=E(defs,'symbol',{id:uid+'icon'+i,viewBox:'0 0 '+iw+' '+ih,preserveAspectRatio:'none'});
    paths.forEach(([c,a,d])=>E(group,'path',{d,fill:paint(c),opacity:a}))});
  let previous=-2,parent=s;
  ops.forEach(([kind,stage,...z],i)=>{
   if(stage!==previous){parent=E(s,'g',{'data-part':stage});previous=stage}
   const [a,b,c,d,e,f,g,j]=z;
   const pulse=()=>E(parent,'path',{d:a,fill:'none',stroke:'var(--ours)','stroke-width':1.7,pathLength:100,'stroke-dasharray':'9 110',class:'pulse','aria-hidden':'true'});
   if(kind==='fill'){
    E(parent,'path',{d:a,fill:paint(b),'fill-rule':c?'evenodd':'nonzero','fill-opacity':d});
    // Office encodes many arrows as filled polygons, rather than stroked lines.
    if(!a.includes('C')&&a.length<550&&parseInt(b.slice(1,3),16)<140){
     const nums=a.match(/-?[\d.]+/g).map(Number),xs=nums.filter((_,j)=>!(j%2)),ys=nums.filter((_,j)=>j%2);
     const dx=Math.max(...xs)-Math.min(...xs),dy=Math.max(...ys)-Math.min(...ys);
     if(Math.min(dx,dy)<=10&&Math.max(dx,dy)>9&&Math.max(dx,dy)>2*Math.min(dx,dy))pulse();
    }
   }
   if(kind==='stroke'){
    const at={d:a,fill:'none',stroke:paint(b),'stroke-width':c,'stroke-linejoin':['miter','round','bevel'][Number(e)]||'round','stroke-linecap':['butt','round','square'][Number(f)]||'butt'};
    if(d.length)at['stroke-dasharray']=d.join(' ');E(parent,'path',at);
    if(c>=.5&&/^M[^MCLZ]+L[^MCLZ]+$/.test(a)){
     E(parent,'path',{d:a,fill:'none',stroke:'var(--ours)','stroke-width':Math.max(c,1.6),pathLength:100,'stroke-dasharray':'9 110',class:'pulse','aria-hidden':'true'});
    }
   }
   if(kind==='text'){
    const serif=/Cambria|Times|Math/i.test(e),family=serif?'Cambria Math, STIX Two Math, Georgia, serif':'Arial, Liberation Sans, sans-serif';
    const rgb=f.match(/\w\w/g).map(x=>parseInt(x,16)),tinted=Math.max(...rgb)-Math.min(...rgb)>60;
    E(parent,'text',{transform:'translate('+a+' '+b+') rotate('+c+')',x:g.join(' '),y:0,'font-family':family,'font-size':d,'font-weight':/bold/i.test(e)?700:400,'font-style':/italic/i.test(e)?'italic':'normal',style:'white-space:pre;--source-ink:'+f,class:tinted?'tinted-label':'',fill:paint(f)},j);
   }
   if(kind==='photo'){let cut={};if(f){const cp=E(defs,'clipPath',{id:uid+'photo'+i});E(cp,'path',{d:f});cut={'clip-path':'url(#'+uid+'photo'+i+')'}}E(parent,'image',{x:a,y:b,width:c,height:d,href:'static/images/recorded-insets/'+e,preserveAspectRatio:'none',...cut})}
   if(kind==='ring'){const ref=uid+'halo'+i,gr=E(defs,'radialGradient',{id:ref});
    e.forEach(([col,alpha],k)=>E(gr,'stop',{offset:k/(e.length-1),'stop-color':paint(col),'stop-opacity':alpha}));
    E(parent,'ellipse',{cx:a,cy:b,rx:c,ry:d,fill:'url(#'+ref+')'})}
   if(kind==='icon')E(parent,'use',{href:'#'+uid+'icon'+e,x:a,y:b,width:c,height:d});
   if(kind==='mini'){
    const q=E(parent,'svg',{x:a,y:b,width:c,height:d,viewBox:e==='relations'?'0 0 194 48':'0 0 130 21',overflow:'visible'});
    const line=(path,col,width=.7,extra={})=>E(q,'path',{d:path,fill:'none',stroke:paint(col),'stroke-width':width,...extra});
    const shape=(path,col,st)=>E(q,'path',{d:path,fill:paint(col),stroke:paint(st),'stroke-width':.55});
    const label=(x,y,t,size=6.4)=>E(q,'text',{x,y,'font-size':size,'text-anchor':'middle','font-family':'Arial, sans-serif',fill:paint('#22212a')},t);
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
     for(let i=0;i<3;i++){const x=11+19*i,end=82+19*i;line('M'+x+' 10Q'+(x+24)+' -7 '+end+' 8','#79717a',.85,{'stroke-dasharray':'2.3 1'});shape('M'+end+' 8l-5-1 2-3Z','#79717a','#79717a')}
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
  const vars=dark=>[...colors].map(([c,night])=>'--c'+c.slice(1)+':'+(dark?night:c)).join(';');
  E(defs,'style',{},'#'+uid+'{'+vars(false)+'}:root[data-theme="dark"] #'+uid+'{'+vars(true)+'}:root[data-theme="dark"] #'+uid+' .tinted-label{fill:color-mix(in srgb,var(--source-ink) 58%,white)}');
  return s;
 }
 window.DJNative.diagram=measured;
})();
