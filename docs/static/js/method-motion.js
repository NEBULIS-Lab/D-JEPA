/* Choreography for the four paper plates. Times are milliseconds within a step.
   Stroke references point to the ORIGINAL contours in DJArchitecture.ops;
   they are not the order of computation. Route centerlines follow arrowheads. */
(() => {
  const {E} = DJNative;
  const methods = {overview, alignment, composition, representation};
  DJNative.choreograph = (id, svg, mask, defs, uid, originals) => {
    const {ops} = window.DJArchitecture[id];
    const layer = E(svg, 'g', {class:'method-flow', 'aria-hidden':'true', 'pointer-events':'none'});
    let group, index = 0, serial = 0;
    function stage(name, duration, ...regions) {
      const attr = {'data-focus-step':index++};
      E(svg, 'desc', {'data-stage':name, 'data-dwell':duration}, name);
      const area = E(mask, 'g', {...attr, fill:'white'});
      for (const rect of regions) {
        if (typeof rect === 'string') E(area, 'path', {d:rect});
        else {
          const [x,y,width,height,rx=5] = rect;
          E(area, 'rect', {x,y,width,height,rx});
        }
      }
      group = E(layer, 'g', attr);
    }
    function contour(ref) {
      if (typeof ref === 'string') return ref;
      if (ops[ref]?.[0] !== 'stroke') throw Error('Check paper path: '+id+' #'+ref);
      return ops[ref][2];
    }
    function draw(ref, cls, start, color, duration) {
      return E(group,'path',{d:contour(ref), class:cls, pathLength:100,
        style:'--at:'+start+'ms;--tone:var(--'+color+');--span:'+duration+'ms'});
    }
    // Keep type and the original fills visible through every activation.
    function activate(ref, start, color='ours') {
      draw(ref,'activation',start,color,1020);
    }
    function packet(ref, start, duration=510, color='ours') {
      draw(ref,'trail',start,color,duration);
      draw(ref,'packet',start,color,duration);
    }
    function scan(ref, x, y, width, height, start, color='ours', duration=950) {
      const clip = uid+'scan'+serial++;
      E(E(defs,'clipPath',{id:clip}),'path',{d:contour(ref)});
      const pane = E(group,'g',{'clip-path':'url(#'+clip+')'});
      const dx = Math.min(16,width*.15);
      E(pane,'path',{d:'M'+(x-dx)+' '+y+'l-'+dx+' '+height,
        class:'scan',stroke:'var(--'+color+')','stroke-width':dx,
        style:'--at:'+start+'ms;--span:'+duration+'ms;--sweep:'+(width+3*dx)+'px'});
    }
    function ripple(x,y,r,start,color='ours') {
      E(group,'circle',{cx:x,cy:y,r,class:'ripple',
        style:'--at:'+start+'ms;--tone:var(--'+color+');--span:1020ms'});
    }
    // Animate the drawing's own contents, without cloning artwork or moving labels.
    function cue(ref, start, effect='token') {
      const source = originals[ref];
      source.dataset.cue = index-1;
      source.style.setProperty('--at', start+'ms');
      source.classList.add('cue-'+effect);
    }
    methods[id]({stage,activate,packet,scan,ripple,cue});
  };

  function overview({stage,activate,packet,scan,ripple,cue}) {
    stage('PushT candidates',3200,[20,12,282,302]);
    activate(27,0,'blue');
    packet('M145 73H180',130,520,'blue');
    activate(29,530,'good');
    // Identical start, two synchronized rollouts. Do not interpolate observations.
    [[37,40,42,44],[48,51,53,55]].forEach((row,i) => {
      row.forEach((ref,k)=>activate(ref,760+k*440,k ? (i?'good':'gold') : 'blue'));
    });

    [[240,243,241,242],[247,244,245,246]].forEach(row=>
      row.forEach((ref,i)=>cue(ref,720+i*440,'expose')));

    stage('Distance mismatch',3550,[307,14,177,42],[308,60,500,254]);
    activate(111,0,'blue');
    ripple(436,228,24,80,'blue');
    [115,117,113].forEach(ref=>activate(ref,260));
    // Zoom into the goal, then compare the two actual radii.
    [402,404,406].forEach((ref,i)=>cue(ref,485+i*140,'radius'));
    [403,405,407].forEach((ref,i)=>activate(ref,540+i*140));
    activate(417,780);
    [415,413].forEach((ref,i)=>{
      const tone=i?'good':'gold', t=1000+660*i;
      activate(ref,t,tone);
      packet(i?'M650 265L620 231':'M644 199L617 226',t+60,630,tone);
      ripple(i?653:647,i?269:195,9,t+160,tone);
    });
    activate(20,2350);

    stage('Learning & write-back',3850,[490,13,554,44],[813,61,233,255]);
    packet('M493 34H524',0,400);
    activate(17,245);
    packet('M733 34H775',520,440);
    // Same local coordinates as the small, reconstructed projection and lifting panels.
    packet('M870 110H881',800,385,'blue');
    packet('M918 110H930',1120,385);
    ['M970 110H980V100H994','M970 110H980V124H994'].forEach(d=>packet(d,1430,430));
    for(let i=0;i<3;i++) {
      const x=873+i*19;
      packet('M'+x+' 187q24 -17 71 -2',1770+i*135,730,'ours');
      ripple(x+71,192,5,2250+i*135,'ours');
    }
    [[141,9,'ours'],[165,8,'blue'],[188,7,'gold']].forEach(([first,count,tone])=>{
      for(let j=0;j<count;j++) activate(first+j*2,2540+58*j,tone);
    });

    stage('Across tasks',3300,[4,337,1051,384]);
    [256,264,268,272,276,284,292].forEach((ref,i)=>activate(ref,i*260));
    // One reveal per task family, including both observations of each task.
    [[254,358],[262,347],[338,329],[306,288,316],[295,371],[378,383],[298,301]].forEach((column,i)=>{
      for(const ref of column) scan(ref,25+149*i,390,121,289,180+i*260,'blue',1050);
    });
  }

  function alignment({stage,activate,packet,scan,ripple,cue}) {
    stage('1 · Candidates',2900,[2,2,618,133]);
    [294,291].forEach(ref=>activate(ref,0,'blue'));
    [338,369,401,431,463,519,551,582].forEach((x,i)=>{
      const t=350+i*165;
      cue(27+i*24,t);
      activate(28+i*24,t);
      packet('M'+x+' 82V90',t+230,340);
      activate(45+i*24,t+475,'blue');
    });

    stage('2A · Predictor',3800,[2,142,271,434]);
    [225,228].forEach(ref=>activate(ref,0,'blue'));
    [74,197].forEach(x=>packet('M'+x+' 206V222',175,425,'blue'));
    [233,236].forEach(ref=>activate(ref,460,'blue'));
    packet('M136 257V275',800,365);
    activate(239,1000);
    packet('M136 296V312',1290,385);
    activate(307,1510);
    scan(307,22,313,232,21,1520);
    // The latent tensor is a stack of faces, not a rectangular annotation.
    [[450,435,422,415],[444,413,402,396],[441,394,380,373]].forEach((row,j)=>
      row.forEach((ref,i)=>activate(ref,1890+150*j+85*i,'blue')));
    [248,254,258,265].forEach(ref=>activate(ref,2700,'gold'));

    stage('2B · Descriptors',3600,[283,142,337,192],[299,332,235,69]);
    activate(272,0,'blue');
    packet('M367 214V233',160,380,'blue');
    activate(452,440,'blue');
    packet('M368 268V287',660,350,'blue');
    activate(473,930,'blue');
    packet('M434 258H450',1090,360);
    activate(483,1320);
    for(let i=0;i<9;i++) cue(510+i,1520+i*95);
    scan(501,466,256,122,18,1520,'blue');
    // The ordinal marker stays at its measured position; only the scale lights up.
    activate(520,1630,'gold');
    packet('M529 332V365',2170,475);
    activate(536,2510);
    scan(536,318,376,210,19,2560,'ours',810);

    stage('2B · Self-attention',4400,[315,403,216,39],[639,13,272,234],[640,246,168,323]);
    activate(547,0);
    // The expanded layer is read bottom to top. Its Q/K/V inset has its own
    // upward path: (Q,K) -> scaled logits -> softmax, then combine with V.
    [741,743,745].forEach(ref=>activate(ref,110,'blue'));
    [679,721,767].forEach(x=>packet('M'+x+' 533V508',230,360,'blue'));
    activate(754,460,'blue');
    packet('M721 483V467',590,300);
    activate(759,775);
    packet('M778 243V218',880,360);
    [674,722,767].forEach(x=>packet('M'+x+' 206V183',1050,340));
    [641,650,658].forEach(ref=>activate(ref,1200,'blue'));
    [678,723,760].forEach(x=>packet('M'+x+' 166V151',1300,300));
    activate(673,1430);
    [835,862].forEach(x=>packet('M'+x+' 194V183',1420,300,'blue'));
    activate(590,1600,'blue');
    packet('M849 167V156',1730,300);
    activate(587,1880,'gold');
    packet('M849 140V128',2010,300);
    // The optional mask stays visible; no claim that masking is enabled.
    packet('M849 112V100',2220,300);
    activate(581,2360,'good');
    packet('M849 85V73',2490,300,'good');
    packet('M885 194V74',1960,795,'blue');
    activate(578,2660);
    packet('M868 57V45H793V94H744',2730,695);
    packet('M722 126V102',3040,400);
    activate(618,3270,'gold');
    packet('M722 86V70',3450,290);
    activate(621,3640,'good');
    packet('M722 54V24',3770,400,'good');

    stage('2B · Correction',4100,[638,245,273,325],[301,400,294,98],[535,388,55,66],[298,509,309,41]);
    packet('M721 429V418',0,280);
    activate(783,190);
    packet('M721 397V387',310,280);
    activate(771,500,'blue');
    packet('M721 362V349',645,255);
    activate(776,790);
    packet('M721 303V291',920,290);
    packet('M793 282H816',1160,305);
    [815,820].forEach(ref=>activate(ref,1350,'blue'));
    packet('M856 303V318',1500,320);
    [796,803,805,807].forEach((ref,i)=>{
      activate(ref,1700+i*210);
      if(i<3) packet('M855 '+[366,394,421][i]+'v10',1790+i*210,225);
    });
    packet('M854 457V471',2510,290);
    [831,836].forEach(ref=>activate(ref,2650,'gold'));
    activate(539,2660);
    activate(276,2860,'blue');
    activate(279,2970,'gold');
    activate(285,3230,'good');
  }

  function composition({stage,activate,packet,scan,ripple,cue}) {
    const mg = [207,9,305,29];
    stage('2C · Ordinal evidence',3000,mg,[10,38,354,255],[351,87,41,25]);
    [[171,174,116],[192,197,162],[215,222,209],[240,245,260]].forEach(([src,first,y],i)=>{
      const t=i*145;
      activate(src,t,'blue');
      packet('M81 '+y+'H111',185+t,480,'blue');
      for(let j=0;j<6;j++) activate(first+3*j,535+t+j*130,'gold');
    });
    activate(263,1790,'ours');
    packet('M354 99H389',2210,545);

    stage('2C · Set interaction',3550,mg,[372,38,364,289],[351,87,41,25],[555,307,26,31]);
    [49,61,57,59,55,51,63,53].forEach((ref,i)=>activate(ref,90*i));
    for(let i=0;i<8;i++) cue(65+i,440+i*105);
    [10,11,12,94,13,14].forEach((ref,i)=>packet(ref,300+i*140,950));
    activate(3,1280,'blue');
    activate(84,1590);
    [411,447,481,517,554,590,624,661,699].forEach((x,i)=>{
      const t=1720+i*55;
      // Split the path at the central label so traveling light never crosses type.
      if(x>459 && x<650) {
        packet('M'+x+' 220V226',t,240,'blue');
        packet('M'+x+' 267V279',t+395,340,'ours');
      } else packet('M'+x+' 220V279',t,735);
      if(x!==661) ripple(x,297,8,t+605);
    });
    packet('M568 311V335',2860,520);

    stage('2C · Descriptor detail',2750,mg,[373,333,363,116],[555,307,26,31]);
    // This is a detail of the set inputs, not another prediction head.
    [101,117].forEach((ref,i)=>{
      activate(ref,100+160*i,'blue');
      scan(ref,400,365+i*40,112,18,170*i,'blue',1100);
    });
    [132,135,138,141].forEach((ref,i)=>activate(ref,840+i*225,'gold'));
    ripple(676,394,21,1710);

    // Keep the order explicit: gate (3, bottom) BEFORE the selected action
    // (4, above it). Never animate the dashed calibration-only label input.
    stage('3 · Calibrated composition',3250,[3,464,740,118]);
    activate(360,0);
    activate(364,130,'gold');
    packet('M318 538H331',590,400,'gold');
    activate(369,800);
    scan(369,331,508,139,61,920,'ours',1040);
    packet('M470 538H502',1760,600,'good');
    activate(374,2140,'good');

    stage('4 · Aligned ordering',3200,[10,298,353,153],[357,383,31,26]);
    packet('M385 395H360',0,420);
    [292,300,308,316,324].forEach((ref,i)=>activate(ref,200+i*120,'blue'));
    packet('M42 379H336',740,1160,'gold');
    [296,304,312,320,328].forEach((ref,i)=>activate(ref,1100+i*165,'ours'));
    packet('M145 437V422',1860,370,'good');
    cue(295,1900);
    activate(333,2050,'good');
    ripple(145,406,16,2120,'good');
  }

  function representation({stage,activate,packet,scan}) {
    const transport=[4,3,510,40], realization=[530,3,470,40];
    stage('A · Coefficient',3450,transport,[14,45,224,282],[41,324,160,63]);
    [4,9,12].forEach(ref=>activate(ref,0,'blue'));
    [39,122,206].forEach(x=>packet('M'+x+' 85V109',120,370,'blue'));
    [18,21,24,27,30].forEach((ref,i)=>{
      activate(ref,435+400*i);
      packet('M121 '+[165,202,239,276,313][i]+'V'+[175,214,251,288,339][i],650+400*i,330);
    });
    activate(33,2510,'gold');

    stage('A · Temporal update',3420,transport,[41,334,228,53],[259,45,248,343]);
    [38,43].forEach(ref=>activate(ref,0,'good'));
    [340,414].forEach(x=>packet('M'+x+' 93V116',160,440,'good'));
    activate(47,455,'good');
    packet('M381 156V180',705,395,'good');
    activate(50,940,'good');
    packet('M336 221V331',1110,710,'good');
    activate(33,975,'gold');
    packet('M194 360H267',1210,610,'gold');
    activate(55,1660);
    packet('M344 360H376',1890,380);
    activate(59,2090);
    packet('M450 325V300',2340,410,'gold');
    activate(66,2540,'gold');

    // The two inputs of B meet at Scale unit direction. There is no A -> B edge.
    stage('B · Rank & direction',3100,realization,[541,45,348,88],[541,128,300,137]);
    [70,80,85].forEach((ref,i)=>activate(ref,0,i?'good':'blue'));
    packet('M603 100V139',245,710,'blue');
    ['M738 99V113H786','M837 99V113H786'].forEach(d=>packet(d,190,510,'good'));
    packet('M786 113V139',590,370,'good');
    activate(74,855,'blue');
    activate(90,855,'good');
    packet('M603 182V217',1280,645,'blue');
    packet('M786 181V219',1280,645,'good');
    activate(77,1780,'blue');
    activate(93,1780,'good');

    stage('B · Native future',3400,realization,[540,213,302,75],[619,277,373,109]);
    activate(77,0,'blue');
    activate(93,0,'good');
    packet('M597 262V281H682',150,880,'blue');
    packet('M786 262V281H682',150,880,'good');
    packet('M682 281V319',900,470);
    activate(96,1190);
    packet('M718 348H750',1560,420);
    activate(100,1870,'good');
    packet('M840 349H872',2130,450,'gold');
    activate(104,2420,'gold');
    scan(104,874,317,109,62,2450,'gold',845);
  }
})();
