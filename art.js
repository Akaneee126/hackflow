'use strict';
// Motion graphics for the two skills and the decision replay. Coordinates are in a 1000 × 600 viewBox.
const Art = (() => {
  const green='#c0fc68', blue='#82ceff', fg='#eef3f5', muted='#a8b6c0';
  const grid = `<defs>
    <pattern id="dots" width="32" height="32" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.35" fill="#abb8c7" opacity=".2"/></pattern>
    <linearGradient id="steel"><stop stop-color="#657281"/><stop offset=".32" stop-color="#dfe5e7"/><stop offset=".52" stop-color="#fafbfb"/><stop offset="1" stop-color="#586777"/></linearGradient>
    <linearGradient id="tea"><stop stop-color="#d36b23"/><stop offset=".25" stop-color="#ffbb53"/><stop offset="1" stop-color="#e07720"/></linearGradient>
    <linearGradient id="fishColor" x2="0" y2="100%"><stop stop-color="#e86732"/><stop offset=".52" stop-color="#ffaf62"/><stop offset="1" stop-color="#ffe6aa"/></linearGradient>
    <linearGradient id="cup"><stop stop-color="#c1e6ff" stop-opacity=".7"/><stop offset=".17" stop-color="#ccf2ff" stop-opacity=".09"/><stop offset=".8" stop-color="#c9e8ff" stop-opacity=".25"/><stop offset="1" stop-color="#e0f3ff" stop-opacity=".7"/></linearGradient>
  </defs><rect width="100%" height="100%" fill="url(#dots)"/>`;
  const text=(x,y,value,color=fg,size=26,anchor='start',weight=550,mono=false)=>
    `<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" ${mono?'font-family="Consolas,monospace"':''} text-anchor="${anchor}" fill="${color}">${value}</text>`;
  const line=(x1,y1,x2,y2,color,w=2,dash='')=>`<path d="M${x1} ${y1}L${x2} ${y2}" fill="none" stroke="${color}" stroke-width="${w}" stroke-dasharray="${dash}"/>`;
  const dot=(x,y,r,c)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`;
  const rect=(x,y,w,h,c,r=12,stroke='none')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${c}" stroke="${stroke}" stroke-width="2"/>`;
  const ring=(x,y,r,c,w=2)=>`<circle cx="${x}" cy="${y}" r="${r}" stroke-width="${w}" fill="none" stroke="${c}"/>`;
  function svg(k,body) {
    return '<svg viewBox="0 0 1000 600" role="img" aria-label="'+k+'">'+(grid+body).replaceAll('id="','id="'+k+'-').replaceAll('url(#','url(#'+k+'-')+'</svg>';
  }
  function decision(task,step) {
    const c=task.candidates[task.target-1], second=task.steps[1].skill;
    const cards=[['VLM','选择目标','#0'+c.id+'  '+c.name],['XY','坐标映射',c.xy_mm.join(', ')],['SafeArm','校验动作','≤ '+task.max_speed_mm_s+' mm/s']];
    let hdr=rect(44,39,912,91,'#10161ce0')+dot(81,84,6,green)+text(107,94,'“'+task.command+'”',fg,32)+text(916,93,'POST  /api/command',muted,23,'end',500,true);
    cards.forEach(([a,b,v],i)=>{
      let x=44+i*316, active=step>=i, color=active?green:muted;
      hdr+=rect(x,177,280,162,active?'#242f25':'#222a31',16,active?'#8bb854':'#414b52')
        +text(x+23,215,a,color,22,'start',600,true)+text(x+23,264,b,fg,30)
        +text(x+23,309,v,color,24,'start',550,i>0)
        + (i<2?text(x+298,264,'→',color,24,'middle'):'');
    });
    const n=step<3?0:Math.min(task.plan.length,step-2);
    const p=task.plan[Math.max(0,n-1)];
    const log=!n?'等待校验':p[0]==='move'?'move  ( '+p.slice(1,4).join(', ')+' )  mm':p[0]==='grip'?('grip  ( '+(p[1]?'CLOSE':'OPEN')+' )'):'home  ( )';
    let terminal=rect(44,384,912,173,'#101519')+text(75,429,'pick  #0'+task.target+'   →   '+second+(task.zone?'  /  tray':''),fg,26,'start',600,true)+text(920,429,'FakeArm  '+n+' / '+task.plan.length,muted,22,'end',500,true)
        +line(73,452,922,452,'#324047')+text(77,510,'›',green,36)+text(115,508,log,green,28,'start',500,true);
    task.plan.forEach((_,i)=>terminal+=rect(918-(task.plan.length-i)*17,486,10,23,i<n?green:'#3a4148',3));
    return svg('planning',hdr+terminal);
  }
  function glass(x,y,robot) {
    const grip=robot?`
      ${rect(-410,65,255,61,'url(#steel)',12)}${rect(-224,54,60,83,'#4c5b6b')}${rect(-202,57,15,77,green)}
      <path d="M-164 58L-84 31H-62V61L-121 86V105L-62 130V157H-84L-164 130Z" fill="url(#steel)" stroke="#e3eafb" stroke-width="2"/>
      ${rect(-81,27,22,41,'#596573',5)}${rect(-81,124,22,38,'#596573',5)}
      ${dot(-148,95,14,'#3c4756')}${dot(-148,95,7,'#838f9b')}`:'';
    return `<g transform="translate(${x} ${y})">${grip}
    <path d="M-69 0 L-52 163 Q-51 178 -34 179 H34 Q51 178 52 163 L69 0Z" fill="url(#cup)" stroke="#c7d7e4" stroke-width="3"/>
    <path d="M-55 60H55L45 155 Q44 165 33 165H-33Q-44 165 -45 155Z" fill="url(#tea)"/>
    <ellipse cy="60" rx="55" ry="7" fill="#ffce72"/>
    ${dot(-22,111,4,'#fff2bb')}${dot(-28,123,2,'#fff2bb')}${dot(10,87,3,'#ffeda2')}
    <ellipse rx="69" ry="9" fill="none" stroke="#e6f7ff" stroke-width="3"/>
    <path d="M-54 16L-42 135" stroke="#fff" stroke-opacity=".7" stroke-linecap="round" stroke-width="5"/>
    <path d="M53 15L47 80" stroke="#fff" stroke-opacity=".55" stroke-linecap="round" stroke-width="3"/>
    </g>`;
  }
  function toast(a,b) {
    const left=347,right=653,y1=431-a*2.04,y2=431-b*2.04;
    const ruler=[0,25,50,75,100,125,150].map(v=>line(85,431-v*2.04,930,431-v*2.04,'#7a909b30',1.5,'7 8')+text(70,438-v*2.04,v,muted,19,'end',400,true)).join('');
    const measures=[ [left,y1,a,green,'机械臂'], [right,y2,b,blue,'主宾'] ].map(([x,y,v,c,l])=>
       line(x-102,y,x+102,y,c,2,'6 6')+text(x,y-32,l+'  '+Math.round(v)+' mm',c,24,'middle',600)).join('');
    const y=(y1+y2)/2;
    return svg('toast',ruler+glass(left,y1,true)+glass(right,y2,false)+measures+
      line(500,y1,500,y2,fg,2)+line(486,y1,514,y1,fg,3)+line(486,y2,514,y2,fg,3)+
      rect(453,y-18,94,36,green,8)+text(500,y+8,Math.round(b-a)+' mm','#182012',21,'middle',700,true)
      +text(947,555,'Z   /   mm',muted,21,'end',500,true));
  }
  function fish(angle,target,z) {
    const dir=a=>[Math.cos(a*Math.PI/180),-Math.sin(a*Math.PI/180)];
    const point=(a,r)=>dir(a).map((n,i)=>[470,324][i]+n*r);
    const [tx,ty]=point(target,285),[x,y]=point(angle,229);
    const ticks=Array.from({length:72},(_,i)=>line(...point(i*5,222),...point(i*5,i%3?229:237),i%3?'#65727b':'#b7c7cd',i%3?1:2)).join('');
    const dial=ring(470,324,222,'#647380',1)+ticks+line(470,324,744,324,muted,2,'6 6')+
      text(761,331,'0°',muted,23)+line(470,324,tx,ty,green,3,'7 6')+dot(tx,ty,35,'#334830')+ring(tx,ty,35,green)+dot(tx,ty-8,9,green)+
      `<path d="M${tx-17} ${ty+16}q0 -22 17 -20q17 -2 17 20z" fill="${green}"/>`+text(tx+53,ty+8,'主宾',green,26);
    const plate=dot(470,337,197,'#0e1317')+dot(470,324,197,'#e1e9e9')+ring(470,324,182,'#7d9ea8',3)+ring(470,324,174,'#acc6c9')+dot(470,324,165,'#c9d7d9');
    const fins=`<path d="M-79 0Q-135 -13 -151 -62Q-179 0 -151 62Q-126 15 -79 0 M-70 -41Q-58 -91 15 -65L38 -35M-27 51L-60 71L35 62L48 44" fill="#c95c30" stroke="#a14a28" stroke-width="3"/>`;
    const body=`<path d="M-111 0Q3 -125 160 0Q3 125 -111 0" fill="url(#fishColor)" stroke="#a14a28" stroke-width="3"/>
    <path d="M94 -38Q62 0 94 38 M129 8L149 4" fill="none" stroke="#ba592d" stroke-width="4"/>
    <path d="M31 0L-14 30L-8 3Z" fill="#e16a30"/>${dot(110,-10,12,'#fff')}${dot(113,-10,7,'#1b2126')}${dot(115,-12,2,'#fff')}
    ${[-1,0,1].map(j=>Array.from({length:5},(_,i)=>`<path d="M${i*24-65+Math.abs(j)*10} ${j*27-10}q-13 10 0 20" fill="none" stroke="#a443224d" stroke-width="3"/>`).join('')).join('')}`;
    const graphic=`<g transform="translate(470 324) rotate(${-angle}) scale(${1+.08*z})">
      <ellipse cx="0" cy="${10+14*z}" rx="139" ry="51" fill="#3f444a33"/>${fins+body}
      <path d="M175 -14L205 0L175 14Z" fill="#253a33"/></g>`;
    const shift=Math.min(0,550-ty);
    return svg('fish','<g transform="translate(0 '+shift+')">'+dial+plate+graphic+dot(x,y,8,green)+ring(x,y,14,green)+'</g>'+text(58,86,'J4',muted,24,'start',600,true)+text(58,146,Math.round(angle)+'°',green,54,'start',600,true));
  }
  return {toast,fish,decision};
})();
