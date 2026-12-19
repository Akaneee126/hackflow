'use strict';
const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
const icons={
  terminal:'M4 6l6 6-6 6M12 18h8',share:'M9 8V5h11v11h-3 M20 5L10 15 M13 9H4v11h11v-8',
  next:'M6 5v14l10-7Z M19 5v14',full:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',close:'M6 6l12 12M18 6L6 18',
  play:'M7 4v16l13-8Z',pause:'M8 6v12M16 6v12',off:'M3 9v6h4l5 4V5L7 9H3 M16 10l5 5m0-5-5 5',
  volume:'M3 9v6h4l5 4V5L7 9H3 M16 9q3 3 0 6 M19 6q6 6 0 12',
  download:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
  chat:'M20 13a5 5 0 0 1-5 5H9l-6 3 1-6Q3 14 3 11V9a5 5 0 0 1 5-5h7a5 5 0 0 1 5 5zM8 11h.5m3.5 0h.5m3.5 0h.5',
  cpu:'M5 5h14v14H5zM9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  arm:'M3 21h13M6 21v-3h7v3M8 18l-4-7m7 7-3-7m-4 0a3 3 0 1 1 4 0M5 6l9-3m-5 6 6-2m0-4a2 2 0 1 1 0 4 2 2 0 1 1 0-4M16 7l2 3m-3 4 1-3 4-2 2 3m-7 2 2 3m5-5-1 3',
  toast:'M2 4l8-2 1 7a4 4 0 0 1-7 2zM8 14l2 6m-3 1 6-2 M22 6l-7-2-2 6a4 4 0 0 0 7 3zM16 16l-1 4m-2 0 5 2 M4 8l6-1m4 2 6 2',
  fish:'M6 12C12 3 18 6 22 12c-4 6-10 9-16 0ZM6 12 2 7v10zM17 11h.4M13 7q-3 5 0 10',
  bot:'M5 6h14q2 0 2 2v10q0 2-2 2H5q-2 0-2-2V8q0-2 2-2M12 3v3M8 11v3m8-3v3M1 11v4m22-4v4',
  replay:'M4 5v6h6M4 11a8 8 0 1 1 1 6',check:'M5 12l4 4L19 6',arrow:'M5 12h14M13 6l6 6-6 6',
  target:'M3 8V4h4m10 0h4v4m0 8v4h-4M7 20H3v-4M8 12a4 4 0 1 1 8 0 4 4 0 1 1-8 0'
};
function icon(name){
  return `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true" stroke="currentColor" fill="${name==='play'?'currentColor':'none'}" stroke-width="${name==='pause'?4:1.8}" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[name]}"/></svg>`;
}
$$('[data-i]').forEach(e=>e.outerHTML=icon(e.dataset.i));
const scenes=[
  ['desk','chat','桌面对话','VISION & DIALOGUE','从一句<em>「我渴了」</em>开始','演示桌面 · 预设对话与目标编号'],
  ['brain','cpu','后端决策','TASK PLANNING','把一句话拆成<em>可执行的动作</em>','预设模型输出 · 项目校验与 FakeArm 动作日志'],
  ['simulation','arm','抓取仿真','MUJOCO SIMULATION','锁定目标，<em>稳稳递到面前</em>','MuJoCo 录制 · 橙色圆柱代表 1 号瓶装水'],
  ['toast','toast','碰杯彩蛋','BONUS 01  /  TOAST','碰杯也懂<em>人情世故</em>','场景预览 · 对方杯口使用演示高度曲线'],
  ['fish','fish','鱼头对准','BONUS 02  /  TABLE MANNERS','鱼头一转，<em>主宾就位</em>','场景预览 · 已指定鱼头方向，按相对方位计算旋转角']
];
const trace=window.HACKFLOW_TRACE, robot=$('#robot'), panel=$('#panel'), scrub=$('#scrub'), music=$('#music');
const recording=new URLSearchParams(location.search).has('record');
const clamp=(v,lo=0,hi=1)=>Math.max(lo,Math.min(v,hi));
const pad=n=>String(n).padStart(2,'0'), clock=n=>pad(Math.floor(n/60))+':'+pad(Math.floor(n)%60);
const range=(el,n)=>{el.value=n;el.style.setProperty('--p',100*(n-el.min)/(el.max-el.min)+'%')};
const html=(el,s)=>{if(el._last!==s){el.innerHTML=s;el._last=s}};
const btn=(id,txt,ic='replay')=>`<button class="cmd" id="${id}">${icon(ic)}${txt}</button>`;
const title=(ic,name,extra)=>`<div class="ptitle">${icon(ic)}${name}<small>${extra}</small></div>`;
const data=(l,v)=>`<div class="data">${l}<b>${v}</b></div>`;
const bubble=(s,user=false)=>`<div class="bubble ${user?'user':''}">${user?'':'<div class="bot">'+icon('bot')+'</div>'}<p>${s}</p></div>`;
const choices=()=>`<div class="switcher">${[['delivery','递瓶水'],['tray','苹果入盘']].map(([id,t])=>`<button data-task="${id}" class="${id===task?'active':''}">${icon(id===task?'replay':'target')}${t}</button>`).join('')}</div>`;
let scene=-1, task='delivery', auto=true, playing=false, now=0, prevTime=0, sound=false, manual=null, inspected=null;
let lastMark='', lastStage=-1, rememberPlaying=false;
$('#chapters').innerHTML=scenes.map(([id,ic,name],i)=>`<a class="chapter" href="#${id}" data-scene="${i}">${icon(ic)}<div><small>0${i+1} &nbsp; ${clock(i*12)}</small>${name}</div></a>`).join('');
const bounds=[[129,120,351,521],[425,135,604,319],[645,235,874,465]];
$('#boxes').innerHTML=trace.delivery.candidates.map(({id,name},i)=>{
  const [x,y,r,b]=bounds[i];
  return `<button class="box" data-item="${id}" style="left:${x/10}%;top:${y/6}%;width:${(r-x)/10}%;height:${(b-y)/6}%" title="查看${name}的坐标"><span><b>#0${id}</b>${name}</span></button>`;
}).join('');
const boxes=$$('.box');
function mount(i){
  robot.pause();
  scene=i; manual=null; inspected=null; lastMark=''; lastStage=-1;
  const [id,ic,name,label,h1,note]=scenes[i];
  $$('#visual>div').forEach(e=>e.hidden=e.id!==id);
  $$('.chapter').forEach((e,n)=>{
    e.classList.toggle('active',i===n);
    if(i===n)e.setAttribute('aria-current','step');else e.removeAttribute('aria-current');
  });
  $('#label').textContent='0'+(i+1)+'   /   '+label;
  $('#headline').innerHTML=h1;
  $('#footnote').textContent=note;
  panel.dataset.source=note;
  if(i===0){
    if(task==='tray')$('#headline').innerHTML='一句话，<em>让苹果归位</em>';
    panel.innerHTML=title('chat','人机对话','预设回放')+'<div class="thread"></div><div class="status"></div>'+choices();
  }
  if(i===1){
    panel.innerHTML=title('cpu','决策路径','PLAN / '+trace[task].plan.length+' OPS')+'<div class="sequence"></div>'+choices();
  }
  if(i===2){
    panel.innerHTML=title('arm','A6 四轴机械臂','24 FPS')+`<div class="sequence">
      <div><div class="story" id="phase"></div><div class="detail" id="explain"></div></div>
      <div><div class="detail">目标中心高度</div><div class="big" id="height"></div></div>
      <div class="stats" id="pose"></div></div>`+btn('repeat','重播抓取');
  }
  if(i>2){
    const toast=i===3, item=trace[id];
    panel.innerHTML=title(ic,toast?'酒桌文化':'鱼头对准','技能预览')+`<div class="sequence">
      ${bubble(item.say)}
      <div><div class="detail">${toast?'杯口高度差':'腕部旋转角'}</div><div class="big" id="measure"></div>
      <div class="detail">${toast?'杯口至少低 25 mm。对方压低就跟降，抬杯时每步最多升 15 mm。':'找出鱼身长轴，计算鱼头与主宾的夹角。旋转后原位放回，手腕再回正。'}</div></div>
      <div><label class="stat" for="tune">${toast?'主宾杯口高度':'主宾方位'}<em id="tuned"></em></label>
      <input type="range" id="tune" min="${toast?50:-90}" max="${toast?180:90}" step="1"></div></div>
      ${btn('repeat','重播彩蛋')}`;
    $('#tune').oninput=e=>{
      pause();
      manual=+e.target.value;
      renderLocal(now-i*12);
    };
  }
}
function drawDesk(t) {
  const d=trace[task], delivery=task==='delivery';
  const show=delivery?[0,1.25,5,6.4]:[0,1.3];
  const lines=delivery?[d.ask,d.reply,d.command,d.say]:[d.command,d.say];
  const n=show.filter(v=>v<=t).length;
  const selected=inspected||(n>=2?d.target:0);
  const scan=$('#scan');
  scan.style.transform='translateY('+((t/.94)*650-100)+'%)';scan.style.opacity=t<.94?1:0;
  boxes.forEach((b,j)=>b.classList.toggle('chosen',selected===j+1));
  let talk=lines.slice(0,n).map((l,k)=>bubble(l,k%2===0)).join('');
  if(n%2===1)talk+='<div class="pending"><i class="light"></i>管家正在看桌面…</div>';
  html($('.thread'),talk);
  const item=d.candidates[selected-1];
  html($('#desk .hud'),item?`<b>#0${item.id}</b> ${item.name}<small>XY &nbsp;${item.center_px.join(' , ')} px</small>${inspected?'　'+item.xy_mm.join(', ')+' mm':''}`:'<b>03</b> 件桌面物品　·　点击查看坐标');
  html($('.status'),inspected?'正在查看 <em>'+item.name+'</em> 的像素与桌面坐标':n===lines.length?'<em>已生成动作计划</em>　抓取 → '+(delivery?'递送':'放入托盘'):n>=2?'对话记忆　<em>'+d.focus+'</em>':'已编号　瓶装水、苹果、杯子');
}
function decision(t){
  const d=trace[task],n=d.plan.length;
  const step=t<5.4?Math.floor(t/1.8):3+Math.min(n-1,Math.floor((t-5.4)*n/5.4));
  if(step===lastStage)return;
  lastStage=step;
  $('#brain').innerHTML=Art.decision(d,step);
  const entries=[
    ['理解指令','模型只选物品编号和技能。'],
    ['换算抓取点','从像素坐标映射到机械臂坐标。'],
    ['检查动作','检查技能、工作空间和速度上限。'],
    ['预演动作序列',task==='delivery'?'抓稳后递送，等 3 秒再松爪。':'抓起苹果，在托盘上方松爪。']
  ];
  $('.sequence').innerHTML=entries.map(([a,b],k)=>`<div class="flow ${step>k?'done':step===k?'on':''}"><span>${step>k?icon('check'):k+1}</span><div><b>${a}</b><small>${b}</small></div></div>`).join('');
}
const phases=[
 [0,'接近目标','俯视相机回读物体位置，逆运动学解算四轴关节角。'],
 [3.85,'垂直下探','夹爪对准橙色目标，沿竖直方向靠近。'],
 [5,'双指夹紧','两侧指尖接触目标，靠摩擦力夹持。'],
 [5.36,'抓稳抬升','抬离桌面，给横向搬运留出空间。'],
 [6.51,'跨过桌面','把目标送到绿色标记处，同时监测另外两个物体。'],
 [9.35,'到位松爪','在递送点上方张开夹爪。'],
 [9.86,'递送完成','夹爪撤回。两件非目标物品都留在原位。']
];
function simulation(t) {
  const [x,y,z]=window.ARM_XYZ[Math.min(Math.floor(t*24),287)];
  const phase=phases.filter(p=>p[0]<=t).pop();
  html($('#phase'),'<em>'+phase[1]+'</em>');
  html($('#explain'),phase[2]);
  html($('#height'),z.toFixed(1)+'<small>mm</small>');
  html($('#pose'),data('目标 X / Y',x.toFixed(1)+' / '+y.toFixed(1)+' mm')+data('仿真步长','2 ms')+data('目标质量','55 g'));
  html($('#simulation .hud'),'<b>01</b> 瓶装水 · 简化模型');
}
function bonus(t){
  const toast=scene===3;
  let a,b;
  if(toast){
    const d=trace.toast,k=clamp((t-.35)*1.05,0,11);
    const sample=arr=>arr[Math.floor(k)]+(arr[Math.ceil(k)]-arr[Math.floor(k)])*(k%1);
    b=manual??sample(d.other_cup_mm);
    a=manual===null?sample(d.arm_cup_mm):b-d.margin_mm;
    html($('#measure'),Math.round(b-a)+'<small>mm</small>');
    html($('#tuned'),Math.round(b)+' mm');
  }else{
    const u=clamp((t-2.2)/5);
    b=manual??trace.fish.rotation_deg;
    a=manual===null?b*u*u*(3-2*u):b;
    html($('#measure'),(a>0?'+':'')+Math.round(a)+'°');
    html($('#tuned'),b+'°');
  }
  range($('#tune'),b);
  const z=manual===null?clamp(Math.min(t-1,8.8-t)):0;
  const key=a.toFixed(1)+'/'+b.toFixed(1)+'/'+z.toFixed(2);
  if(key!==lastMark)$(toast?'#toast':'#fish').innerHTML=toast?Art.toast(a,b):Art.fish(a,b,z);
  lastMark=key;
}
function renderLocal(t) {
  [drawDesk,decision,simulation,bonus,bonus][scene](t);
}
function render(time,seek=false){
  now=clamp(time,0,60);
  const i=Math.min(4,Math.floor(now/12));
  const changed=scene!==i;
  if(changed)mount(i);
  const local=now-i*12;
  if(i===2&&!recording){
    if(changed||seek||Math.abs(robot.currentTime-local)>.23)robot.currentTime=local;
    if(playing&&robot.paused&&local<11.95)robot.play().catch(()=>{});
  }
  if(sound&&playing&&!recording&&(seek||Math.abs(music.currentTime-now)>.28))music.currentTime=now;
  renderLocal(local);
  const progress=auto?now:local;
  scrub.max=auto?60:12;
  range(scrub,progress);
  $('#elapsed').textContent=clock(progress>+scrub.max-.03?+scrub.max:progress);
  $('#total').textContent=clock(+scrub.max);
  $('#tour').setAttribute('aria-pressed',auto);
}
if(recording){
  document.body.classList.add('recording');
  window.renderFrame=async t=>{
    render(t);
    if(scene===2){
      if(robot.readyState<1)await new Promise(r=>robot.addEventListener('loadedmetadata',r,{once:true}));
      const v=Math.min(t-24+.005,11.99);
      if(robot.currentTime!==v)await new Promise(resolve=>{
        robot.addEventListener('seeked',resolve,{once:true});robot.currentTime=v;
      });
    }
  };
  render(0);
}

function setPlayback(on){
  playing=on;
  const label=playing?'暂停':'播放';
  $('#play').innerHTML=icon(playing?'pause':atEnd()?'replay':'play');
  $('#play').setAttribute('aria-label',label);
  $('#play').title=label+'  (空格)';
}
function atEnd(){return scene>=0&&(auto?now>=59.998:now>=scene*12+11.998)}
function pause(){
  setPlayback(false);robot.pause();music.pause();
}
function play(){
  if(atEnd())now=auto?0:scene*12;
  manual=null;inspected=null;
  setPlayback(true);prevTime=performance.now();
  render(now,true);
  if(sound)music.play().catch(()=>toggleMusic(false));
}
function tick(time){
  if(playing){
    const delta=clamp((time-prevTime)/1000,0,.15);
    const end=auto?60:scene*12+11.999;
    if(scene===2&&robot.readyState<3&&!robot.error&&!robot.ended){
      if(sound)music.pause();
    }else{
      if(sound&&music.paused)music.play().catch(()=>toggleMusic(false));
      render(Math.min(now+delta,end));
      if(now>=end)pause();
    }
  }
  prevTime=time;
  requestAnimationFrame(tick);
}
function toggleMusic(on){
  sound=on;$('#sound').innerHTML=icon(sound?'volume':'off');
  $('#sound').title=sound?'关闭配乐':'打开配乐';
  $('#sound').setAttribute('aria-label',$('#sound').title);
  if(!on){music.pause();return}
  music.volume=.75;
  if(!playing)play();
  else{music.currentTime=now;music.play().catch(()=>toggleMusic(false))}
}
function route(){
  const id=location.hash.slice(1),apple=id==='tray'||id==='tray-plan';
  const i=apple?(id==='tray'?0:1):scenes.findIndex(s=>s[0]===id);
  task=apple?'tray':'delivery';auto=i<0;
  scene=-1;now=12*Math.max(i,0);play();
  requestAnimationFrame(()=>window.scrollTo(0,0));
}
function go(i,chain=false){
  if(i>1)task='delivery';
  if(chain)task='delivery';
  const key=task==='tray'?['tray','tray-plan'][i]:scenes[i][0];
  history.replaceState(null,'',chain?location.pathname+location.search:'#'+key);
  auto=chain;scene=-1;now=12*i;play();
}
function seek(n){
  manual=null;inspected=null;prevTime=performance.now();
  render(auto?n:12*scene+Math.min(11.999,n),true);
  if(atEnd())pause();else setPlayback(playing);
}
function notify(s){
  $('#notice').textContent=s;$('#notice').hidden=false;
  clearTimeout(notify.timer);notify.timer=setTimeout(()=>$('#notice').hidden=true,2000);
}
function bind(){
  $('#chapters').onclick=e=>{
    const a=e.target.closest('.chapter');if(!a)return;
    e.preventDefault();go(+a.dataset.scene);
  };
  $('#play').onclick=()=>playing?pause():play();
  $('#next').onclick=()=>go((scene+1)%5,auto);
  $('#tour').onclick=()=>{
    auto=!auto;
    if(auto&&task==='tray'){go(0,true);return}
    const key=task==='tray'?['tray','tray-plan'][scene]:scenes[scene][0];
    history.replaceState(null,'',auto?location.pathname+location.search:'#'+key);
    if(auto&&!playing)play();else render(now);
  };
  $('#sound').onclick=()=>toggleMusic(!sound);
  if(!document.fullscreenEnabled)$('#full').hidden=true;
  $('#full').onclick=async()=>{
    try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
    catch{notify('当前浏览器未允许全屏')}
  };
  scrub.oninput=e=>seek(+e.target.value);
  panel.onclick=e=>{
    const tab=e.target.closest('[data-task]');
    if(tab){task=tab.dataset.task;go(scene)}
    if(e.target.closest('#repeat'))go(scene,auto);
  };
  $('#boxes').onclick=e=>{
    const b=e.target.closest('button');if(!b)return;
    if(inspected===+b.dataset.item){play();return}
    pause();inspected=+b.dataset.item;drawDesk(now);
  };
  window.addEventListener('hashchange',route);
  window.addEventListener('keydown',e=>{
    if($('#dialog').open||e.target.matches('input,button,a')||e.altKey||e.ctrlKey||e.metaKey)return;
    if(e.code==='Space'){e.preventDefault();$('#play').click()}
    if(e.key==='ArrowRight')go((scene+1)%5,auto);
    if(e.key==='ArrowLeft')go((scene+4)%5,auto);
  });
  let resume=false;
  document.addEventListener('visibilitychange',()=>{
    if(document.hidden){resume=playing;pause()}else if(resume){resume=false;play()}
  });
  const dialog=$('#dialog');
  const origin=location.protocol==='file:'?'https://akaneee126.github.io/hackflow/':new URL('./',location.href).href;
  const urls=[['','完整演示 · 60 秒'],...scenes.map(([id,ic,name])=>['#'+id,name]),['#tray','苹果入盘'],['console.html','前端调试台'],['media/hackflow.mp4','MP4 视频']];
  $('#links').innerHTML=urls.map(([path,name])=>`<button data-url="${origin+path}">${name}<span>复制链接</span></button>`).join('');
  $('#share').onclick=()=>{rememberPlaying=playing;pause();dialog.showModal()};
  $('#links').onclick=async e=>{
    const button=e.target.closest('button');if(!button)return;
    try{
      await navigator.clipboard.writeText(button.dataset.url);
      button.querySelector('span').textContent='已复制 ✓';
      setTimeout(()=>{button.querySelector('span').textContent='复制链接'},2000);
    }catch{
      let field=$('#links input');
      if(!field){field=document.createElement('input');field.readOnly=true;$('#links').append(field)}
      field.value=button.dataset.url;field.select();
    }
  };
  $('#close').onclick=()=>dialog.close();
  dialog.onclose=()=>{if(rememberPlaying)play()};
  dialog.onclick=e=>{if(e.target===dialog)dialog.close()};
}
if(!recording){
  bind();route();
  requestAnimationFrame(tick);
}
