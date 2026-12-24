const $=id=>document.getElementById(id), v=$('v'),d=window.GAME6, q=new URLSearchParams(location.hash.slice(1)), arr=atob(window.GAMEFRAMES);
const fmt=(x,n=2)=>x==null?'—':Number(x).toFixed(n).replace('.',','), clock=x=>String(Math.floor(x/60)).padStart(2,'0')+':'+String(Math.floor(x%60)).padStart(2,'0');
let cam=d.resolution[q.get('cam')]?q.get('cam'):'left',mode='',frame=Math.max(0,Math.min(d.n-1,Number(q.get('frame')||259)|0)),auto=q.get('play')==='1',changing=true,drag=false,was=false,active=-1,stat,cont;
const word={'':'UR10e · NVIDIA','atlas-':'Прежняя модель','real-':'Запись'};
function at(c,n,g){let i=2*((d.scopes.indexOf(c)*d.n+n)*d.series.length+d.series.indexOf(g));let x=arr.charCodeAt(i)+256*arr.charCodeAt(i+1);return x===65535?'—':fmt(x/100)}
function sync(n){
 frame=Math.max(0,Math.min(d.n-1,n|0));$('seek').value=frame;
 $('pos').textContent=clock(frame/d.hz)+' / '+clock(Math.round(d.n/d.hz))+' · '+(frame+1);
 let i=d.steps.findIndex(m=>frame>=m.start&&frame<m.end);
 if(i!==active){active=i;let m=d.steps[i];
  $('now').textContent=m?m.san+' · '+fmt(m.duration_s,1)+' с':'Финал';
  $('detail').textContent=m?'Исполнение '+fmt(m.active_s,1)+' с · '+fmt(m.path_m,2)+' м':'50 полуходов';
  [...$('moves').children].forEach((b,j)=>b.classList.toggle('active',i===j));
  if(m){let b=$('moves').children[i],box=$('moves'),y=b.getBoundingClientRect().top-box.getBoundingClientRect().top;if(y<0||y>box.clientHeight-b.offsetHeight)box.scrollTop+=y-box.clientHeight/2}
 }
 $('frameInfo').textContent='Ошибка RGB на этом кадре для NVIDIA · весь кадр '+at(cam,frame,'all')+' · рабочая зона '+at(cam,frame,'work')+' · фон '+at(cam,frame,'background');
}
function table(){
 let c=$('area').value==='total'?'total':cam;
 $('metrics').innerHTML=[['all','Весь кадр'],['work','Рабочая зона'],['background','Фон'],['robot','Робот']].map(([key,title])=>'<tr><td>'+title+'</td><td>'+(stat?fmt(stat[c][key].mae):'…')+'</td><td>'+fmt(d.overall[c][key].mae)+'</td><td>'+(cont?.[c]?.[key]?.mean_px!=null?fmt(cont[c][key].mean_px):'—')+'</td></tr>').join('')
}
function go(){auto=true;v.playbackRate=+$('speed').value;v.play().catch(e=>{if(e.name!=='AbortError'){$('err').textContent='Нажмите «Пуск».';auto=false}})}
function change(){
 changing=true;v.pause();$('err').textContent='';
 let [w,h]=d.resolution[cam];$('stage').style.aspectRatio=w+'/'+h;$('player').style.setProperty('--ratio',w/h);
 $('status').textContent=word[mode]+' · '+w+' × '+h;
 document.querySelectorAll('[data-c]').forEach(x=>x.classList.toggle('active',x.dataset.c===cam));
 document.querySelectorAll('[data-m]').forEach(x=>x.classList.toggle('active',x.dataset.m===mode));
 v.classList.toggle('ref',mode==='real-');
 $('direct').href='game6/'+cam+'.mp4';
 v.src='game6/'+mode+cam+'.mp4';v.load();table();sync(frame);
}
function jump(n,resume=false){
 auto=resume;v.pause();sync(n);
 if(v.readyState){changing=true;v.currentTime=(frame+.3)/d.hz;if(!v.seeking){changing=false;if(auto)go()}}
}
v.onloadedmetadata=()=>jump(frame,auto);
v.onseeked=()=>{changing=false;if(auto&&!drag&&v.paused)go()};
v.onplay=()=>{$('toggle').textContent='Пауза';$('err').textContent=''};
v.onpause=()=>{$('toggle').textContent='Пуск'};
v.onended=()=>{auto=false;sync(d.n-1)};
v.onerror=()=>{$('err').textContent='Не удалось открыть выбранное видео. Проверьте соединение и обновите страницу.'};
function update(t,m){if(!v.paused&&!changing&&!drag)sync(Math.floor((m?m.mediaTime:v.currentTime)*d.hz+1e-4)); if(v.requestVideoFrameCallback)v.requestVideoFrameCallback(update)}
if(v.requestVideoFrameCallback)v.requestVideoFrameCallback(update);else v.ontimeupdate=()=>update();
v.onclick=$('toggle').onclick=()=>{if(v.paused){if(frame===d.n-1)jump(0,true);else go()}else{auto=false;v.pause()}};
$('speed').onchange=()=>v.playbackRate=+$('speed').value;
$('prev').onclick=()=>jump(frame-1);$('next').onclick=()=>jump(frame+1);
$('seek').onpointerdown=()=>{drag=true;was=!v.paused;v.pause()};
$('seek').oninput=e=>jump(+e.target.value);
$('seek').onchange=()=>{if(drag){drag=false;jump(frame,was)}};
$('seek').onpointerup=()=>{if(drag){drag=false;jump(frame,was)}};
$('seek').onpointercancel=()=>{drag=false};
$('fs').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('player').requestFullscreen();
for(let b of document.querySelectorAll('[data-c]'))b.onclick=()=>{cam=b.dataset.c;change()};
for(let b of document.querySelectorAll('[data-m]'))b.onclick=()=>{mode=b.dataset.m;change()};
d.steps.forEach((s,i)=>{let b=document.createElement('button');b.innerHTML='<span>'+s.san+'</span><em>'+fmt(s.duration_s,1)+'</em>';b.onclick=()=>jump(s.start,auto);$('moves').append(b)});
$('area').onchange=table;
document.onkeydown=e=>{if(/INPUT|SELECT/.test(e.target.tagName))return;let a={Space:'toggle',ArrowLeft:'prev',ArrowRight:'next',KeyF:'fs'}[e.code];if(a){e.preventDefault();$(a).click()}};
$('rt').textContent=clock(Math.round(d.render.production.cold))+' · '+fmt(d.render.times_realtime)+'× реального времени';
$('perf').textContent=fmt(d.render.production.cold)+' с от запуска до готовности четырёх роликов. Средний полуход '+fmt(d.summary.mean,1)+' с, медиана '+fmt(d.summary.median,1)+' с.';
Promise.all(['atlas','check'].map(key=>fetch('game6/'+key+'.json',{cache:'no-store'}).then(x=>x.json()))).then(([a,b])=>{stat=a;cont=b.contours;table();if(!cont){const refresh=setInterval(async()=>{try{let fresh=await (await fetch('game6/check.json',{cache:'no-store'})).json();if(fresh.contours){cont=fresh.contours;table();clearInterval(refresh)}}catch{}},90000)}});change()
if(q.get('play')==='1'){
 let start=null;
 const visible=()=>{if(v.paused||v.readyState<2||document.hidden)return;
 if(start===null)start=v.currentTime;
 if(v.currentTime>=start+3){
  v.removeEventListener('timeupdate',visible);
  fetch('observed/'+[screen.width,screen.height,v.videoWidth,v.videoHeight,Math.round(start*d.hz),Math.round(v.currentTime*d.hz)].join('-')).catch(()=>{});
 }};
 v.addEventListener('timeupdate',visible);
}
