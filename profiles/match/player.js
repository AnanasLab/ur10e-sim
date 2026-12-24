'use strict';
(() => {
const $=id=>document.getElementById(id), by=selector=>Array.from(document.querySelectorAll(selector)), D=window.GAME6, V=window.GAMECHECK;
if(!D){$('fatal').hidden=false;$('fatal').textContent='Не удалось загрузить статистику из папки game6 рядом с HTML.';return}
const video=$('film'), cams=D.scopes, N=D.n, F=D.hz, last=N-1, steps=D.steps, end=steps.at(-1).end, summary=D.summary, timing=D.render, full=/^https?:$/.test(location.protocol)&&document.documentElement.hasAttribute('data-stream');
const names=['Все камеры','Запястье','Плечо','Слева','Справа'];
const ico=id=>'<svg aria-hidden="true"><use href="#i-'+id+'"/></svg>';
const cl=(v,x=0,y=last)=>Math.max(x,Math.min(y,v)), numeric=v=>typeof v==='number'&&Number.isFinite(v);
const fmt=(v,d=1)=>numeric(v)?v.toFixed(d).replace('.',','):'—';
const int=n=>n.toLocaleString('ru-RU').replaceAll(' ',' ');
function clock(seconds,tenths=true){
 let t=Math.round(seconds*10),s=Math.floor(t/10);
 return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0')+(tenths?','+t%10:'');
}
const bytes=Uint8Array.from(atob(window.GAMEFRAMES),x=>x.charCodeAt(0)), grid=new Uint16Array(bytes.buffer);
function val(cam,f,group){
 const v=grid[(cam*N+f)*D.series.length+group];return v===65535?null:v/100;
}
function press(id,attr,value){by('#'+id+' button').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset[attr]===String(value))))}
const smove=m=>m.san.replace(/^\d+[.…]/,'');
const loc=new Uint8Array(N);
steps.forEach((m,i)=>loc.fill(i,m.start,m.end));loc.fill(50,end);
let cam=0,frame=0,mode='pair',matte=false,scope='total',units='mae',split=.5,loaded='',movie='',wantPlay=false,changing=false,latch=null,drag=false,dragPlay=false,bufferTimer=0,active=-1,art='',width0=0,follow=true;
const modeSel=$('mode'),rateSel=$('rate'),qa=$('quality'),seek=$('seek');
function boardFor(fen) {
 const cells={};
 fen.split(' ')[0].split('/').forEach((rank,row)=>{
   let file=0;
   for(const c of rank){
    if(/\d/.test(c))file+=Number(c); else cells[String.fromCharCode(97+file++)+(8-row)]=c;
   }
 });
 return cells
}
function movePhase(f,i) {
 const m=steps[i];
 if(!m)return ['Финал','0–1',null];
 if(f<m.confirm)return [f<m.plan?'Осмотр позиции':'Планирование',m.uci,null];
 if(f>=m.press)return ['Возврат',m.uci,null];
 if(f>=m.buttonStart)return [f<m.button?'К часам':'Нажатие часов',m.uci,null];
 for(const t of m.moves){
   const label=t.target?t.source+t.target:t.source+'×';
   if(f<t.approach)return ['Подготовка',label,t];
   if(f<t.lift)return ['Захват',label,t];
   if(f<t.land)return [t.target?'Перенос':'Снятие с доски',label,t];
   if(f<t.release)return ['Отпускание',label,t];
 }
 return ['К часам',m.uci,null];
}
function board(m,f){
 const bp=m?m.fenBefore:steps.at(-1).fen, pieces=boardFor(bp);
 if(m)for(const t of m.moves){
    if(f>=t.lift)delete pieces[t.source];
    if(f>=t.land&&t.target)pieces[t.target]=t.piece;
 }
 const symbol={k:'♚',q:'♛',r:'♜',n:'♞',b:'♝',p:'♟'};
 let html='';const marks=m?m.uci:'';
 for(let row=8;row;row--)for(let col=0;col<8;col++){
   const box=String.fromCharCode(col+97)+row,c=pieces[box];
   const bg=(row+col)%2?'dark':'',fg=c&&c===c.toUpperCase()?'wc':'';
   html+='<i class="'+bg+' '+fg+' '+(box===marks.slice(0,2)?'src':box===marks.slice(2,4)?'dst':'')+'">'+(c?symbol[c.toLowerCase()]+'\uFE0E':'')+'</i>';
 }
 if(art!==html){
   art=html;$('board').innerHTML=html;
   $('board').setAttribute('aria-label',m?'Доска, '+m.san+', '+m.uci.slice(0,2)+' — '+m.uci.slice(2,4):'Итоговая позиция');
 }
}
function gotoBtn(text,f,more=''){
 const b=document.createElement('button');b.textContent=text;
 b.title=(more?more+' · ':'')+clock(f/F);b.onclick=()=>jump(f);
 return b
}
function followJump(force=false){
 const box=$('moves'),item=box.querySelector('.active');
 if(!item)return;
 const d=box.getBoundingClientRect(),b=item.getBoundingClientRect();
 if(force||b.top<d.top+3||b.bottom>d.bottom-3)box.scrollTop+=b.top-d.top-d.height*.46+b.height*.5;
}
function moveList(){
 let row;
 steps.forEach((m,i)=>{
   if(i%2===0){
      row=document.createElement('div');row.className='moveRow';row.innerHTML='<span>'+Math.floor(i/2+1)+'</span>';$('moves').appendChild(row)
   }
   const button=gotoBtn(smove(m),m.start,m.san+' · '+fmt(m.duration_s)+' с');button.dataset.i=i;
   button.innerHTML+='<span>'+fmt(m.duration_s)+'</span>';button.setAttribute('aria-label',m.san+' · '+fmt(m.duration_s)+' с');row.appendChild(button);
   const bar=gotoBtn('',m.start,m.san+' · '+fmt(m.duration_s)+' с');
   bar.dataset.i=i;bar.style.setProperty('--pct',100*m.duration_s/Math.max(...steps.map(m=>m.duration_s))+'%');
   bar.setAttribute('aria-label',m.san+' · '+fmt(m.duration_s)+' с');
   bar.onpointerenter=bar.onfocus=()=>{$('hoverMove').textContent=m.san+' · '+fmt(m.duration_s)+' с'};
   bar.onpointerleave=bar.onblur=()=>{$('hoverMove').textContent='Нажмите, чтобы перейти'};
   bar.onclick=()=>{jump(m.start);$('player').scrollIntoView({block:'nearest'})};
   $('moveChart').appendChild(bar)
 })
}
function updateMove(i,f) {
 const m=steps[i];
 if(i!==active){
    active=i;
    by('#moves button,#moveChart button').forEach(el=>{
      const hit=+el.dataset.i===Math.min(i,49);
      el.classList.toggle('active',hit);
      if(hit)el.setAttribute('aria-current','step');else el.removeAttribute('aria-current');
    });
    if(follow)followJump();
    $('moveName').textContent=m?m.san:'0–1';
    $('moveNum').textContent=m?'Полуход '+m.ply+' / 50':'Партия окончена';
    $('phaseJump').replaceChildren();
    if(m){
       $('phaseJump').append(gotoBtn('Начало',m.start));
       m.moves.forEach(t=>$('phaseJump').append(gotoBtn(!t.target?'Взятие':m.san.includes('O-O')?(t.piece.toLowerCase()==='k'?'Король':'Ладья'):'Перенос',t.lift)));
       $('phaseJump').append(gotoBtn('Часы',m.button))
    }else $('phaseJump').append(gotoBtn('Последний ход',steps.at(-1).start),gotoBtn('В начало',0));
    $('detail').textContent=m?'Исполнение '+fmt(m.active_s)+' с · путь '+fmt(m.path_m,2)+' м':'25 ходов · 50 полуходов';
 }
 const [phase,pair]=movePhase(f,i);
 $('phase').textContent=phase;
 let label=m?pair.slice(0,2)+ico('arr')+(pair.endsWith('×')?'вбок':pair.slice(2)):'0–1';
 if($('fromTo').dataset.label!==pair){$('fromTo').innerHTML=label;$('fromTo').dataset.label=pair}
 const a=m?m.start:end,b=m?m.end:N;
 $('fill').style.width=100*(f-a+1)/(b-a)+'%';
 $('elapsed').textContent=fmt((f-a)/F)+' / '+fmt((b-a)/F)+' с';
 board(m,f);
 $('before').disabled=f===0;$('after').disabled=i>=50;
 const atCut=D.parts.find(p=>p.start>0&&Math.abs(f-p.start)<16);
 $('annotation').textContent=atCut?'Склейка · сеанс '+(atCut.session+1):f>=18564&&f<18633?'В кадре рука человека':matte?'Фон затемнён':mode==='delta'?'Разница двух видеопотоков':'';
}
function metrics(){
 const k=cams[cam],i=loc[frame],m=steps[i];
 const value=(x,j)=>scope==='frame'?val(cam,frame,j):scope==='total'?D.overall[k][x].mae:(m?m.errors:D.endStats)[k][x];
 const note=scope==='frame'?'Кадр '+int(frame+1):scope==='total'?'Вся партия':m?m.san:'Финал';
 $('scopeTitle').textContent=names[cam]+' · '+note+' · шкала 0–255';
 ['all','work','background'].forEach((x,j)=>{
   const n=value(x,j);$('metric'+j).textContent=fmt(n,2);
   $('meter'+j).style.width=(numeric(n)?100*n/255:0)+'%';
   $('metric'+j).parentElement.title=numeric(n)?'Средняя абсолютная ошибка '+fmt(n,2)+' из 255':'В кадре нет пикселей этой области';
 })
}
function update(f,force=false){
 f=cl(Math.round(f));if(!force&&f===frame)return;
 frame=f;seek.value=frame;
 $('stamp').textContent=clock(frame/F);
 $('frameNum').textContent='№ '+int(frame+1);
 $('prevframe').disabled=!frame;$('nextframe').disabled=frame===last;
 $('head').style.left=(frame/last*100)+'%';
 updateMove(loc[frame],frame);
 metrics();
}
function chart(){
 const area=$('trace'),w=Math.round(area.clientWidth),h=area.clientHeight;
 if(!w||!h)return;
 let d=Math.min(devicePixelRatio||1,2);
 area.width=w*d;area.height=h*d;const c=area.getContext('2d');c.scale(d,d);
 c.clearRect(0,0,w,h);
 const series=[];
 for(let x=0;x<w;x++){
  const a=Math.floor(x*N/w),b=Math.max(a+1,Math.floor((x+1)*N/w));let sum=0;
  for(let j=a;j<b;j++)sum+=val(cam,j,0);series.push(sum/(b-a));
 }
 const max=Math.max(42,...series)*1.035;
 c.beginPath();
 series.forEach((y,x)=>c.lineTo(x+.5,h-1-y*(h-3)/max));
 c.strokeStyle='#b0d19f';c.lineWidth=1.3;c.stroke();
 c.lineTo(w,h);c.lineTo(0,h);c.closePath();c.fillStyle='#a5de892d';c.fill();
 for(const m of steps){
   if(!m.start)continue;
   c.fillStyle=m.ply%2?'#fafaf945':'#fafaf929';
   c.fillRect(Math.round(m.start*w/N),h-(m.ply%2?10:5),1,m.ply%2?10:5);
 }
 for(const cut of D.parts.slice(1)){
   c.fillStyle='#ebc38b';c.fillRect(Math.round(cut.start*w/N),2,1.7,h-2)
 }
}
function displaySource(){
 const hd=movie!=='all'&&movie!=='grid'&&movie!=='';let w=video.videoWidth/2,h=video.videoHeight*2/3;
 if(!w||!h)return null;
 let x=0,y=0,span=w,rows=h;
 if(!hd&&cam){
   span=w/2;const top=span*9/16;
   x=(cam-1)%2*span;
   if(cam>2){y=top;rows=h-top}else rows=top;
 }
 return {x,y,span,rows,w,h};
}
function draw(){
 if(video.readyState<2||changing||video.seeking||movie!==loaded)return;
 const z=displaySource();if(!z)return;
 const {x,y,span,rows,w,h}=z;
 const render=(c,what)=>{
   const b=c.getContext('2d',{alpha:false});
   if(c.width!==span||c.height!==rows){c.width=span;c.height=rows;c.style.setProperty('--ratio',span+'/'+rows)}
   b.globalAlpha=1;b.globalCompositeOperation='source-over';
   b.drawImage(video,x+(what==='sim'?w:0),y,span,rows,0,0,span,rows);
   if(what==='wipe'||what==='delta'){
     const start=what==='wipe'?Math.round(span*split):0;
     if(what==='delta')b.globalCompositeOperation='difference';
     if(start<span)b.drawImage(video,x+w+start,y,span-start,rows,start,0,span-start,rows);
     b.globalCompositeOperation='source-over';
   }
   if(matte){
     b.globalCompositeOperation='multiply';b.globalAlpha=.78;
     b.drawImage(video,x/2,h+y/2,span/2,rows/2,0,0,span,rows);
     b.globalAlpha=1;b.globalCompositeOperation='source-over';
   }
 };
 render($('viewA'),mode==='pair'?'real':mode);
 if(mode==='pair')render($('viewB'),'sim');
}
function layout(){
 $('stage').classList.toggle('single',mode!=='pair');$('panelB').hidden=mode!=='pair';
 $('tagA').textContent=mode==='sim'?'Рендер':mode==='delta'?'Разница':'Запись';
 $('tagA').classList.toggle('blue',!['sim','delta'].includes(mode));
 $('split').hidden=$('wipeTag').hidden=mode!=='wipe';$('rail').style.left=(split*100)+'%';
 $('mask').setAttribute('aria-pressed',String(matte));
 modeSel.value=mode;
 $('mask').title=matte?'Вернуть фон (M)':'Затемнить фон (M)';
 const s=displaySource();
 const r=s?(' · '+Math.round(s.span)+' × '+Math.round(s.rows)):'';
 $('which').textContent='Studio · '+(cam?names[cam]:'4 камеры')+' · 15 Гц'+r+(loaded==='all'?' · превью':loaded==='grid'?' · HD, сетка':loaded?' · HD':'');
 press('cameras','k',cam);press('scope','s',scope);
 draw();update(frame,true);requestAnimationFrame(chart)
}
function playState(){
 const state=!video.paused&&!video.ended;
 $('play').innerHTML=ico(state?'pause':'play');
 $('play').setAttribute('aria-label',state?'Пауза':'Воспроизвести');
}
function wait(a){
 clearTimeout(bufferTimer);$('waiting').hidden=true;
 if(a)bufferTimer=setTimeout(()=>{$('waiting').textContent='Загрузка видео…';$('waiting').hidden=false},350)
}
function play(){
 if(video.ended||frame>=last){jump(0,false);wantPlay=true}
 if(changing){wantPlay=true;return}
 wantPlay=true;video.playbackRate=Number(rateSel.value);
 video.play().catch(e=>{if(e.name!=='AbortError'){wantPlay=false;playState();$('annotation').textContent='Нажмите ▶ для воспроизведения'}})
}
function pause(){wantPlay=false;video.pause();playState()}
function toggle(){if(!video.paused||wantPlay)pause();else play()}
function jump(f,stop=true){
 if(stop)pause();
 const aim=cl(Math.round(f));latch=aim;update(aim,true);
 if(changing||video.readyState<1)return;
 video.currentTime=(aim+.13)/F;
 if(!video.seeking){latch=null;draw()}
}
function source(){
 const next=full&&qa.value==='hd'?(cam?cams[cam]:'grid'):'all';
 qa.hidden=!full;
 if(next===movie){layout();return}
 changing=true;movie=next;loaded='';latch=frame;
 video.pause();wait(true);
 video.src='game6/'+next+'.mp4';video.load();
 layout()
}
function setCam(i){
 if(!Number.isInteger(i)||i<0||i>4)return;
 cam=i;source();table();chart()
}
function filmEvents(){
 video.addEventListener('loadedmetadata',()=>{
   if(Math.abs(video.duration-D.n/D.hz)>.05){$('fatal').textContent='Длительность видео не соответствует партии.';$('fatal').hidden=false;return}
   changing=false;loaded=movie;if(movie!=='all')$('fatal').hidden=true;video.playbackRate=Number(rateSel.value);layout();
   jump(latch??frame,false);if(wantPlay)play()
 });
 video.addEventListener('seeked',()=>{
    if(changing||video.seeking)return;
    const f=cl(Math.floor(video.currentTime*F+.0005));
    if(latch!==null&&Math.abs(latch-f)>1){video.currentTime=(latch+.13)/F;return}
    update(latch??f,true);latch=null;draw();wait(false)
 });
 video.addEventListener('play',playState);video.addEventListener('pause',playState);
 video.addEventListener('waiting',()=>wait(true));
 video.addEventListener('playing',()=>wait(false));
 video.addEventListener('loadeddata',()=>{wait(false);draw()});
 video.addEventListener('canplay',()=>{wait(false);draw()});
 video.addEventListener('ended',()=>{wantPlay=false;playState();update(last,true);draw()});
 video.addEventListener('error',()=>{
    if(movie!=='all'){qa.value='lite';source();$('fatal').textContent='Не удалось загрузить HD. Включено превью. Выберите HD, чтобы повторить.';$('fatal').hidden=false;return}
    wait(false);$('fatal').hidden=false;$('fatal').textContent='Не удалось прочитать game6/all.mp4. Откройте страницу вместе с папкой game6 в браузере.'
 });
 const sync=(time,info)=>{
   if(!changing&&!video.seeking&&latch===null&&!video.paused){
     update(info?Math.round(info.mediaTime*F):Math.floor(video.currentTime*F));draw()
   }
   if(video.requestVideoFrameCallback)video.requestVideoFrameCallback(sync);else requestAnimationFrame(sync)
 };
 sync()
}

function table(){
 press('metricChoice','v',units);
 const items=units==='mae'?D.overall:V.contours;
 const txt=units==='mae'?'MAE':'пикс.';
 $('camTable').innerHTML='<thead><tr><th>Камера</th><th>Кадр</th><th>Рабочая зона</th><th>Фон</th></tr></thead><tbody>'+cams.map((k,i)=>{
    const a=items[k];
    return '<tr class="'+(cam===i?'here':'')+'"><td><button data-cam="'+i+'">'+names[i]+'</button></td>'+['all','work','background'].map(g=>'<td>'+fmt(a[g][units==='mae'?'mae':'mean_px'],2)+'</td>').join('')+'</tr>'
 }).join('')+'</tbody>';
 $('measureNote').textContent=units==='mae'?'В среднем на пиксель, по каналам RGB. Маска охватывает '+fmt(100*D.overall.total.work.pixels/D.overall.total.all.pixels)+'% площади всех изображений. Нажмите на камеру в таблице, чтобы перейти к видео.':'По готовым MP4. Для каждой точки контура ищется ближайшая в другом изображении. Показано среднее по точкам в обоих направлениях. В него попадают и пропавшие детали. Это не ошибка положения фигур или калибровки.';
}
function facts(){
 const S=D.summary,R=D.render;
 $('headTime').textContent=clock(R.median);
 $('headSpeed').textContent=fmt(R.times_realtime)+'×';
 $('headDuration').textContent=clock(S.duration);
 $('totalTime').textContent=' / '+clock(S.duration);
 $('figures').innerHTML=['Весь кадр','Рабочая зона','Фон'].map((title,i)=>'<div><span>'+title+'</span><strong><b id="metric'+i+'" style="font-weight:inherit">—</b><small>/ 255</small></strong><div class="strength"><i id="meter'+i+'"></i></div></div>').join('');
 $('perfRows').innerHTML=[['RGB четырёх камер',R.median],['Готовые MP4 и ошибки',R.production.cold],['Длина записи',S.duration]].map(([title,t])=>'<div class="perfRow"><span>'+title+'</span><div><i style="width:'+(100*t/S.duration)+'%"></i></div><b>'+clock(t)+'</b><strong>'+fmt(S.duration/t)+'×</strong></div>').join('');
 $('perfText').textContent='Медиана трёх полных проходов после прогрева — '+fmt(R.median,2)+' с, или '+fmt(R.median_fps)+' комплекта в секунду. Результаты по отдельности — '+R.rgb.map(a=>fmt(a.wall,2)).join(' · ')+' с. С запуском процессов медиана '+fmt(R.median_cold,2)+' с. Второй замер выполнен отдельно один раз. Он включает запуск, рендер, чтение кадров, маски, расчёт RGB и кодирование H.264. В эти цифры не входит подготовка траекторий и сборка плеера.';
 const stats=[['Средний полуход',fmt(S.mean)+' с'],['Медиана',fmt(S.median)+' с'],['Исполнение',fmt(S.avg_execution)+' с'],['Переносы',S.transfers],['Взятия',S.captures],['Путь захвата',fmt(S.total_path_m)+' м']];
 $('summaryGrid').innerHTML=stats.map(([s,v])=>'<div>'+s+'<strong>'+v+'</strong></div>').join('');
 const sorted=[...steps].sort((x,y)=>x.duration_s-y.duration_s);
 for(const [text,m]of [['Быстрее всего',sorted[0]],['Дольше всего',sorted.at(-1)]]){
   const b=gotoBtn(text+' · '+m.san+' · '+fmt(m.duration_s)+' с',m.start);
   b.onclick=()=>{jump(m.start);$('player').scrollIntoView({block:'nearest'})};$('records').appendChild(b);
 }
 $('methodGame').textContent='Воспроизведены '+int(N)+' моментов по четырём откалиброванным камерам. Положение и скорость суставов записаны в '+int(S.telemetry)+' отсчётах телеметрии. Раскрытие захвата восстановлено по показаниям пальцев. Перемещения фигур связаны с позой инструмента, журналом взятий и позами из 53 обзоров. Это кинематическое воспроизведение. Автономная игра и физика захватов заново не запускались.';
 D.parts.forEach(p=>{
   const b=gotoBtn('Сеанс '+(p.session+1)+' · '+p.first_ply+'–'+p.last_ply,p.start);
   b.onclick=()=>{jump(p.start);$('player').scrollIntoView({block:'nearest'})};$('cuts').appendChild(b)
 });
 $('methodClock').textContent='От первого до последнего кадра в реальном времени прошло '+clock(S.clock_span)+'. Убраны паузы '+S.pause.map(t=>clock(t)).join(' и ')+'. Длительность полухода берётся по разметке ролика и включает осмотр и возврат руки. Исполнение считается от подтверждения плана до конца движения. Финальные 6 с вынесены за пределы ходов. Отметка «Часы» соответствует нижней точке инструмента при нажатии.';
 $('limitations').textContent='Задержка между экспозицией и приходом кадра оценена по движению на полуходах 1–8 и зафиксирована для остальных сеансов. В порядке «запястье, плечо, слева, справа» она равна '+cams.slice(1).map(k=>fmt(D.lag[k])).join(' / ')+' мс. В расчёт включены все '+int(D.overall.total.all.pixels)+' пикселей, в том числе повторы кадра в исходных MP4.';
 if(full){
    $('more').textContent='Все кадры · CSV.GZ';$('more').href='game6/frames.csv.gz';
    for(let i=1;i<cams.length;i++){
       const link=document.createElement('a');link.href='game6/render-'+cams[i]+'.mp4';link.download='Game6-'+cams[i]+'.mp4';
       link.textContent='Рендер · '+names[i].toLowerCase()+' · MP4';$('downloads').appendChild(link)
    }
    $('mediaNote').textContent='В режиме HD отдельные камеры показаны в исходном разрешении. В сетке HD на каждую приходится 768 × 432 или 768 × 480. В режиме «Обзор» — 320 × 180 или 320 × 200. Скачиваемые MP4 содержат только рендер. В исходных видео нет звука.';
 }else{
    $('aboutHd').hidden=false;
    $('aboutHd').onclick=()=>{const el=$('hdHelp');el.hidden=!el.hidden;$('aboutHd').setAttribute('aria-expanded',String(!el.hidden))};
    for(let i=1;i<cams.length;i++){
      const a=document.createElement('a');a.textContent=names[i]+' · '+D.resolution[cams[i]].join(' × ');a.href='game6/native/'+cams[i]+'-259-native.jpg';
      a.target='_blank';a.rel='noopener';$('hdStills').appendChild(a)
    }
    $('mediaNote').textContent='Локальное видео охватывает всю партию в уменьшенном размере. Для полного разрешения откройте Game6.command рядом с HTML и выберите камеру. Оригиналы на сервере — 1280 × 720, 1920 × 1080 и два раза 1280 × 800. Звук в исходных потоках отсутствует.';
 }
 if(!V?.contours){$('metricChoice').querySelector('[data-v="contour"]').disabled=true}
 table()
}
function expand(){
 const p=$('player');
 if(document.fullscreenElement)document.exitFullscreen();
 else if(p.classList.contains('large'))p.classList.remove('large');
 else if(p.requestFullscreen)p.requestFullscreen().catch(()=>{p.classList.add('large');changed()});
 else p.classList.add('large');
 changed()
}
function changed(){
 const big=!!document.fullscreenElement||$('player').classList.contains('large');
 $('expand').innerHTML=ico(big?'close':'open');$('expand').setAttribute('aria-label',big?'Уменьшить':'На весь экран');
 requestAnimationFrame(()=>{chart();draw()})
}
function previous(){
 const index=loc[frame];jump(index===50?steps.at(-1).start:index===0?0:steps[index-1].start)
}
function next(){const i=loc[frame];jump(i<49?steps[i+1].start:end)}
function eventControls(){
 $('play').onclick=toggle;$('before').onclick=previous;$('after').onclick=next;
 $('prevframe').onclick=()=>jump(frame-1);$('nextframe').onclick=()=>jump(frame+1);
 $('viewA').onclick=$('viewB').onclick=toggle;
 $('divide').oninput=()=>{split=Number($('divide').value)/1000;$('rail').style.left=(split*100)+'%';draw()};
 modeSel.onchange=()=>{mode=modeSel.value;layout()};qa.onchange=source;
 rateSel.onchange=()=>{video.playbackRate=Number(rateSel.value)};
 $('mask').onclick=()=>{matte=!matte;layout()};
 $('expand').onclick=expand;
 document.addEventListener('fullscreenchange',changed);
 $('follow').onclick=()=>{follow=true;followJump(true)};
 $('moves').addEventListener('wheel',()=>{follow=false},{passive:true});
 $('moves').addEventListener('touchmove',()=>{follow=false},{passive:true});
 $('moves').addEventListener('click',()=>{follow=true});
 $('cameras').onclick=e=>{const b=e.target.closest('button');if(b)setCam(+b.dataset.k)};
 $('scope').onclick=e=>{const b=e.target.closest('button');if(b){scope=b.dataset.s;press('scope','s',scope);metrics()}};
 $('metricChoice').onclick=e=>{const b=e.target.closest('button');if(b&&!b.disabled){units=b.dataset.v;table()}};
 $('camTable').onclick=e=>{const b=e.target.closest('button');if(b){setCam(+b.dataset.cam);$('player').scrollIntoView({block:'nearest'})}};
 $('hand').onclick=()=>{setCam(2);jump(18582);$('player').scrollIntoView({block:'nearest'})};
 seek.max=last;
 seek.addEventListener('pointerdown',()=>{drag=true;dragPlay=wantPlay||!video.paused;pause()});
 seek.addEventListener('input',()=>{follow=true;jump(Number(seek.value))});
 const stopDrag=()=>{if(!drag)return;drag=false;if(dragPlay)play();dragPlay=false};
 window.addEventListener('pointerup',stopDrag);window.addEventListener('pointercancel',stopDrag);
 seek.addEventListener('pointermove',e=>{
    const r=seek.getBoundingClientRect(),x=cl(e.clientX-r.left,0,r.width);
    const f=cl(Math.round(last*x/r.width)),m=steps[loc[f]];
    const tip=$('tip');tip.hidden=false;tip.textContent=clock(f/F)+' · '+(m?m.san:'Финал')+' · '+fmt(val(cam,f,0));
    const w=tip.offsetWidth*.5;tip.style.left=cl(x,w,r.width-w)+'px'
 });
 seek.onpointerleave=()=>{$('tip').hidden=true};
 document.addEventListener('keydown',e=>{
    if(e.metaKey||e.altKey||e.ctrlKey||e.target.tagName==='SELECT')return;
    if((e.target===seek||e.target===$('divide'))&&e.key.startsWith('Arrow'))return;
    if(e.code==='Space'){e.preventDefault();toggle()}
    else if(e.key==='ArrowLeft'){e.preventDefault();if(e.shiftKey)previous();else jump(frame-1)}
    else if(e.key==='ArrowRight'){e.preventDefault();if(e.shiftKey)next();else jump(frame+1)}
    else if(e.code==='KeyM')$('mask').click();
    else if(e.code==='KeyF')expand();
    else if(e.key==='Escape'&&$('player').classList.contains('large'))expand();
    else if(/^Digit[0-4]$/.test(e.code))setCam(Number(e.code.slice(-1)));
 });
 const observer=new ResizeObserver(()=>{chart();draw()});observer.observe($('stage'));observer.observe($('trace'));
}
function address(){
 const h=new URLSearchParams(location.hash.slice(1));
 const q=cams.indexOf(h.get('cam'));
 const a=Number(h.get('ply'));const t=Number(h.get('frame'));
 if(q>=0)cam=q;
 if(h.has('mode')&&[...modeSel.options].some(o=>o.value===h.get('mode')))mode=h.get('mode');
 if(h.has('mask'))matte=h.get('mask')!=='0';
 if(full)qa.value=h.get('scale')==='lite'?'lite':'hd';
 if(h.has('scope')&&['total','move','frame'].includes(h.get('scope')))scope=h.get('scope');
 if(Number.isInteger(a)&&a>=1&&a<=50)frame=steps[a-1].start;
 if(h.has('frame')&&Number.isInteger(t))frame=cl(t);
}
address();facts();moveList();eventControls();filmEvents();source();playState();update(frame,true);
if(full&&new URLSearchParams(location.hash.slice(1)).get('play')==='1')video.addEventListener('seeked',play,{once:true});
})()

