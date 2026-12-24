'use strict';
const $=id=>document.getElementById(id);
const buttons=(id,fn)=>$(id).querySelectorAll('button').forEach(fn);
const group=(id,key,val)=>buttons(id,b=>b.setAttribute('aria-pressed',String(b.dataset[key]===val)));
const camNames={wrist:'Запястье',shoulder_down:'Плечо',left:'Левая',right:'Правая'};
const engines={isaac:'Isaac',mujoco:'MuJoCo',control:'Контроль'};
const splits={'held-on':'Отложено','shift-off':'Сдвиг','extra-on':'Доп. серия','clutter-off':'Другие условия',
 'fit-on':'Подгонка','fit-off':'Подгонка',motion:'Отложено',native:'Из файла',fold:'8×4'};
const number=(v,n=1)=>Number.isFinite(v)?v.toLocaleString('ru-RU',{minimumFractionDigits:n,maximumFractionDigits:n}):'—';
const sign=(v,n=1)=>(v>0?'+':'')+number(v,n);
const clamp=(v,lo,hi)=>Math.min(hi,Math.max(lo,v));
const errors=new Map(), metrics=new Map(), previews=new Map();
const press=(id,on)=>$(id).setAttribute('aria-pressed',String(on));
const opt=(p,label,value)=>p.appendChild(new Option(label,value));
const $c=$('canvas'),ctx=$c.getContext('2d',{alpha:false});
let db,scene,frames,model,channel='wrist',index=0,displayed=0,first=true,stamp=0,tab='motion';
let sources={a:'real',b:'isaac-rtx'},raw={a:false,b:false},view='wipe',zoom=1,cx=.5,cy=.5;
let playing=false,timer,cycle=0,drag=null,mode='motion',ranking='p95',order=1;
let shown=null,foldData,ready=false,version=0,seekTimer,split=.50;
function json(url){
 return fetch(url).then(r=>{if(!r.ok)throw Error('Файл недоступен. Код '+r.status);return r.json()});
}
function label(s){
 if(s==='real')return 'Запись';
 if(s==='isaac')return 'Isaac · USD';
 if(s==='mujoco')return 'MuJoCo · MJCF';
 const [e,...rest]=s.split('-');const m=rest.join('-');
 if(e==='control')return 'Архив · '+m;
 if(!engines[e])return db.modes[s]||s;
 if(m==='mj'||m==='mj-low')return db.modes[m];
 return engines[e]+' / '+(db.modes[m]||m);
}
function options(key){
 const el=$(key);el.replaceChildren();let groups={};
 for(const value of scene.choices){
  const prefix=value.split('-')[0];
  const title=prefix==='control'?'Архив':engines[prefix];
  let p=el;
  if(title&&value!==prefix){
   if(!groups[title]){
    const g=document.createElement('optgroup');g.label=title;
    groups[title]=el.appendChild(g);
   }
   p=groups[title];
  }
  opt(p,label(value),value);
 }
 el.value=sources[key];
 const available=scene.group!=='native'&&sources[key]!=='real'&&!sources[key].startsWith('control-');
 $('raw'+key).disabled=!available;
 if(!available)raw[key]=false;
 press('raw'+key,raw[key]);
}
function rawOk(){return !raw.a&&!raw.b}
function setMode(m){
 view=m;group('layout','view',m);
 $('slider').hidden=$('swipe').hidden=m!=='wipe';
 fitCanvas();draw();
}
function fitCanvas(){
 if(!scene)return;
 const [w,h]=scene.group==='fold'?[640,480]:db.sizes[channel];
 const aspect=w*(view==='side'?2:1)/h;
 const max=Math.floor(Math.max(320,innerHeight-(document.body.classList.contains('big')?218:286))*aspect);
 $('paircanvas').style.maxWidth=max+'px';
 $('paircanvas').style.aspectRatio=String(aspect);
 $('res').textContent=w+' × '+h;
}
function resetZoom(n=1){cx=cy=.5;setZoom(n)}
function setZoom(next,x=.5,y=.5){
 const to=clamp(next,1,6);
 cx+= (x-.5)*(1/zoom-1/to);cy+=(y-.5)*(1/zoom-1/to);zoom=to;
 cx=clamp(cx,.5/zoom,1-.5/zoom);cy=clamp(cy,.5/zoom,1-.5/zoom);
 $('zoom').textContent=number(zoom,Number.isInteger(zoom)?0:1)+'×';
 $('paircanvas').style.cursor=zoom===1?'default':'grab';
 $('slider').style.cursor=zoom===1?'ew-resize':'grab';draw();
}
function setSplit(x){
 split=clamp(x,0,1);$('slider').value=Math.round(split*1000);
 $('paircanvas').style.setProperty('--cut',split*100+'%');draw()
}
function draw(){
 if(!shown)return;
 const {images:[a,b],item}=shown;
 const w=a.naturalWidth,h=a.naturalHeight;
 const both=view==='side',width=both?2*w:w;
 if($c.width!==width||$c.height!==h){$c.width=width;$c.height=h}
 function paint(im,x){ctx.drawImage(im,(cx-.5/zoom)*w,(cy-.5/zoom)*h,w/zoom,h/zoom,x,0,w,h)}
 ctx.globalCompositeOperation='source-over';ctx.imageSmoothingQuality='high';
 if(view==='a'||both)paint(a,0);
 if(view==='b'||both)paint(b,both?w:0);
 if(view==='wipe'){
  paint(b,0);ctx.save();ctx.beginPath();ctx.rect(0,0,Math.round(split*w),h);ctx.clip();paint(a,0);ctx.restore();
 }
 if(view==='diff'){
  paint(a,0);ctx.globalCompositeOperation='difference';paint(b,0);
  ctx.globalCompositeOperation='source-over';
  const d=ctx.getImageData(0,0,w,h),v=d.data;
  for(let i=0;i<v.length;i+=4){v[i]*=3;v[i+1]*=3;v[i+2]*=3}
  ctx.putImageData(d,0,0);
 }
 if(item.data&&$('marks').checked&&rawOk()){
  for(const key of ['a','b']){
   if((view==='a'||view==='b')&&view!==key)continue;
   const d=item.data[sources[key]];if(!d)continue;
   const x=(key==='b'&&both?w:0)+w*(.5+(d.u_px/640-cx)*zoom);
   const y=h*(.5+(d.v_px/480-cy)*zoom);
   ctx.save();ctx.beginPath();ctx.rect(key==='b'&&both?w:0,0,w,h);ctx.clip();
   ctx.strokeStyle=key==='a'?'#75bbff':'#41ffad';
   ctx.lineWidth=1.6;ctx.shadowColor='black';ctx.shadowBlur=2;
   ctx.beginPath();ctx.ellipse(x,y,d.wu_px*w/1280*zoom,d.wv_px*h/960*zoom,0,0,Math.PI*2);ctx.stroke();
   ctx.beginPath();ctx.moveTo(x-6,y);ctx.lineTo(x+6,y);ctx.moveTo(x,y-6);ctx.lineTo(x,y+6);ctx.stroke();
   ctx.restore();
  }
 }
}
function image(url){
 if(!previews.has(url)){
  const im=new Image();im.decoding='async';im.src=url;
  const p=im.decode().then(()=>im).catch(err=>{previews.delete(url);throw err});
  previews.set(url,p);if(previews.size>24)previews.delete(previews.keys().next().value);
 }
 return previews.get(url);
}
function delayed(item){return $('delay').checked&&item?.adjusted?.[channel]}
function urls(i,tiny){
 const source=k=>sources[k]==='real'&&delayed(frames[i])?'shifted':sources[k];
 return ['a','b'].map(k=>'im/'+frames[i].id+'/'+source(k)+'_'+channel+(raw[k]?'_raw':tiny?'_s':'')+'.webp');
}
function score(item){
 if(scene.group==='fold'||scene.group==='native')return Promise.resolve(null);
 if(!metrics.has(item.id)){
  metrics.set(item.id,json('frames/'+item.id+'.json').catch(err=>{metrics.delete(item.id);throw err}));
 }
 return metrics.get(item.id)
}
function preload(){
 if(!playing||!frames||!rawOk())return;
 for(let j=1;j<=4;j++){
  const i=(index+j)%frames.length;
  for(const path of urls(i,true))image(path).catch(()=>{});
  score(frames[i]).catch(()=>{});
 }
}
function busy(value){
 $('busy').hidden=!value;$('busy').textContent=value||'';
}
async function render(tiny=false){
 if(!frames)return false;
 const own=++version,item=frames[index],mini=tiny&&rawOk()&&frames.length>1;
 const note=setTimeout(()=>{if(own===version)busy('Загружаю кадры…')},220);
 $('timeline').value=index;$('counter').textContent=(index+1)+' / '+frames.length;
 try{
  const path=urls(index,mini);
  const [images,stats]=await Promise.all([Promise.all(path.map(image)),score(item)]);
  if(own!==version)return false;
  displayed=index;shown={images,stats,item,mini};busy('');
  $('canvas').dataset.frame=item.id;$('canvas').dataset.resolution=mini?'small':'full';
  draw();details();preload();return true;
 }catch(err){
  if(own===version){
   stop();shown=null;ctx.clearRect(0,0,$c.width,$c.height);busy('Не удалось получить кадр. Проверьте туннель и повторите выбор.');
   $('stats').replaceChildren();$('perf').replaceChildren();$('info').replaceChildren();console.error(err);
  }
  return false
 }finally{clearTimeout(note)}
}
function stop(){
 playing=false;cycle++;clearTimeout(timer);clearTimeout(seekTimer);
 $('play').textContent='▶';$('play').setAttribute('aria-label','Воспроизвести')
}
async function play(){
 if(!frames||frames.length<2)return;
 if(playing){stop();index=displayed;render();return}
 playing=true;const c=++cycle;
 $('play').textContent='Ⅱ';$('play').setAttribute('aria-label','Пауза');
 preload();
 async function run(){
  if(!playing||cycle!==c)return;
  const start=performance.now();
  index=(index+1)%frames.length;
  const ok=await render(true);
  if(!playing||cycle!==c)return;
  if(!ok){stop();return}
  timer=setTimeout(run,Math.max(0,1000/Number($('rate').value)-performance.now()+start));
 }
 await run();
}
function jump(i,mini=false){
 stop();index=clamp(i,0,frames.length-1);
 if(mini){
  $('counter').textContent=(index+1)+' / '+frames.length;
  clearTimeout(seekTimer);seekTimer=setTimeout(()=>render(true),45)
 }else render();
}
function controls(){
 options('a');options('b');
 $('showMarks').hidden=scene.group!=='fold'||!rawOk();
 $('seek').hidden=scene.n===1;$('timeline').max=scene.n-1;
 $('led').classList.toggle('on',scene.led);
 $('led').textContent='LED '+(scene.led?'ON':'OFF');
 $('cams').replaceChildren();
 for(const k of scene.cameras){
  const b=document.createElement('button');b.dataset.k=k;b.textContent=camNames[k];
  b.onclick=()=>{stop();channel=k;group('cams','k',k);fitCanvas();resetZoom();render()};
  $('cams').appendChild(b)
 }
 group('cams','k',channel);fitCanvas()
}
async function selectScene(id,pick){
 stop();version++;const mine=++stamp;
 scene=db.sets.find(s=>s.id===id);
 index=displayed=0;tab=scene.group;
 const keep=scene.choices;
 const prefer=(list,last)=>list.find(v=>keep.includes(v))||last;
 sources.a=prefer([sources.a,'real','mujoco'],keep[0]);
 sources.b=prefer([pick,sources.b,sources.b.replace(/^(isaac|mujoco)-/,''),'isaac-rtx','rtx','isaac','mujoco-sh3'],keep.at(-1));
 if(sources.b===sources.a&&keep.length>1){
  if(pick)sources.a=keep.find(v=>v!==pick);
  else sources.b=keep.find(v=>v!==sources.a);
 }
 raw={a:false,b:false};
 if(!scene.cameras.includes(channel))channel=scene.cameras[0];
 $('scene').value=scene.id;frames=null;
 controls();shown=null;resetZoom();busy('Загружаю кадры…');
 ctx.clearRect(0,0,$c.width,$c.height);
 for(const id of ['info','stats','perf','position','guide'])$(id).replaceChildren();
 if(tab==='fold'){
  if(!foldData)foldData=await json('frames/fold.json');
  if(mine!==stamp)return;frames=foldData;
 }else frames=scene.frames;
 await render()
}
function open(g,id,pick){
 stop();version++;group('nav','g',g);$('viewer').hidden=g==='bench';$('bench').hidden=g!=='bench';
 if(g==='bench'){tab=g;table();return}
 const items=db.sets.filter(s=>s.group===g);
 $('scene').replaceChildren();
 for(const s of items)opt($('scene'),s.label,s.id);
 $('scene').hidden=items.length===1;
 if(!items.length){busy('Сценарии недоступны');return}
 if(tab==='fold'&&g!=='fold')channel='wrist';
 if(tab!==g){sources.a=g==='native'?'mujoco':'real';sources.b=g==='native'?'isaac':g==='fold'?'rtx':'isaac-rtx'}
 selectScene(id||items[0].id,pick).catch(problem)
}

function textLine(name,value,cls='neutral'){
 return '<div class="values"><b>'+name+'</b><span class="'+cls+'">'+value+'</span></div>'
}
function comps(name,va,vb){
 return '<div class="values"><b>'+name+'</b><span>'+va+'</span><span>'+vb+'</span></div>'
}
function big(a,b,c,d){
 return '<div class="twocol"><div class="score"><small>'+a+'</small><b>'+b+'</b></div><div class="score"><small>'+c+'</small><b>'+d+'</b></div></div>'
}
function foot(t){return '<p>'+t+'</p>'}
function h(t){return '<h2>'+t+'</h2>'}
function details(){
 const {item,stats,mini}=shown;
 const isFold=tab==='fold',native=tab==='native',moving=tab==='motion';
 const badge=isFold?(item.held?'Отложено':'Подгонка'):splits[scene.series];
 $('series').textContent=badge;$('series').className='chip '+(badge==='Отложено'?'ok':badge==='Подгонка'?'warn':'');
 let info='',detail='',guide='',perf='',line=[];
 const alt=item.adjusted?.[channel];
 $('showDelay').hidden=!alt;
 const shot=delayed(item)||item.shots?.[channel];
 if(mini)line.push('Превью');
 if(moving)line.push('t сим. '+number(item.sim,3)+' с');
 if(shot)line.push('Видео '+number(shot.t,3)+' с','Кадр '+shot.frame,'Δt '+sign(shot.error_ms)+' мс');
 if(isFold)line.push('Видео '+number(item.t,3)+' с','Кадр '+item.frame,'Пешка '+item.cell,'q₁ '+number(item.q1,2)+'°');
 if(item.q)line.push('q₁ '+number(item.q[0]*180/Math.PI,2)+'°','PRE '+number(item.pre,0));
 if(isFold){
  const pair=['a','b'].map(k=>item.data[sources[k]]);
  const cur=pair[1];const other=pair[0];
  const delta=v=>v.center_error_px??0;
  let m=sources.b==='real'?other:cur;let focus=sources.b==='real'?sources.a:sources.b;
  const subset=frames.filter(f=>f.held).map(f=>f.data[focus]);
  const avg=subset.reduce((z,v)=>z+delta(v),0)/subset.length;
  const fixed=frames.filter(f=>f.held).reduce((z,v)=>z+v.data.fixed.center_error_px,0)/subset.length;
  info=h('Блик на доске')+big('Центр · пикс.',number(delta(m),2),'Ошибка RGB',number(m.board_rgb_mae,1));
  info+=foot(label(focus)+' относительно записи. Ширина указана по осям доски. Для RAW метки отключены.');
  detail=comps('Видимая область','A','B');
  for(const [name,target,digits] of [['Центр U · пикс.','u_px',1],['Центр V · пикс.','v_px',1],['Ширина X · мм','wx_mm',1],['Ширина Y · мм','wy_mm',1],['Ошибка · пикс.','center_error_px',2]]){
   detail+=comps(name,...pair.map(v=>number(v[target],digits)));
  }
  detail+=foot('Эллипс обозначает ширину по осям изображения. Центр взвешен по яркости видимых тёмных полей.');
  perf=h('Ошибка центра · пикс.')+'<canvas id="chart" width="600" height="186" aria-label="Ошибка центра блика во всех позах"></canvas>';
  perf+=textLine('Отложено · 123 позы',number(avg,2))+textLine('Фиксированный профиль',number(fixed,2));
  perf+=foot('Линия показывает 246 поз по порядку. Нажмите на график, чтобы перейти к кадру.');
  guide='Сложенная доска со своей геометрией. Поза камеры частично восстановлена. Визуализация следует таймлапсу. Заменитель с фиксированным бликом нужен для сравнения траекторий.';
 }else if(native){
  info=h('Сцена из файла')+textLine('Физика','240 шагов')+textLine('Время','1,0 с');
  info+=foot('Показан штатный RGB из автономных USD и MJCF. Кривая цвета и искажения объектива отключены.');
  detail=h('Ресурсы')+textLine('Isaac Sim','USD')+textLine('MuJoCo','MJCF')+foot('Выберите другую сцену над изображением. Файлы лежат в каталогах scenes/isaac и scenes/mujoco.');
  guide='Сравнение загрузки отдельных файлов. Физика работает в обоих движках. Робот удерживает исходную позу. Для этих условий нет парной реальной съёмки.';
  line.push('Штатный RGB','1,000 с');
 }else{
  const fallback=['a','b'].find(k=>sources[k]!=='real')||'b';
  const focus=sources.b==='real'?fallback:'b',s=sources[focus];
  const measured=slug=>{const a=stats[slug]?.[channel];return delayed(item)?a?.adjusted:a};
  const get=(k,f,r)=>measured(sources[k])?.[raw[k]?(r||''):f];
  const common=measured(s)||{};
  info=h('Отклонение от записи')+big('MAE · RGB',number(get(focus,'mae','raw_mae'),2),'SSIM · яркость',number(get(focus,'ssim'),3));
  info+=foot(focus.toUpperCase()+' · '+label(s)+(raw[focus]?' · RAW':'')+'. '+(rawOk()?'Меньше MAE и выше SSIM означают более близкий кадр.':'Маски и SSIM доступны для observation.'));
  detail=comps('Текущая камера','A','B');
  const sections=[['Весь кадр','mae','raw_mae',1],['Средняя яркость','render_y','raw_y',1,'real_y'],['СКО яркости','render_sd','raw_std',1,'real_sd'],['Света > 248, %','render_clip','raw_clip',2,'real_clip'],
   ['Без фона','fg_mae'],['Фон','bg_mae'],['Акрил и опоры','stand_mae'],['Накладки','clear_mae'],['Робот','arm_mae'],['Доска','board_mae'],['Фигуры','piece_mae'],['Клетки ΔE76','cell_de76'],['Тени у доски','shadow_mae'],['Контур фигур F1','piece_edge',null,3],['Белые − чёрные','contrast_render',null,1,'contrast_real'],['Разделимость','auc_render',null,3,'auc_real']];
  for(const [name,key,r,dec=1,ref] of sections){
   const values=['a','b'].map(k=>sources[k]==='real'?common[ref]:get(k,key,r));
   if(values.some(Number.isFinite))detail+=comps(name,...values.map(v=>number(key==='render_clip'&&v!=null?100*v:v,dec)));
  }
  detail+=foot('Региональные ошибки приведены в единицах RGB. Прочерк означает отсутствие оценки.');
  const t=moving?'motion':'static';
  const per=db.perf[s]?.[t];
  if(per){
   perf=h('4 камеры · '+(moving?'движение':'покой'))+big('Шаг · p50, мс',number(per.full[0]),'Шаг · p95, мс',number(per.full[1]));
   perf+=textLine('Камеры · p50',number(per.ready[0])+' мс')+textLine('15 комплектов',number(per.loop[0],0)+' мс')+textLine('Шаг ≤ 66,7 мс',per.pass+' / '+per.n);
   perf+=foot('Замер для '+focus.toUpperCase()+' в 00:36:56 с LED. Включает физику и четыре готовых RGB на CPU.');
  }
  guide=moving?'Партия '+(scene.clock||'00:36:56')+', первый спуск. Команды взяты из плана, время сопоставлено по движению плечевой камеры. Позиции суставов не измерялись. Серия длится одну секунду.':'';
  if(alt){
   const active=delayed(item);
   line.push(active?'Поправка −'+number(alt.lag,0)+' мс':'По метке времени');
   detail+=comps('Контур руки, пикс.','По метке','С поправкой')+comps('До границы',number(alt.before,2),number(alt.after,2));
   guide+=(active?' Для фото и метрик этого кадра учтена оценка задержки '+number(alt.lag,1)+' мс. Поза симуляции прежняя. В общей таблице использованы исходные метки.':' Фото подобрано по ближайшей метке. Проверьте поправку на задержку камеры с помощью флажка под кадром.')+' Поправка получена в партии 00:22:59. Δt показывает остаток до ближайшей экспозиции по выбранной шкале.';
  }
  if(!moving){
   line.push('Сдвиг '+number(scene.offset,1)+' мм','Поворот '+number(scene.angle,2)+'°');
   guide=scene.id==='000622'?'Четыре исходных снимка Four с исправленным соответствием боковых камер. Для сравнения исходных версий выберите «Архив» в меню A или B.':'';
   if(scene.assumed)guide+=' Для робота взята обзорная поза по аналогии с другими партиями.';
   if(scene.id==='191536')guide+=' Снимки вблизи по времени. У серии 19:17:18 нет парного видео.';
   if(scene.id==='234932')guide+=' В записи есть дополнительные предметы и запасные фигуры, частично отсутствующие в модели.';
   if(!guide)guide=scene.series.startsWith('fit')?'Эта партия участвовала в калибровке.':'Эта партия не использовалась для подгонки материалов и света.';
   if(scene.source)guide=scene.source+' · '+guide;
  }
 }
 $('info').innerHTML=info;$('stats').innerHTML=detail;$('perf').innerHTML=perf;
 $('position').innerHTML=line.map(s=>'<span>'+s+'</span>').join('');
 $('guide').textContent=guide;
 if(isFold)chart(sources.b==='real'?sources.a:sources.b);
}
function chart(key){
 const el=$('chart'),p=el.getContext('2d');
 const pts=frames.map(v=>v.data[key]?.center_error_px||0);
 const max=Math.max(2,Math.ceil(Math.max(...pts)));
 p.font='22px ui-monospace, monospace';p.fillStyle='#b8c2c9';p.fillText(String(max),2,22);p.fillText('0',12,170);
 const x=i=>36+i*554/(pts.length-1);
 const y=v=>164-140*v/max;
 for(const t of [0,max/2,max]){
  p.beginPath();p.strokeStyle='#46525b';p.moveTo(36,y(t));p.lineTo(590,y(t));p.stroke();
 }
 p.beginPath();p.strokeStyle='#87e5c4';p.lineWidth=2.4;
 pts.forEach((v,i)=>p.lineTo(x(i),y(v)));p.stroke();
 p.beginPath();p.strokeStyle='#d5e0e8';p.moveTo(x(displayed),13);p.lineTo(x(displayed),174);p.stroke();
 p.beginPath();p.fillStyle='#fff';p.arc(x(displayed),y(pts[displayed]),5,0,Math.PI*2);p.fill();
 el.onclick=e=>jump(Math.round((e.offsetX*600/el.clientWidth-36)/554*(pts.length-1)));
}
function table(){
 group('kind','kind',mode);
 const data=Object.entries(db.perf).map(([id,r])=>{
  const st=r[mode],q=r[mode==='static'?'held-on-score':'motion-score']||{};
  return {id,e:engines[id.split('-')[0]],m:id.split('-').slice(1).join('-'),p50:st.full[0],p95:st.full[1],
   ready:st.ready[0],phy:st.physics[0],loop:st.loop[0],pass:st.pass,mae:q.mae,fg:q.fg_mae,ssim:q.ssim,edge:q.piece_edge,delta:q.cell_de76};
 });
 const specs=[['e','Движок'],['m','Режим'],['p50','Шаг p50'],['p95','p95'],['phy','Физика'],['ready','Камеры'],['loop','15 шагов',0],['pass','В срок',0],['mae','MAE'],['fg','Без фона'],['ssim','SSIM',3],['edge','F1 фигур',3],['delta','ΔE76']];
 const tr=document.createElement('tr');$('thead').replaceChildren(tr);
 for(const [key,name]of specs){
  const th=document.createElement('th');th.textContent=name+(ranking===key?(order===1?' ↑':' ↓'):'');
  th.tabIndex=0;
  th.onclick=()=>{order=ranking===key?-order:1;ranking=key;table()};
  th.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();th.click()}};
  tr.append(th);
 }
 data.sort((a,b)=>{
  const x=a[ranking],y=b[ranking];
  if(x==null||y==null)return (x==null)-(y==null);
  return order*(typeof x==='string'?x.localeCompare(y):x-y);
 });
 $('tbody').replaceChildren();
 for(const r of data){
  const line=document.createElement('tr');
  for(const [key,name,d=1]of specs){
   const td=document.createElement('td');
   if(key==='m'){
    const b=document.createElement('button');b.textContent=r.m;b.title='Показать режим на записи';td.append(b)
   }else if(key==='e')td.textContent=r.e;
   else if(key==='pass')td.textContent=r.pass+'/45';
   else td.textContent=number(r[key],d);
   if(key==='p95')td.className=r.p95<=1000/15?'good':'slow';
   line.append(td);
  }
  line.onclick=()=>{open(mode,mode==='static'?'003656':'move',r.id);window.scrollTo(0,0)};
  $('tbody').append(line);
 }
 $('footnotes').innerHTML=foot('Нажмите заголовок для сортировки или строку для сравнения на записи. Время дано в миллисекундах. Для физики, камер и 15 шагов показана медиана. «В срок» учитывает полную длительность шага при бюджете 66,7 мс. Это измерения на сервере, без передачи по SSH.')+
 foot('Запястье 1280×720, плечо 1920×1080 и две боковые камеры 640×480. Половинные режимы увеличены до размеров сенсоров. Синхронный вызов возвращает готовые массивы RGB на CPU. В комплекте 16 физических шагов. Прогрев по четыре шага среды в каждой серии.')+
 foot(mode==='motion'?'Метрики усреднены с равным весом по 16 положениям, включая начальное, и четырём камерам отложенной партии 00:36:56.':'Качество усреднено по четырём положениям двух отложенных партий с LED и четырём камерам. Время измерено на одной неподвижной сцене 00:36:56.')+
 foot('mj — штатный MuJoCo, rtx — рендер Isaac Sim. При физике MuJoCo он внешний. cycles и режимы OpenGL работают отдельно от обоих решателей. Прочерк указывает на отсутствие оценки.');
}

function point(e){
 const r=$('paircanvas').getBoundingClientRect();
 return {x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height,width:r.width};
}
function wire(){
 buttons('nav',b=>b.onclick=()=>open(b.dataset.g));
 buttons('layout',b=>b.onclick=()=>setMode(b.dataset.view));
 buttons('kind',b=>b.onclick=()=>{mode=b.dataset.kind;table()});
 for(const key of ['a','b']){
  $(key).onchange=e=>{stop();sources[key]=e.target.value;controls();render()};
  $('raw'+key).onclick=()=>{stop();raw[key]=!raw[key];controls();render()};
 }
 $('scene').onchange=e=>selectScene(e.target.value).catch(problem);
 $('swap').onclick=()=>{
  stop();[sources.a,sources.b]=[sources.b,sources.a];[raw.a,raw.b]=[raw.b,raw.a];controls();render();
 };
 $('slider').oninput=e=>setSplit(Number(e.target.value)/1000);
 $('minus').onclick=()=>setZoom(zoom-.5);
 $('plus').onclick=()=>setZoom(zoom+.5);
 $('zoom').onclick=()=>resetZoom();$('marks').onchange=draw;
 $('delay').onchange=()=>{stop();render()};
 $('large').onclick=()=>{document.body.classList.toggle('big');fitCanvas()};
 const box=$('paircanvas');
 box.addEventListener('wheel',e=>{
  if(!shown||Math.abs(e.deltaY)<.1)return;
  e.preventDefault();const p=point(e);
  setZoom(zoom*Math.exp(-e.deltaY*.002),view==='side'?(p.x*2)%1:p.x,p.y);
 },{passive:false});
 box.ondblclick=()=>resetZoom();
 box.onpointerdown=e=>{
  if(e.button!==0||!shown)return;
  const p=point(e);
  const wipe=view==='wipe'&&(zoom<=1||Math.abs(p.x-split)*p.width<=24||e.shiftKey);
  if(!wipe&&zoom===1)return;
  e.preventDefault();box.setPointerCapture(e.pointerId);
  drag={pointer:e.pointerId,x:p.x,y:p.y,cx,cy,wipe};
  if(wipe)setSplit(p.x);
 };
 box.onpointermove=e=>{
  if(!drag||drag.pointer!==e.pointerId)return;
  e.preventDefault();const p=point(e);
  if(drag.wipe)setSplit(p.x);
  else{
   cx=drag.cx-(p.x-drag.x)*(view==='side'?2:1)/zoom;
   cy=drag.cy-(p.y-drag.y)/zoom;
   setZoom(zoom)
  }
 };
 box.onpointerup=box.onpointercancel=box.onlostpointercapture=()=>{drag=null};
 $('prev').onclick=()=>jump((index+frames.length-1)%frames.length);
 $('next').onclick=()=>jump((index+1)%frames.length);
 $('play').onclick=play;
 $('timeline').oninput=e=>jump(Number(e.target.value),true);
 $('timeline').onchange=e=>jump(Number(e.target.value));
 document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){document.body.classList.remove('big');fitCanvas();return}
  if(!frames||tab==='bench'||e.metaKey||e.altKey||e.ctrlKey||['INPUT','SELECT'].includes(e.target.tagName))return;
  if(e.key==='ArrowRight')$('next').click();
  if(e.key==='ArrowLeft')$('prev').click();
  if(e.code==='Space'&&e.target.tagName!=='BUTTON'){e.preventDefault();play()}
 });
 document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing){stop();index=displayed;render()}});
 window.addEventListener('resize',fitCanvas);
}
function problem(err){
 console.error(err);$('boot').hidden=false;
 $('boot').textContent='Не удалось открыть данные. Проверьте соединение и откройте Compare.command заново.';
}
async function start(){
 db=await json('atlas.json');wire();$('boot').hidden=true;
 setMode('wipe');open('motion');
}
start().catch(problem);

