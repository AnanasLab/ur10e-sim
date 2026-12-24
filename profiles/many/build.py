"""Assemble an offline report with links only to available artifacts."""
import json,re,sys,csv
from pathlib import Path
out=Path(sys.argv[1])
data=json.loads((out/'data.json').read_text())
source=Path(__file__).with_name('template.html').read_text()
assert source.count('@@JSON@@')==1
page=source.replace('@@JSON@@',json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/'))
for f in ['reproduce.zip','method.md','checks.json']:
    if not (out/f).is_file():
        page=re.sub(r'<a href="parallel/'+re.escape(f)+r'"[^>]*>[^<]+</a>','',page)
calendar=''
receiver=''
steady=''
if (out/'checks.json').is_file():
    test=json.loads((out/'checks.json').read_text())
    if test.get('cadence'):
        blocks=[{k:v for k,v in row.items()if k!='sha256'}for row in test['cadence']]
        calendar=Path(__file__).with_name('cadence.html').read_text().replace('@@STEPS@@',json.dumps(blocks,ensure_ascii=False))
        page=page.replace('Нажмите на значение, чтобы посмотреть его на графике.', 'Нажмите на значение, чтобы посмотреть его на графике. <a href="#cadence">Ожидание всех сред на каждом шаге →</a>')
        page=page.replace('<a href="#table">Таблица</a>', '<a href="#table">Таблица</a><a href="#cadence">15 Гц</a>')
    if test.get('steady'):
        names={'wide-studio':'MuJoCo · Studio','wide-mj':'MuJoCo · штатный','wide-isaac':'PhysX CPU · Studio','wide-isgpu':'PhysX GPU · Studio','prime-isaac':'PhysX CPU · Studio · ранняя сборка','prime-isgpu':'PhysX GPU · Studio · ранняя сборка'}
        for k in [v['series']for v in test['steady']if v['series'].startswith('recheck')]:
            tag,original=k.split('-',1)
            names[k]=names[original]+' · повтор '+tag[-1]
        rows_long=''
        for block in test['steady']:
            line=[names[block['series']],str(block['envs']),str(block['ok'])+' / '+str(block['step_count']),
                  str(block['seconds_ok'])+' / '+str(block['seconds']),format(block['sps'],'.2f').replace('.',',')]
            line.extend(format(block[k],'.1f').replace('.',',')for k in ('p95_ms','p99_ms','max_ms'))
            line.append(str(block['low_load'])+' / 3')
            rows_long+='<tr>'+''.join('<td>'+s+'</td>'for s in line)+'</tr>'
        steady="""<section class="panel" id="steady"><div class="tableHead"><h2>30 секунд без сброса</h2><div><a href="parallel/steady.csv">Сводка ↓</a><a href="parallel/steady-runs.csv">Все эпизоды ↓</a></div></div>
<p class="summaryText">Каждая конфигурация проверена в трёх эпизодах по 450 шагов. В каждом эпизоде рука проходит ту же траекторию вперёд и назад 15 раз. После каждого шага ждём четыре RGB от каждой среды. Обе боковые камеры дают 1280 × 800. Время подготовки действий не измерялось. В строках «ранняя сборка» процесс физики Kit один раз запускает сборщик мусора Python при инициализации.</p>
<p class="summaryText">Скорость приведена по медиане трёх эпизодов. Квантили рассчитаны по всем 1350 шагам. Столбец «За 1 с» показывает, сколько из 90 отрезков по 15 шагов выполнено за секунду. Последний столбец показывает число эпизодов со средним фоном до 0,75 логического ядра и максимумом 2304 МиБ у других процессов CUDA. Все эпизоды учтены. При повышенной загрузке хотя бы в одном эпизоде дополнительно повторяли всю серию из трёх эпизодов, до трёх раз.</p>
<div class="tableWrap"><table><thead><tr><th>Режим</th><th>Среды</th><th>До 66,7 мс</th><th>За 1 с</th><th>Суммарно,<br>с/с</th><th>p95, мс</th><th>p99, мс</th><th>Макс., мс</th><th>Малый фон</th></tr></thead><tbody>"""+rows_long+"""</tbody></table></div></section>"""
        if len(test.get('pauses',[]))==24:
            steady=steady.replace('</section>', '<p class="summaryText">Флаг <code>--prime-kit</code> переносит одну сборку мусора в процесс инициализации Isaac. Он сохраняет последующую автоматическую сборку. <a href="parallel/pauses.csv">Проверить паузы в 24 одиночных запусках</a> · <a href="parallel/method.md">Условия опыта</a></p></section>')
        traces={}
        with (out/'steady-steps.csv').open(encoding='utf-8-sig',newline='')as f:
            for r in csv.DictReader(f):
                series=r['series'];n=int(r['envs']);idx=int(r['repeat'])-1
                k=series+'-'+str(n)
                row=traces.setdefault(k,dict(label=names[series]+' · N = '+str(n),
                            dt=[[],[],[]],late=[[],[],[]],busy=[[],[],[]]))
                assert int(r['step'])==len(row['dt'][idx])+1
                row['dt'][idx].append(round(int(r['step_ns'])/1e6,2))
                if r['hit']=='False':row['late'][idx].append(int(r['step'])-1)
                if r['external_high']=='True':row['busy'][idx].append(int(r['step'])-1)
        assert all(len(rep)==450 for t in traces.values()for rep in t['dt'])
        plot=Path(__file__).with_name('steady.html').read_text().replace('@@TIMELINES@@',json.dumps(traces,separators=(',',':'),ensure_ascii=False))
        steady=steady.replace('</section>',plot+'</section>')
        page=page.replace('Ожидание всех сред на каждом шаге →</a>', 'Ожидание всех сред на каждом шаге →</a> · <a href="#steady">30 секунд без сброса →</a>')
    if len(test.get('readback_clean',[]))==4:
        samples=test['readback_clean']
        def decimal(x,p=1):return f'{x:.{p}f}'.replace('.',',')
        lines=''
        for t in samples:
            label=t['profile'].replace('x',' × ')+(' · движение'if t['kind']=='motion'else ' · удержание')
            vals=[label,decimal(t['cpu15_ms']/1000,3),decimal(t['cuda15_ms']/1000,3),
                  decimal(t['paired_profit_ms'],2),str(t['cuda_wins'])+' / 6',
                  str(t['host_ok'])+' / 90',str(t['cuda_ok'])+' / 90']
            lines+='<tr>'+''.join('<td>'+s+'</td>'for s in vals)+'</tr>'
        receiver="""<section class="panel" id="receiver">
<div class="tableHead"><h2>Готовые кадры на CPU и GPU</h2><a href="parallel/receiver-clean.csv">Все замеры ↓</a></div>
<p class="summaryText">Одна среда Isaac с RTX Speed. Во всех вариантах физика выполняется на CPU, а камеры рендерятся на RTX 5090. Слева в таблице указано время на 15 шагов, включая физику и оптику. При выдаче на CPU доступны четыре массива NumPy. На GPU готовые RGB остаются внутри Kit после синхронизации CUDA. Передача другому процессу в это время не входит.</p>
<p class="summaryText">Порядок менялся в каждой из шести пар. Экономия рассчитана по разницам внутри пар. Два последних столбца показывают, сколько шагов заняло до 66,7 мс. В этой парной проверке выдачи RGB рендерер вызван сразу после шага физики с обычными настройками потоков Kit. В тесте общей политики у каждого процесса есть лимит потоков. Проверена загрузка сервера во время каждого замера.</p>
<div class="tableWrap"><table><thead><tr><th>Боковые камеры</th><th>CPU, с</th><th>GPU, с</th><th>Экономия,<br>мс/шаг</th><th>GPU быстрее</th><th>CPU успел</th><th>GPU успел</th></tr></thead><tbody>"""+lines+"""</tbody></table></div></section>"""
        page=page.replace('<a href="#method">Методика</a>', '<a href="#receiver">Выдача RGB</a><a href="#method">Методика</a>')
page=page.replace('@@CADENCE@@',calendar).replace('@@RECEIVER@@',receiver).replace('@@STEADY@@',steady)
profile=out/'sides'
if (profile/'left-wide.png').exists():
    import hashlib,struct
    modes=[]
    proof_all=json.loads((out/'checks.json').read_text())
    def fmt(x,p=2):return f'{x:.{p}f}'.replace('.',',')
    for dirname,label,keys,code in [
        ('','Studio · MuJoCo',['live-studio','wide-studio'],'size'),
        ('mj','Штатный MuJoCo',['live-mj','wide-mj'],'sizemj'),
        ('rtx','RTX Speed · Isaac',['live-rtx','wide-rtx'],'sizertx'),
        ('cycles-mujoco','Cycles · MuJoCo',[],'cycles')]:
        root=profile/dirname
        if not (root/'left-wide.png').is_file():continue
        proof=json.loads((root/'record.json').read_text())
        assert len(proof['checks'])==12
        shift=0.
        for check in proof['checks']:
            if check['camera'] not in ('left','right'):continue
            shift=max(shift,max(map(abs,check['shift_xy_px'])))
            if check['step']!=8:continue
            for tag,size in [('standard',(640,480)),('wide',(1280,800))]:
                f=root/(check['camera']+'-'+tag+'.png')
                b=f.read_bytes()
                assert hashlib.sha256(b).hexdigest()==check[tag+'_sha256']
                assert struct.unpack('>II',b[16:24])==size
        assert shift<(.1 if dirname=='' else 3.)
        perf=''
        if keys and set(keys)<=set(data['series']):
            def at(k):return {v['envs']:v['sps']for v in data['series'][k]['values']}
            a,b=map(at,keys)
            common=set(a)&set(b)
            if common:
                n=8 if 8 in common else min(common)
                perf=f'Число сред {n}. С боковыми 640 × 480 получено <b>{fmt(a[n])} с/с</b>, с 1280 × 800 — <b>{fmt(b[n])} с/с</b>. <a href="Parallel.html#{code}">Все замеры →</a>'
        if code=='cycles':
            wall=proof_all['cycles']['mujoco']['median_s']
            perf=f'Cycles на RTX 5090. За <b>{fmt(wall)} с</b> готовы 15 комплектов из четырёх полных кадров с физикой MuJoCo. Медиана трёх повторов движения. <a href="parallel/method.md">Методика →</a>'
        modes.append(dict(key=code,name=label,path='parallel/sides/'+(dirname+'/'if dirname else ''),perf=perf,shift=f'{shift:.3f}'.replace('.',',')))
    for folder,label,key,paired in [
        ('real-full','Studio · MuJoCo','real','size'),('real-mj','Штатный MuJoCo','real-mj','sizemj'),
        ('real-rtx-speed','RTX Speed · Isaac','real-rtx','sizertx'),('real-cycles','Cycles · MuJoCo','real-cycles','cycles')]:
        root=profile/folder
        if folder not in proof_all.get('reference',{}) or not (root/'left-sim.png').is_file():continue
        proof=json.loads((root/'record.json').read_text())
        for a in proof['files']:
            for kind,ext in [('real','jpg'),('sim','png'),('sim-off','png')]:
                asset=root/(a['camera']+'-'+kind+'.'+ext)
                assert hashlib.sha256(asset.read_bytes()).hexdigest()==a[kind.replace('-','_')+'_sha256']
                if ext=='png':assert struct.unpack('>II',asset.read_bytes()[16:24])==(1280,800)
        rec=dict(key=key,name=label,real=True,path='parallel/sides/'+folder+'/',paired=paired,lights={})
        for led in [True,False]:
            summary=next(m for m in proof['means']if m['group']=='validation' and m['led']==led)
            demo={r['camera']:r for r in proof['rows']if r['group']=='development' and r['led']==led}
            assert len(demo)==2
            mini={k:{field:fmt(v[field],3 if field=='f1'else 2)for field in ('full','centre','wings','board','f1')}for k,v in demo.items()}
            real_labels={k:fmt(summary[k],3 if k=='f1'else 2)for k in ('full','centre','wings','board','f1')}
            rec['lights']['on'if led else 'off']=dict(demo=mini,metrics=real_labels)
        detail=proof_all.get('detail',{}).get(proof['quality'])
        if detail:
            rec['detail']={name:{k:fmt(x[k],2 if k=='board'else 3)for k in ('f1_1','f1_3','board')}for name,x in detail['metrics'].items()}
        if proof['quality'] in proof_all.get('lens',{}):
            lens=proof_all['lens'][proof['quality']]
            rec['lens']=dict(path='parallel/sides/lens-'+proof['quality']+'/',means={
                tag:{k:fmt(x[k],3 if k=='f1'else 2)for k in ('full','board','f1')}for tag,x in lens['means'].items()})
        modes.append(rec)
    if any(v.get('real')for v in modes):
        page=page.replace('Сравнить детали и обзор</a>.','Сравнить детали и обзор</a> · <a href="Sides.html#real">Проверить по записи</a>.')
    side=Path(__file__).with_name('sides.html').read_text().replace('@@PROFILES@@',json.dumps(modes,ensure_ascii=False))
    (out.parent/'Sides.html').write_text(side)
else:
    page=page.replace('<a href="Sides.html" id="sideLink">D455</a>','')
for path in re.findall('href="parallel/([^"]+)"',page):
    assert (out/path).is_file(),path
target=out.parent/'Parallel.html'
target.with_suffix('.tmp').write_text(page)
target.with_suffix('.tmp').replace(target)
print(target, target.stat().st_size)


