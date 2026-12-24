from pathlib import Path
import csv, json, zipfile,hashlib,collections
project=Path.cwd()
ledger=project/'review/ledger.csv'
items=list(csv.DictReader(ledger.open(encoding='utf-8-sig')))
assert len(items)==1321
seen={};missing=[];uncovered=[]
for r in items:
    idx=int(r['id'])
    path=Path(r['server'])
    if not (project/r['review_dir']).is_dir():missing.append([idx,'review'])
    if not path.is_file()or path.is_relative_to(Path('/tmp')):missing.append([idx,'file']);continue
    member=r['path'].split('::',1)[1] if path.suffix=='.zip'else ''
    if (path,member)not in seen:
        if member:
            with zipfile.ZipFile(path) as a:
                with a.open(member)as f:
                    digest=hashlib.file_digest(f,'sha256').hexdigest()
                    size=f.tell()
        else:
            with open(path,'rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            size=path.stat().st_size
        seen[path,member]=(digest,size)
    if r['sha256']!=seen[path,member][0]:missing.append([idx,'sha256'])
    if not r['evidence'] or not r['LED']or (r['medium']=='video' and r['status']=='ok'and not r['coverage_pts']):uncovered.append(idx)
sources=set(p for p,m in seen)
external=[Path.home()/'Videos/Sorbonne-Cameras',Path.home()/'chess-recordings']
newer=[]
for d in external:
    for f in d.rglob('*'):
        if f.is_file() and f.suffix.lower()in('.mp4','.mov','.mpeg','.webm','.mkv','.avi','.zip','.png','.jpeg','.jpg')and f not in sources and f.stat().st_mtime>ledger.stat().st_mtime:
            newer.append(str(f))
report=dict(ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),entries=len(items),unique_sha256=len({v[0]for v in seen.values()}),physical_files=len(sources),
    unique_locations=len(seen),inside_zips=sum(bool(k[1]) for k in seen),logical_bytes=sum(v[1] for v in seen.values()),
    missing=missing,missing_fields=uncovered,new_files=newer,led=dict(collections.Counter(r['LED']for r in items)),status=dict(collections.Counter(r['status']for r in items)))
print(str(report)[:600])
(project/'results/report/recordings-check.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
assert not missing and not uncovered and not newer

