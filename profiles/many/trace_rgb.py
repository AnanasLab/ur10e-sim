"""Collect first-take failure evidence and predetermined diagnostic restarts on robot-lab."""
from pathlib import Path
import json,re,hashlib,sys
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def collect(project,cache):
    out=cache/'raw/rgb-restarts'
    out.mkdir(exist_ok=True,parents=True)
    records=[]; deferred=[]
    for job in ['D455IxRTX','D455checkRTX','D455checkRTXB','D455checkRTXC','D455checkRTXD','D455checkRTXE']:
        stamp=project/'logs'/(job+'.exit')
        f=stamp.with_suffix('.log')
        rc=int(stamp.read_text().strip())
        block=f.read_text(errors='replace').split('RUN 3 rtx-speed')[-1]
        row=dict(run=job,returncode=rc,log_sha256=sha(f),
            lines=[l[:180] for l in block.splitlines() if l.startswith(('TRIAL 3 ','READY 3 ','RESULT 3 ','CHECK-RGB','AssertionError:','RuntimeError: not enough memory'))])
        if job=='D455IxRTX':
            # The worker traceback and the parent's rethrow report the same error.
            err,=set(re.findall(r"AssertionError: \('rtx-speed', ([0-9.]+)\)",block))
            assert rc and float(err)>=10.
            row['worst_sparse_mae']=float(err)
        elif rc and 'RuntimeError: not enough memory' in block:
            assert 'READY 3 ' not in block and 'TRIAL 3 ' not in block
            deferred.append(row)
            continue
        elif rc==0:
            src=cache/('diag-'+job)/'3.json'
            d=json.loads(src.read_bytes())
            assert d['wide'] and not d['gpu']and d['quality']=='rtx-speed'and d['engine']=='isaac'
            assert len(d['rows'])==5 and d['n']==3
            row.update(sha256=sha(src),data=d)
        records.append(row)
    assert len(records)==4
    data=dict(before_initialization=deferred,quality='rtx-speed',engine='isaac',physics='cpu',side_size=[1280,800],n=3,checks=[1,8,15],cutoff_mae=10.,runs=records)
    (out/'record.tmp').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    (out/'record.tmp').replace(out/'record.json')
    print([(a['run'],a['returncode'])for a in records])
if __name__=='__main__':
    root=Path.cwd()
    collect(root,root/'cache/parallel-20261212')

