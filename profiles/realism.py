"""Descriptive comparison of three real motions, measured without fitting new parameters."""
import csv, math, statistics as stats
from pathlib import Path
src = Path("results/quality/per-frame.csv")
dst = Path("results/report/realism.csv")
keys = ["mae","ssim","fg_mae","fg_edge","piece_edge","piece_mae","board_mae","wall_mae","clear_mae","cell_de76","bg_mae","arm_edge"]
modes = [('mujoco','mj'),('isaac','fast'),('isaac','studio'),('isaac','rtx-speed'),('isaac','cycles')]
cams = ["wrist","shoulder_down","left","right"]
sequences = ('003656','001548','212636')
reference = {(f"move-{s}-{n:02d}",c) for s in sequences for n in range(16) for c in cams}
with src.open(encoding="utf-8-sig") as file:
    rows=[r for r in csv.DictReader(file) if r["series"].startswith("motion")]
table=[]
for e,m in modes:
    pool = [r for r in rows if r["engine"]==e and r["mode"]==m]
    assert len(pool)==len(reference) and {(r['id'],r['camera']) for r in pool}==reference,(e,m,len(pool))
    assert all(r["led"]==str('212636' not in r['id']) for r in pool)
    for subset in ('all',*sequences):
        for cam in ('all',*cams):
            sample=[r for r in pool if cam in ('all',r['camera']) and (subset=='all' or subset in r['id'])]
            out={"engine":e,"mode":m,"session":subset,"camera":cam,"n":len(sample)}
            for feature in keys:
                values=[float(r[feature]) for r in sample if r[feature] and math.isfinite(float(r[feature]))]
                out[feature]=round(stats.fmean(values),7) if values else None
                out['n_'+feature]=len(values)
            assert all(out['n_'+k]==len(sample) for k in ('mae','piece_edge','fg_mae','ssim'))
            table.append(out)
            if subset==cam=='all' or (m=='studio' and subset=='all'):
                print(e,m,cam,*[out[k] for k in ('n','mae','fg_mae','piece_edge','bg_mae','n_bg_mae')])
assert len(table)==100
with dst.open("w",encoding="utf-8-sig",newline="") as file:
    writer=csv.DictWriter(file,list(table[0]))
    writer.writeheader()
    writer.writerows(table)

