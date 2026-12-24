"""Small offline verification of the full D455 profile. No network or physical devices."""
import os
os.environ.setdefault('MUJOCO_GL','disable')
from sorbonne import Config, Env, block, at_table
from sorbonne.model import TABLE, RIG
import numpy as np
import mujoco
import json
from pathlib import Path
import platform
import sys

def demo():
    measurements = {'mujoco':mujoco.mj_versionString(),'machine':platform.machine()}
    with Env(Config(engine='mujoco',chess=True,quality='off',seed=17)) as env:
        obs,info=env.reset()
        q0=obs['q'].copy()
        assert len(info['objects'])==34
        assert all(RIG[k]['size']==[1280,800] for k in ('left','right'))
        start={k:v['pose'].copy() for k,v in info['objects'].items() if k.startswith('piece_')}
        assert len(start)==32
        actions=[]
        for i in range(15):
            q=q0.copy()
            q[0]+=.01*np.sin(np.pi*(i+1)/15)
            actions.append(dict(q=q))
        for i,action in enumerate(actions):
            if i==7: saved=env.state()
            obs,reward,done,truncated,info=env.step(action)
            assert not done and not truncated
        assert obs['tick']==240 and obs['time_s']==1 and not obs['rgb']
        state={k:v['pose'].copy() for k,v in info['objects'].items()}
        drift=max(float(np.linalg.norm(state[k][:3,3]-start[k][:3,3])) for k in start)
        assert drift<.003 and len(info['contacts'])>=32
        restored,_=env.restore(saved)
        assert restored['tick']==112
        for action in actions[7:]:obs,_,_,_,info=env.step(action)
        replay=max(float(abs(state[k]-o['pose']).max())for k,o in info['objects'].items())
        assert replay<1e-8 and obs['tick']==240
        measurements['chess']=dict(pieces=len(start),ticks=int(obs['tick']),contacts=len(info['contacts']),
            max_drift_mm=drift*1000,max_repeat_matrix_diff=replay,model_sha256=env.backend.model_id,
            poses={k:p.tolist()for k,p in state.items()})
    cfg=Config(engine='mujoco',chess=False,robot=True,quality='off',objects=(block(xyz=at_table(.22,.04,.18)),))
    with Env(cfg) as env:
        obs,info=env.reset(seed=17)
        for i in range(15):
            obs,_,_,_,info=env.step()
        height=float((info['objects']['block']['pose'][:3,3]-TABLE['center'])@np.array(TABLE['Q'])[:,2])
        assert .019<height<.021
        assert any({v['a'],v['b']}=={'block','working_surface'} for v in info['contacts'])
        measurements['drop']=dict(height_mm=height*1000,model_sha256=env.backend.model_id)
    return measurements

if __name__=='__main__':
    data=demo()
    if len(sys.argv)>1:
        Path(sys.argv[1]).write_text(json.dumps(data,indent=2,allow_nan=False))
    result=data['chess']
    print('MuJoCo',data['mujoco'],data['machine'])
    print('Шахматы ·',result['pieces'],'фигуры ·',result['ticks'],'тиков ·',result['contacts'],'контактов')
    print('Максимальный сдвиг фигуры за 1 с, мм',round(result['max_drift_mm'],5))
    print('Расхождение после восстановления состояния',result['max_repeat_matrix_diff'])
    print('Высота центра куба над столом, мм',round(data['drop']['height_mm'],5))
