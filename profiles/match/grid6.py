"""Assemble the HD overview with two 1536x912 panels and a hidden matte."""
from pathlib import Path
import subprocess as sp
from index6 import *
from audit6 import timeline,get_frame,check_plane,checks
import cv2 as cv
def make(p):
    cmd='ffmpeg -v error -nostdin -y -filter_complex_threads 4'.split()
    parts=[];pack=[];pos=[]
    for i,k in enumerate(cams):
        cmd+='-hwaccel cuda -hwaccel_output_format cuda -threads 1 -i'.split()+[str(p/(k+'.mp4'))]
        w=768;h=432 if i<2 else 480
        x=(i%2)*w;y=0 if i<2 else 432
        parts.append(f'[{i}:v]scale_cuda=1536:{3*h//2}:format=yuv420p:interp_algo=lanczos,hwdownload,format=yuv420p,split=3[v{i}a][v{i}b][v{i}c]')
        for j,(width,height,sx,sy,dx,dy) in enumerate([(w,h,0,0,x,y),(w,h,w,0,x+2*w,y),(w//2,h//2,0,h,x//2,912+y//2)]):
            parts.append(f'[v{i}{chr(97+j)}]crop={width}:{height}:{sx}:{sy}[out{i}{j}]')
            pack.append(f'[out{i}{j}]');pos.append(f'{dx}_{dy}')
    parts.append(''.join(pack)+'xstack=inputs=12:fill=black:shortest=1:layout='+'|'.join(pos)+'[result]')
    dest=p/'grid-pre.mp4'
    cmd+=['-filter_complex',';'.join(parts),'-map','[result]']
    cmd+='-an -c:v h264_nvenc -preset p5 -rc vbr -b:v 0 -cq 20 -spatial-aq 1 -aq-strength 7 -bf 3 -rc-lookahead 18 -g 30 -pix_fmt yuv420p -movflags +faststart'.split()
    print('encoding',flush=True)
    sp.run(cmd+[str(dest)],check=True)
    info=timeline(dest,3072,1368,N)
    print(info,flush=True)
    obj=Batch('render-1');cv.setNumThreads(1)
    small={f:get_frame(dest,f)for f in checks}
    summary={}
    for i,k in enumerate(cams):
        m=obj.masks(k);z={}
        for f in checks:
            h=432 if i<2 else 480
            z[str(f)]=check_plane(small[f],(i%2)*w,0 if i<2 else 432,w,h,912,m.read(f),get_frame(obj.movie(k),f))
        m.close()
        summary[k]=z
    print('Verified',len(checks)*4,'panels',flush=True)
    dest.replace(p/'grid.mp4')
    write(p/'grid.json',dict(**info,checks=summary))
if __name__=='__main__':make(Path('twins'))
