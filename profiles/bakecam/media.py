from score import *
from concurrent.futures import ThreadPoolExecutor
import subprocess as sp
out=ROOT/'media'
out.mkdir(exist_ok=True)
def encode(args):
    k,m=args
    w,h=RIG[k]['size']
    name=out/f'{k}-{m}.mp4'
    proc=sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s',f'{w}x{h}','-pix_fmt','rgb24','-r','15','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-preset','veryfast','-crf','16','-threads','3','-g','15','-movflags','+faststart',str(name)],stdin=sp.PIPE)
    for i in clip:proc.stdin.write(frame(k,i,m))
    proc.stdin.close();assert proc.wait()==0
    size=name.stat().st_size
    cap=cv.VideoCapture(str(name))
    n=0
    while cap.grab():n+=1
    assert n==count and cap.get(cv.CAP_PROP_FRAME_WIDTH)==w and cap.get(cv.CAP_PROP_FRAME_HEIGHT)==h
    cap.release()
    print(name.name,size,flush=True)
def photos():
    k='shoulder_down'
    i=24109
    H=local(i);x,y=cv.perspectiveTransform(np.float32([[[45,45]]]),H)[0,0].round().astype(int)
    print('center',x,y)
    for m in ['ref','live','raw','difix','hybrid']:
        a=frame(k,i,m)
        save(out/(m+'.jpg'),a,98)
        save(out/(m+'-detail.jpg'),a[y-112:y+112,x-237:x+237],99)
    save(out/'panel.jpg',np.hstack([cv.resize(frame(k,i,m)[y-105:y+105,x-168:x+168],(432,270),interpolation=cv.INTER_CUBIC)for m in ['live','hybrid','ref']]),98)
if __name__=='__main__':
    photos()
    with ThreadPoolExecutor(3) as pool:list(pool.map(encode,[(k,m) for k in keys for m in ['ref','live','hybrid','raw','difix'] if k!='wrist'or m not in ('raw','difix')]))
