"""First move preview from the same decoded images as the player."""
import numpy as np, json, subprocess as sp,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from source6 import *
video=Path('twins')
meta=load(Path('stats/data.json'))
m=meta['steps'][0]
w=448;h=w*19//16
s=4*w
frames=m['end']
def font(n,b=False):
    return ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoSans-'+('Bold'if b else 'Regular')+'.ttf',n)
def line(x,y,text,ink='#edf1eb',size=24,heavy=False):
    draw.text((x,y),text,font=font(size,heavy),fill=ink,anchor='lm')
tiles=[np.memmap(video/(k+'.tiles'),shape=(frames,w*(252 if i<2 else 280)*25//4),mode='r',dtype='u1')for i,k in enumerate(cams)]
cmd='ffmpeg -nostdin -v error -y -f rawvideo -pix_fmt rgb24 -s 1792x660 -r 15 -i - -an -c:v libx264 -threads 4 -pix_fmt yuv420p -crf 23 -g 30 -preset veryfast -movflags +faststart opening.mp4'
p=sp.Popen(cmd.split(),stdin=sp.PIPE)
for n in range(frames):
    layout=Image.new('RGB',(s,660),'#161c20');draw=ImageDraw.Draw(layout)
    for i,k in enumerate(cams):
        r=252 if i<2 else 280
        z=tiles[i][n,:6*w*r].reshape(r,2*w,3);x=(i%2)*w;y=62+(252 if i>=2 else 0)
        layout.paste(Image.fromarray(z[:,:w]),(x,y))
        layout.paste(Image.fromarray(z[:,w:]),(2*w+x,y))
    draw.rectangle((2*w-2,61,2*w+1,594),fill='#161c20')
    draw.ellipse((24,24,36,36),fill='#99cbf3');draw.ellipse((2*w+24,24,2*w+36,36),fill='#bcf0a4')
    line(50,30,'Запись',size=27,heavy=True)
    line(2*w+50,30,'Симуляция',size=27,heavy=True)
    line(2*w-232,30,'4 камеры    /    15 Гц','#b5c0c7',21)
    line(s-246,30,'Studio    /    RTX 5090','#b5c0c7',21)
    line(24,624,'06',ink='#a4b0ba',size=21,heavy=True)
    line(97,624,'1. e4','#c5f7a0',27,True)
    line(205,624,'e2 — e4','#c7cfd4',23)
    phase='Осмотр позиции'if n<149 else 'Подготовка'if n<173 else 'Захват'if n<238 else 'Перенос пешки'if n<281 else 'Отпускание'if n<295 else 'К часам'if n<401 else 'Нажатие часов' if n<414 else 'Возврат'
    line(393,624,phase,size=23,heavy=True)
    line(1100,624,'Гукеш — Синдаров   /   Первый полуход','#bbc4ca',21)
    line(s-176,624,(f'{n/15:04.1f} / 30.6 с').replace('.',','),size=22)
    draw.rectangle((0,655,round(s*(n+1)/frames),659),fill='#bceda2')
    p.stdin.write(layout.tobytes())
    if n==250:layout.save('opening.jpg',quality=93)
p.stdin.close();assert p.wait()==0
print(frames,Path('opening.mp4').stat().st_size)

