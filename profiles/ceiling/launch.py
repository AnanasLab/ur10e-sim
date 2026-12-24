"""Local loopback viewer for one remote renderer. The SSH child owns the renderer."""
import sys, pathlib, os, json, time, math, socket, threading, urllib.request, signal, subprocess
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlparse
ROOT=pathlib.Path(__file__).resolve().parent
PORT=int(os.environ.get('SORBONNE_VIEW_PORT','18766'))
host='127.0.0.1:%d'%PORT
url='http://'+host
remote="set -e; export R=/home/robot/sorbonne-sim; export H=$R/results/ceiling-d405 W=$R/results/exposure-d415 Z=$R/results/bake-d415; cd \"$H/twin\"; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl PYTHONPATH=$H/twin:$H/code:$W/code:$W:$Z:$R/results/game6-20261212/code; exec \"$R/.venv/bin/python\" -u \"$H/twin/code/twin_view.py\""
common=['/usr/bin/ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ServerAliveInterval=12','-o','ServerAliveCountMax=5','-o','ConnectTimeout=84','-o','IPQoS=none','-o','Compression=no']
direct=['robot-lab']
last=time.monotonic()
proc=None
lock=threading.Lock()
closing=threading.Event()
setup={'app':'sorbonne-arm','ready':False}
def stop():
    global proc
    p=proc;proc=None
    if p is None:return
    try:p.stdin.close()
    except OSError:pass
    try:p.wait(timeout=6)
    except subprocess.TimeoutExpired:
        p.terminate()
        try:p.wait(timeout=3)
        except subprocess.TimeoutExpired:p.kill()
    p.stdout.close()
def init():
    global proc,last,setup
    with lock:
        if proc and proc.poll() is None and setup.get('ready'):return
        stop()
        setup={'app':'sorbonne-arm','ready':False}
        for route in (direct,):
            if closing.is_set():return
            print('Запуск Isaac Sim на RTX 5090', 'через robot-lab',flush=True)
            try:
                proc=subprocess.Popen(common+route+[remote],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
                ready=json.loads(proc.stdout.readline(16384))
                if not ready.get('ready'):raise RuntimeError('Нет ответа от Isaac')
                last=time.monotonic()
                setup=dict(ready,app='sorbonne-arm')
                print('Готово. '+url+'/',flush=True)
                return
            except Exception as e:
                print('Не удалось запустить рендер.',str(e),flush=True)
                stop()
        setup=dict(setup,error=True)
def validate(v):
    def num(x):return type(x) in (int,float) and math.isfinite(x)
    assert type(v) is dict and type(v.get('live')) is bool
    assert v.get('cam') in ('grid','left','right','shoulder_down','wrist')
    assert type(v['q']) is list and len(v['q'])==6 and all(num(x) and -360<=x<=360 for x in v['q'])
    assert num(v['pre']) and 0<=v['pre']<=255
    assert set(v)<=set(('cam','q','pre','live','delta','color'))
    if 'color' in v:assert type(v['color']) is bool
    if 'delta' in v:assert type(v['delta']) is list and len(v['delta'])==3 and all(num(x) and abs(x)<=60 for x in v['delta'])
class Page(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def reply(self,code,typ,body):
        self.send_response(code)
        self.send_header('Content-Type',typ)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.end_headers()
        try:self.wfile.write(body)
        except (ConnectionResetError,BrokenPipeError):pass
    def data(self,v,code=200):return self.reply(code,'application/json',json.dumps(v).encode())
    def do_GET(self):
        global last
        if self.headers.get('Host')!=host:return self.send_error(403)
        path=urlparse(self.path).path
        if path=='/':return self.reply(200,'text/html; charset=utf-8',(ROOT/'index.html').read_bytes())
        if path=='/compare':return self.reply(200,'text/html; charset=utf-8',(ROOT.parent/'Twin.html').read_bytes())
        if path=='/info':
            if self.headers.get('X-Arm')=='1':last=time.monotonic()
            return self.data(setup)
        self.send_error(404)
    def do_POST(self):
        global last,setup
        if self.headers.get('Host')!=host or self.headers.get('Origin')!=url or self.headers.get('X-Arm')!='1':return self.send_error(403)
        last=time.monotonic()
        if self.path=='/restart':
            if not setup.get('ready') and setup.get('error'):
                setup={'app':'sorbonne-arm','ready':False}
                threading.Thread(target=init,daemon=True).start()
            return self.data({'ok':True})
        if self.path!='/frame':return self.send_error(404)
        try:
            size=int(self.headers['Content-Length']);assert 0<size<1800
            v=json.loads(self.rfile.read(size));validate(v)
        except Exception:return self.data({'error':'bad request'},400)
        if not setup.get('ready'):return self.data({'error':'offline'},503)
        with lock:
            try:
                proc.stdin.write(json.dumps(v,separators=(',',':')).encode()+b'\n');proc.stdin.flush()
                line=proc.stdout.readline(8192)
                n=sum(json.loads(line)['sizes'])
                if not 0<n<16000000:raise IOError()
                binary=proc.stdout.read(n)
                if len(binary)!=n:raise EOFError()
            except Exception:
                setup={'app':'sorbonne-arm','ready':False,'error':True}
                stop()
                return self.data({'error':'no renderer'},503)
        self.reply(200,'application/octet-stream',line+binary)
def show():
    if '--no-open' not in sys.argv:subprocess.run(['/usr/bin/open',url+'/'],check=False)
def main():
    global setup
    try:server=ThreadingHTTPServer(('127.0.0.1',PORT),Page)
    except OSError:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url+'/info',timeout=3) as r:
            if json.load(r).get('app')!='sorbonne-arm':raise
        print('Демо уже открыто. '+url+'/')
        show();return
    def shutdown(*_):closing.set()
    for sig in [signal.SIGINT,signal.SIGTERM,signal.SIGHUP]:signal.signal(sig,shutdown)
    print('Виртуальная рука UR10e · '+url+'/',flush=True)
    print('Оставьте это окно открытым. Ctrl+C завершает сеанс.',flush=True)
    thr=threading.Thread(target=server.serve_forever,daemon=True);thr.start()
    threading.Thread(target=init,daemon=True).start()
    try:
        if (ROOT/'index.html').is_file():show()
        while not closing.wait(.8):
            if time.monotonic()-last>1800:break
            if proc and proc.poll() is not None and setup.get('ready'):
                setup={'app':'sorbonne-arm','ready':False,'error':True}
    finally:
        closing.set()
        server.shutdown();server.server_close()
        stop()
        print('Демо остановлено.',flush=True)
if __name__=='__main__':main()





