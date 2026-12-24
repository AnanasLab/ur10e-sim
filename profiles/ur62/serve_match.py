"""Loopback-only viewer. A random per-process prefix and allowlist cover the media."""
import mimetypes
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,unquote
ROOT=Path(__file__).resolve().parent.parent/'web'
ALLOWED=set('Game6.html status.json game6/ur.js game6/numbers.js game6/atlas.json game6/check.json game6/time.csv game6/moves.csv game6/areas.csv'.split())
for k in ['wrist','shoulder_down','left','right']:
    for prefix in ('','atlas-','real-'):
        ALLOWED.add('game6/'+prefix+k+'.mp4')
class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass
    def do_HEAD(self):self.send(False)
    def do_GET(self):self.send(True)
    def reject(self,code,extent=None):
        self.send_response(code)
        self.send_header('Content-Length','0')
        if extent:self.send_header('Content-Range','bytes */'+str(extent))
        self.end_headers()
    def send(self,body):
        url=unquote(urlsplit(self.path).path)
        prefix=self.server.prefix
        if not url.startswith(prefix):return self.reject(404)
        name=url[len(prefix):]or 'Game6.html'
        if re.fullmatch(r'observed/[0-9]{1,6}(?:-[0-9]{1,6}){5}',name):
            print('Playback visible',name,flush=True)
            self.send_response(204)
            self.end_headers()
            return
        if name not in ALLOWED:return self.reject(404)
        path=(ROOT/name).resolve()
        if not path.is_file()or ROOT not in path.parents:return self.reject(404)
        n=path.stat().st_size
        lo,hi=0,n-1
        ranges=self.headers.get('Range')
        if ranges:
            found=re.fullmatch(r'bytes=(\d{0,18})-(\d{0,18})',ranges.strip())
            if not found or ranges=='bytes=-':return self.reject(416,n)
            a,b=found.groups()
            if a:
                lo=int(a)
                hi=min(int(b),hi) if b else hi
            else:lo=max(0,n-int(b))
            if hi<lo or lo>=n:return self.reject(416,n)
        self.send_response(206 if ranges else 200)
        mime={'.mp4':'video/mp4','.js':'text/javascript','.gz':'application/gzip','.csv':'text/csv','.html':'text/html; charset=utf-8'}.get(path.suffix,mimetypes.guess_type(name)[0]or'application/octet-stream')
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(hi-lo+1))
        self.send_header('Accept-Ranges','bytes')
        if ranges:self.send_header('Content-Range',f'bytes {lo}-{hi}/{n}')
        self.send_header('Cache-Control','private, max-age=3600' if name.endswith('.mp4') else 'no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
        self.send_header('Referrer-Policy','no-referrer')
        self.end_headers()
        if not body:return
        try:
            with path.open('rb')as f:
                f.seek(lo)
                left=hi-lo+1
                while left:
                    part=f.read(min(128*1024,left))
                    if not part:break
                    self.wfile.write(part);left-=len(part)
        except (OSError,ConnectionError):pass
def main():
    key=sys.stdin.readline().strip()
    if not re.fullmatch('[0-9a-f]{40}',key):raise SystemExit('Missing viewer token')
    for file in ALLOWED:
        if not (ROOT/file).is_file():raise SystemExit('Missing '+file)
    server=ThreadingHTTPServer(('127.0.0.1',int(sys.argv[1])),Handler)
    server.prefix='/'+key+'/'
    def shutdown():
        try:sys.stdin.buffer.read()
        finally:server.shutdown()
    threading.Thread(target=shutdown,daemon=True).start()
    print('GAME6_READY',flush=True)
    try:server.serve_forever(poll_interval=.25)
    finally:server.server_close()
if __name__=='__main__':main()

