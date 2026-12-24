"""Local monitor playback on robot-lab via its existing graphical session."""
import os,threading,subprocess,secrets
from pathlib import Path
from serve_match import Handler,ALLOWED,ROOT,ThreadingHTTPServer
def main():
    if not(os.getenv('WAYLAND_DISPLAY') or os.getenv('DISPLAY')):raise SystemExit('A graphical session is required')
    assert all((ROOT/n).is_file()for n in ALLOWED)
    srv=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    srv.prefix='/'+secrets.token_hex(20)+'/'
    url='http://127.0.0.1:%s'%srv.server_port+srv.prefix+'Game6.html#cam=shoulder_down&scale=hd&frame=259&play=1'
    task=threading.Thread(target=srv.serve_forever,daemon=True);task.start()
    p=Path.home()/'snap/firefox/common'/'sorbonne-game6-viewer'
    p.mkdir(parents=True,mode=0o700,exist_ok=True)
    env=dict(os.environ,MOZ_ENABLE_WAYLAND='1')
    try:
        return subprocess.call(['/usr/bin/firefox','--no-remote','--profile',str(p),'--new-window',url],env=env)
    finally:
        srv.shutdown();srv.server_close()
if __name__=='__main__':raise SystemExit(main())
