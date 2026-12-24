from pathlib import Path
import os,shutil
src=Path(os.environ['D'])/'sorbonne'
dest=Path(os.environ['Z'])/'sorbonne'
assert not dest.is_symlink() and dest.resolve()!=src.resolve()
code=Path(__file__).parent
s=(src/'rtx.py').read_text()
s=s.replace('    def room_test(', (code/'kitmethods.py').read_text()+'\n    def room_test(')
(dest/'rtx.py').write_text(s)


for name in ('matte','hybrid','stream'):
    s=(code/(name+'.py')).read_text().replace('from matte import','from .bake_matte import').replace('from hybrid import','from .bake_hybrid import')
    (dest/('bake_'+name+'.py')).write_text(s)
s=(src/'render.py').read_text()
s=s.replace('        self.device = cls(env.cfg, env.quality, env.led)','''        self.stream=None
        self.bgmode=os.environ.get('SORBONNE_BG','live')
        if self.bgmode not in ('live','raw','difix','hybrid','hybrid3d','photo'):
            raise ValueError('SORBONNE_BG must be live, raw, difix, hybrid, hybrid3d or photo')
        if q!='rtx-speed' or env.led:self.bgmode='live'
        self.device = cls(env.cfg, env.quality, env.led)''')
s=s.replace('        self.device.reset(specs)','''        self.device.reset(specs)
        if self.bgmode!='live':
            from .bake_stream import Stream
            if self.stream is not None:self.stream.close()
            self.stream=Stream(self.cfg,specs,self.responses,self.bgmode)
            self.background_active=None
''')
s=s.replace('        pixels, times = self.device.capture(links, cams, objects)','''        apply=self.stream is not None and self.stream.supported(cams)
        if self.stream is not None and self.background_active!=apply:
            self.device.kit.call('gfx_bake_context','baked' if apply else 'live')
            self.background_active=apply
        if apply:self.stream.begin(links,cams,objects)
        pixels, times = self.device.capture(links, cams, objects)
        if apply:
            end=clock()
            pixels=self.stream.finish(pixels)
            times["background_finish"]=clock()-end''')
s=s.replace('        self.device.close()','''        try:
            if self.stream is not None:self.stream.close()
        finally:self.device.close()''')
assert 'background_finish' in s
(dest/'render.py').write_text(s)
