from tests.lifecycle import *
from sorbonne.gl import Raster

if sys.argv[1] == "unbind":

    def close(self):
        if self.ctx:
            self.ctx.__enter__()
            self.ctx.finish()
            self.ctx.__exit__(None, None, None)
            self.ctx.release()
            self.ctx = None
            self.signature = None
            self.groups = []
            self.tex = {}
            self.fbos = {}
            self.mirrors = {}
            self.order = {}
            self.coating = {}

    Raster.close = close
run("egl-" + sys.argv[1], "mujoco", ["fast"], 5)
