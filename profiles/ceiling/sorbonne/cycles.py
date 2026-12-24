"""External Cycles/OptiX renderer with a persistent Blender process."""

from .model import *
from .light import light
from .kit import Kit
import os, sys, subprocess, uuid, tempfile, socket, time, cv2 as cv
from multiprocessing.connection import Connection


class Cycles(Kit):
    def __init__(self, cfg, quality, led):
        self.slot = None
        self.cfg = cfg
        self.q = quality
        self.led = led
        self.signature = None
        (ROOT / "logs").mkdir(exist_ok=True)
        if not BLENDER.is_file():
            raise RuntimeError(
                "Set SORBONNE_BLENDER to the Blender 4.5 executable. See docs/install.md"
            )
        self.log = ROOT / "logs" / ("cycles-" + uuid.uuid4().hex[:12] + ".log")
        self.dir = tempfile.TemporaryDirectory(dir=ROOT / "cache", prefix="cycles-")
        left, right = socket.socketpair()
        args = [
            str(BLENDER),
            "-b",
            str(ATLAS / "outputs/LightFit/Chess.blend"),
            "-noaudio",
            "-t",
            "10",
            "--python-exit-code",
            "1",
            "-P",
            str(ROOT / "sorbonne/cycles_worker.py"),
            "--",
            str(right.fileno()),
            self.dir.name,
        ]
        with self.log.open("wb") as log:
            self.proc = subprocess.Popen(
                args,
                cwd=ROOT,
                stdout=log,
                stderr=log,
                pass_fds=(right.fileno(),),
                start_new_session=True,
            )
        right.close()
        self.conn = Connection(left.detach())
        try:
            root = dict(
                cfg=asdict(cfg),
                rig={k: RIG[k] for k in cfg.cameras},
                led=led,
                q=quality,
                links=last(fk(Q0, 0)),
                initial=objects(Config(chess=True), {}),
                params=light("cycles"),
            )
            self.call("init", plain(root))
            from .fasteners import heads

            self.call("caps", heads()["data"].tobytes())
            from .visual import records

            meshes = list(records(cfg, {}))
            for r in meshes:
                if r["material"].startswith(("NVIDIA_", "Rig1290_")):
                    self.call("arm", r["owner"], r["material"], r["diffuse"],
                              r["rough"], r["metal"], r["data"].tobytes())
            if cfg.robot:
                self.call(
                    "details",
                    [
                        (r["owner"], r["path"], r["data"].tobytes())
                        for r in meshes
                        if r["owner"] and r["material"] in ("unknown", "Harness")
                    ],
                )
        except BaseException:
            self.close()
            raise

    def reset(self, specs):
        key = [
            (k, v["kind"], v["size"], v.get("symbol"), v.get("raised"), v.get("color"))
            for k, v in specs.items()
        ]
        if self.signature != key:
            dial = []
            if "clock" in specs:
                from .clock import records

                dial = [
                    (v["path"], v["rough"], v["diffuse"], v["tex"], v["data"].tobytes())
                    for v in records(specs["clock"]["raised"])
                ]
            self.call("setup", plain(specs), dial)
            self.signature = key

    def capture(self, links, cams, objs):
        stats = self.call(
            "draw", plain(dict(links, **{k: v["pose"] for k, v in objs.items()})), plain(cams)
        )
        start = time.perf_counter()
        pixels = {}
        for k in self.cfg.cameras:
            pixels[k] = cv.cvtColor(
                cv.imread(str(Path(self.dir.name) / (k + ".png"))), cv.COLOR_BGR2RGB
            )
        stats["read"] += time.perf_counter() - start
        return pixels, stats

    def close(self):
        try:
            super().close()
        finally:
            self.dir.cleanup()


def plain(d):
    if isinstance(d, dict):
        return {k: plain(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [plain(v) for v in d]
    if isinstance(d, np.ndarray):
        return d.tolist()
    if isinstance(d, np.generic):
        return d.item()
    return d
