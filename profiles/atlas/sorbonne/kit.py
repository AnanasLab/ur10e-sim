"""Own a Kit process to allow deterministic teardown and repeated creation."""

import os, subprocess, socket, signal, time, uuid
from multiprocessing.connection import Connection
from .paths import *


class Kit:
    def __init__(self, cfg, render=False, low_latency=False):
        (ROOT / "logs").mkdir(exist_ok=True)
        if not APP.is_file():
            raise RuntimeError(
                "Set SORBONNE_ISAAC_PYTHON to the Isaac Sim python.sh launcher. See docs/install.md"
            )
        self.log = ROOT / "logs" / ("kit-" + uuid.uuid4().hex[:12] + ".log")
        left, right = socket.socketpair()
        env = dict(
            os.environ,
            PYTHONPATH=str(ROOT),
            PRIVACY_CONSENT="N",
            OMP_NUM_THREADS="5",
            OPENBLAS_NUM_THREADS="1",
        )
        if low_latency:
            env.setdefault("SORBONNE_DELAY_PROBE", "zero-single")
        from .transport import mailbox, attach

        fd = mailbox(cfg) if render else -1
        self.slot = None
        fds = (right.fileno(), fd) if fd >= 0 else (right.fileno(),)
        try:
            with self.log.open("wb") as log:
                self.proc = subprocess.Popen(
                    [
                        str(APP),
                        str(ROOT / "sorbonne/worker.py"),
                        str(right.fileno()),
                        "1" if render else "0",
                        str(fd),
                    ],
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=log,
                    pass_fds=fds,
                    start_new_session=True,
                )
        except BaseException:
            if fd >= 0:
                os.close(fd)
            left.close()
            raise
        finally:
            right.close()
        self.conn = Connection(left.detach())
        try:
            self.slot = attach(fd)
        except BaseException:
            self.close()
            raise
        try:
            self.call("init", cfg)
        except BaseException:
            self.close()
            raise

    def call(self, op, *args):
        try:
            self.conn.send((op, args))
            if not self.conn.poll(180):
                raise TimeoutError(f"{op} timed out. {self.log}")
            ok, result = self.conn.recv()
            if not ok:
                raise RuntimeError(f"{self.log}\n{result}")
            if op in ("gfx_capture", "gfx_pinholes"):
                from .transport import load_image

                return load_image(self.slot, result)
            if op in ("reset", "advance"):
                from .transport import expand

                return expand(result)
            return result
        except (BrokenPipeError, EOFError, ConnectionResetError):
            raise RuntimeError(
                f"Kit stopped. {self.log}\n{self.log.read_text(errors='replace')[-1300:]}"
            ) from None

    def reset(self, specs, links):
        return self.call("reset", specs, links)

    def advance(self, n, frames):
        return self.call("advance", n, frames)

    def close(self):
        if self.conn.closed:
            return
        try:
            self.conn.send(("close", ()))
        except OSError:
            pass
        self.conn.close()
        if self.slot is not None:
            self.slot.close()
            self.slot = None
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
