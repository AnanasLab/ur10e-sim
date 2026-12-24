"""Optional, isolated pause tracker. Use the same monotonic clock on all processes."""

import os, time, gc, resource, json
from pathlib import Path
from time import perf_counter as clock


def enable(role):
    dst = Path(os.environ["SORBONNE_PROFILE_STEPS"])
    dst.mkdir(parents=True, exist_ok=True)
    file = (dst / (role + "-" + str(os.getpid()) + ".jsonl")).open("a", 1)
    start = [None] * 3

    def callback(phase, info):
        i = info["generation"]
        if phase == "start":
            start[i] = clock()
            return
        t = start[i]
        if t and clock() - t > 0.001:
            file.write(
                json.dumps(dict(role=role, gc=i, t0=t, t1=clock(), collected=info["collected"])) + "\n"
            )

    gc.callbacks.append(callback)
    if role == "rtx":
        import omni.kit.app
        from sorbonne.rtx import RTX

        kit = omni.kit.app.get_app()
        ticks = [0]

        def count(event):
            ticks[0] += 1

        sub = kit.get_update_event_stream().create_subscription_to_pop(count)
        old = RTX.draw

        def timing(self, n):
            prev = ticks[0]
            t = clock()
            u = time.thread_time()
            p = time.process_time()
            a = old(self, n)
            self.probe = dict(
                ticks=ticks[0] - prev,
                t=clock() - t,
                cpu=time.thread_time() - u,
                process=time.process_time() - p,
            )
            return a

        report = RTX.capture

        def call(self, *args):
            _ = sub
            data, timing = report(self, *args)
            timing.update(
                ticks=self.probe["ticks"] * 0.001,
                thread=self.probe["cpu"],
                process=self.probe["process"],
            )
            return data, timing

        RTX.draw = timing
        RTX.capture = call
    return file
