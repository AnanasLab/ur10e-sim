"""Kit-side latency and repeated-image probe. Uses real output pixels, not rendering counters alone."""

from .model import *
from PIL import Image
import time, os


def probe(g, d):
    from .rtx import rep, carb
    import omni.kit.app, omni.timeline

    d = Path(d)
    d.mkdir(exist_ok=True, parents=True)
    kit = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    keys = [
        "/app/hydraEngine/waitIdle",
        "/rtx/hydra/supportMultiTickRate",
        "/rtx/spg/enabled",
        "/app/updateOrder/checkForHydraRenderComplete",
        "/app/asyncRendering",
        "/app/asyncRenderingLowLatency",
        "/omni/replicator/RTSubframes",
        "/app/renderer/skipWhileMinimized",
        "/app/player/playSimulations",
        "/app/runLoops/main/rateLimitEnabled",
        "/renderer/multiGpu/enabled",
        "/app/renderer/waitIdle",
        "/omni/replicator/asyncRendering",
        "/rtx/rtpt/maxBounces",
        "/rtx/rtpt/maxSpecularAndTransmissionBounces",
        "/rtx/post/aa/op",
        "/rtx/post/dlss/execMode",
        "/rtx/rtpt/enableDirectLighting",
        "/rtx/rtpt/enablePathReuse",
    ]
    ticks = [0]

    def count(event):
        ticks[0] += 1

    sub = kit.get_update_event_stream().create_subscription_to_pop(count)

    def settings():
        return {s: g.settings.get(s) for s in keys}

    def setpose(a):
        l = last(fk(Q0 + np.array([0.055 * a, 0.0, 0.0, 0.0, 0.0, 0.0]), 191 * a))
        c = cameras(l, {k: mat(q=R.from_rotvec([-0.051 * a, 0.072 * a, 0.0]).as_quat()) for k in g.rgb})
        g.move(l, c, g.specs)

    def get():
        return {k: x.get_data(do_array_copy=True) for k, x in g.rgb.items()}

    def small(arr):
        return {
            k: np.asarray(Image.fromarray(a[:, :, :3]).resize((320, 180), Image.Resampling.BOX), "f")
            for k, a in arr.items()
        }

    ref = []
    for i in (0, 1):
        setpose(i)
        for j in range(12 if not i else 5):
            g.draw(1)
        ref.append(small(get()))
        for k, r in ref[-1].items():
            Image.fromarray(np.uint8(r)).save(d / (k + str(i) + ".png"))
    mask = {k: np.max(abs(ref[0][k] - ref[1][k]), axis=2) > 55 for k in g.rgb}

    def error(proj, want):
        s = {}
        for k, p in proj.items():
            m = mask[k]
            delta = float(np.mean(abs(p[m] - ref[want][k][m])))
            base = float(np.mean(abs(ref[0][k][m] - ref[1][k][m])))
            s[k] = round(delta / max(base, 0.01), 4)
        return s

    def series(tag, step, n=7):
        costs = []
        err = []
        ticks0 = []
        for j in range(n):
            pose = int(j % 2 == 0)
            s = ticks[0]
            t = time.perf_counter()
            setpose(pose)
            step()
            r = get()
            costs.append((time.perf_counter() - t) * 1e3)
            ticks0.append(ticks[0] - s)
            err.append(error(small(r), pose))
        maxerr = float(max(max(x.values()) for x in err[1:]))
        m = float(np.median(costs[1:]))
        rows.append(
            dict(
                mode=tag,
                ms=costs,
                error=err,
                ticks=ticks0,
                maximum=maxerr,
                median=m,
                settings=settings(),
            )
        )
        print("PROBE", tag, m, maxerr, ticks0, flush=True)
        write(d / "profile.json", rows)

    def upd(n):
        for _ in range(n):
            kit.update()

    rows = []
    series("2step", lambda: (g.draw(1), g.draw(1)), 5)
    series("1step", lambda: g.draw(1))
    series("sub2", lambda: g.draw(2))
    series("sub3", lambda: g.draw(3))
    for j in range(1, 5):
        series("kit%d" % j, lambda: upd(j))
    series("update-step", lambda: (upd(1), g.draw(1)))
    series("step-update", lambda: (g.draw(1), upd(1)))
    for j in (1, 2, 3):
        series(
            "sync%d" % j,
            lambda: rep.orchestrator.step(
                rt_subframes=j, delta_time=0.0, pause_timeline=False, wait_for_render=True
            ),
        )
    for j in (1, 2):
        series(
            "nowait%d" % j,
            lambda: rep.orchestrator.step(
                rt_subframes=j, delta_time=0.0, pause_timeline=False, wait_for_render=False
            ),
        )
    g.settings.set_bool("/app/asyncRendering", False)
    g.settings.set_bool("/omni/replicator/asyncRendering", False)
    g.settings.set_bool("/app/asyncRenderingLowLatency", False)
    g.settings.set_bool("/app/player/playSimulations", False)
    rep.orchestrator.set_capture_on_play(True)
    timeline.play()
    upd(8)
    for j in range(1, 5):
        series("play%d" % j, lambda: upd(j))
    timeline.pause()
    upd(3)
    return [[x["mode"], round(x["median"], 2), x["maximum"]] for x in rows]
