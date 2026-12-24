import sys, os, traceback
from multiprocessing.connection import Connection

sys.path = [p for p in sys.path if os.path.realpath(p) != os.path.dirname(os.path.realpath(__file__))]
conn = Connection(int(sys.argv[1]))
want_render = sys.argv[2] == "1"
slot_fd = int(sys.argv[3]) if len(sys.argv) > 3 else -1
sys.argv = sys.argv[:1]
from isaacsim import SimulationApp

# Sensor latency experiments use the bundled Zero Delay experience explicitly.
probe = os.environ.get("SORBONNE_DELAY_PROBE", "") if want_render else ""
boot = {}
extra = []
if probe in ("zero", "zero-single"):
    from sorbonne.paths import APP

    boot["experience"] = str(APP.parent / "apps/isaacsim.exp.base.zero_delay.kit")
if probe in ("zero-single", "single"):
    extra.extend(["--/rtx/hydra/supportMultiTickRate=false"])
limit = os.environ.get("SORBONNE_KIT_RENDER_THREADS" if want_render else "SORBONNE_KIT_PHYSICS_THREADS")
if limit and int(limit) < 2:
    raise ValueError("Kit CPU thread limit below two failed the simulation step in this build.")
resource_options = {"limit_cpu_threads": int(limit)} if limit else {}
app = SimulationApp(
    {
        **resource_options,
        "headless": True,
        "multi_gpu": False,
        "renderer": "RealTimePathTracing",
        "disable_viewport_updates": True,
        "enable_crashreporter": False,
        "extra_args": extra,
    },
    **boot,
)
physics = graphics = slot = None
try:
    from sorbonne.physx import Physics
    from sorbonne.transport import attach, store_image, compact

    slot = attach(slot_fd)
    if os.environ.get("SORBONNE_PROFILE_STEPS"):
        from tools.jitter_probe import enable

        enable("rtx" if want_render else "physx")
    while True:
        try:
            op, args = conn.recv()
        except EOFError:
            break
        if op == "close":
            break
        try:
            if op == "init":
                cfg = args[0]
                physics = Physics(cfg) if not want_render else None
                answer = True
            elif op == "file":
                from sorbonne.portable import run_px

                answer = run_px(app, *args)
            elif op == "visual":
                if graphics:
                    graphics.close()
                from sorbonne.rtx import RTX

                graphics = RTX(app, cfg, *args)
                answer = True
            elif op == "gfx_calibration":
                answer = graphics.calibration(*args, buf=slot)
            elif op.startswith("gfx_"):
                answer = getattr(graphics, op[4:])(*args)
            else:
                answer = getattr(physics, op)(*args)
            if op in ("gfx_capture", "gfx_pinholes"):
                answer = store_image(slot, answer)
            if op in ("advance", "reset"):
                answer = compact(answer)
            conn.send((True, answer))
        except BaseException:
            traceback.print_exc()
            conn.send((False, traceback.format_exc()))
finally:
    if graphics:
        graphics.close()
    if physics:
        physics.close()
    if slot is not None:
        slot.close()
    conn.close()
    print("KIT_WORKER_CLOSED", flush=True)
    app.close(wait_for_replicator=False)
