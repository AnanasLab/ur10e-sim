"""Run public API comparisons in isolated copies, including the diagnostic CUDA path."""

from sorbonne.paths import *
import subprocess, shutil, re, sys


def isolated(label, solver):
    stage = ROOT / "cache" / "devices" / label
    for folder in ("cache", "logs", "results"):
        (stage / folder).mkdir(exist_ok=True, parents=True)
    for folder in ("sorbonne", "tests", "tools"):
        shutil.copytree(
            ROOT / folder,
            stage / folder,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for name in ("artifacts", "source", "configs", "results/cases", "results/motion"):
        if not (stage / name).exists():
            (stage / name).symlink_to(ROOT / name)
    if solver == "gpu":
        p = stage / "sorbonne/physx.py"
        s = p.read_text()
        assert "CreateEnableGPUDynamicsAttr(False)" in s, "expected CPU production setup"
        s = (
            s.replace("CreateEnableGPUDynamicsAttr(False)", "CreateEnableGPUDynamicsAttr(True)")
            .replace("CreateBroadphaseTypeAttr('SAP')", "CreateBroadphaseTypeAttr('GPU')")
            .replace('CreateBroadphaseTypeAttr("SAP")', 'CreateBroadphaseTypeAttr("GPU")')
        )
        p.write_text(s)
    else:
        assert solver == "cpu"
    return stage


def execute(d, args, extra=None):
    env = dict(os.environ, PYTHONPATH=str(d), **(extra or {}))
    subprocess.run([sys.executable, "-m", *args], cwd=d, env=env, check=True)


def physics(label, solver, mode="off"):
    d = isolated(label, solver)
    execute(d, ["tests.benchmark", "isaac", mode, "--force"])
    f = d / "results" / "bench" / "isaac" / mode
    a = read(f / "metrics.json")
    for kind, data in a["statistics"].items():
        print(
            "RESULT",
            label,
            solver,
            mode,
            kind,
            "first move ms",
            round(a["first_motion_ms"], 2),
            {
                k: [round(data[k][v], 3) for v in ["p50", "p95"]]
                for k in ("physics", "ready", "full", "contacts", "loop")
            },
            "match",
            a["match"],
            flush=True,
        )
    dest = RESULT / "devices" / label / mode
    dest.mkdir(exist_ok=True, parents=True)
    for fn in ("metrics.json", "times.csv", "trajectory.npy"):
        shutil.copyfile(f / fn, dest / fn)
    for p in (d / "logs").glob("kit-*.log"):
        shutil.copyfile(p, dest / p.name)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        physics(*job.split("/"))


def sensor_stage(label, solver, endpoint, mode, limit):
    d = isolated(label, solver)
    if endpoint == "cuda":
        p = d / "sorbonne/rtx.py"
        s = p.read_text()
        s, n = re.subn(
            r"""if\s+quality\s+in\s+CUDA_MODES\s+else\s+[\x27"]cpu[\x27"]""", "if True else 'cpu'", s
        )
        assert n == 1
        p.write_text(s + "\nfrom tools.cuda_probe import install\ninstall()\n")
    assert endpoint in ("cuda", "host")
    cfg = d / "results" / "fit"
    if not cfg.exists():
        cfg.symlink_to(RESULT / "fit")
    output = RESULT / "devices" / label / mode
    output.mkdir(exist_ok=True, parents=True)
    execute(d, ["tools.gpu_measure", str(output), endpoint, mode, str(limit)])
