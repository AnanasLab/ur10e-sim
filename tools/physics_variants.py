"""Build isolated copies with controlled changes, sharing the immutable geometry assets."""

import shutil
from pathlib import Path
import subprocess, os, sys

ROOT = Path(__file__).resolve().parents[1]


def setup(name):
    d = ROOT / "cache" / "rest" / name
    d.mkdir(exist_ok=True, parents=True)
    for link in ("artifacts", "results", "source"):
        p = d / link
        if not p.exists():
            p.symlink_to(ROOT / link)
    for sub in ("sorbonne", "tests", "examples"):
        shutil.copytree(
            ROOT / sub, d / sub, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
        )
    for x in ("physx", "mj"):
        shutil.copyfile(ROOT / "tools/controls" / (x + ".before"), d / "sorbonne" / (x + ".py"))
    p = d / "sorbonne" / "physx.py"
    s = p.read_text()
    s = s.replace(
        "node.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)",
        "node.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)",
    ).replace("q.Set(Gf.Quatf", "q.Set(Gf.Quatd")
    if name.startswith("float"):
        s = s.replace(
            "node.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)",
            "node.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)",
        ).replace("q.Set(Gf.Quatd", "q.Set(Gf.Quatf")
    if "micro" in name:
        offset = int(name.split("micro")[-1]) * 1.0e-6
        s = s.replace("CreateContactOffsetAttr(.00035)", "CreateContactOffsetAttr(" + str(offset) + ")")
    if "strong" in name:
        s = s.replace("IterationCountAttr(12)", "IterationCountAttr(24)").replace(
            "IterationCountAttr(4)", "IterationCountAttr(8)"
        )
    if "short" in name:
        s = s.replace("IterationCountAttr(4)", "IterationCountAttr(2)")
    if "pgs" in name:
        s = s.replace("SolverTypeAttr('TGS')", "SolverTypeAttr('PGS')")
    if "sleep" in name:
        s = s.replace(
            "b.CreateSleepThresholdAttr(0.)",
            "b.CreateSleepThresholdAttr(5.e-6 if s['kind']=='piece'else 0.)",
        )
    if "stabilize" in name:
        s = s.replace(
            "b.CreateSleepThresholdAttr(0.)",
            "b.CreateStabilizationThresholdAttr(1.e-4);b.CreateSleepThresholdAttr(0.)",
        )
        s = s.replace(
            "px.CreateTimeStepsPerSecondAttr(",
            "px.CreateEnableStabilizationAttr(True);px.CreateTimeStepsPerSecondAttr(",
        )
    if "tight" in name:
        s = s.replace("CreateContactOffsetAttr(.00035)", "CreateContactOffsetAttr(.00012)")
    if "damped" in name:
        s = s.replace("b.CreateAngularDampingAttr(0.)", "b.CreateAngularDampingAttr(.34)")
    p.write_text(s)
    p = d / "sorbonne" / "mj.py"
    s = p.read_text()
    if name == "noslip":
        s = s.replace('integrator="implicitfast"', 'integrator="implicitfast" noslip_iterations="2"')
    if name.startswith("imp"):
        s = s.replace('impratio="5"', 'impratio="' + name[3:] + '"')
    p.write_text(s)
    return d


def execute(d, args):
    subprocess.run(
        [sys.executable, "-m", *args], cwd=d, env=dict(os.environ, PYTHONPATH=str(d)), check=True
    )


if __name__ == "__main__":
    engine, duration, hz, layout = sys.argv[1:5]
    for name in sys.argv[5:]:
        d = setup(name)
        execute(d, ["tests.drift", engine, name, duration, hz, layout])
