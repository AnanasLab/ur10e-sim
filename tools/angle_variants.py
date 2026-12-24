"""Reproduce the transform precision experiment outside the production package."""

import shutil
from pathlib import Path
import subprocess, os, sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    for name in ("float", "unit", "double", "both"):
        d = ROOT / "cache" / "angles" / name
        d.mkdir(exist_ok=True, parents=True)
        for link in ("artifacts", "results"):
            p = d / link
            if not p.exists():
                p.symlink_to(ROOT / link)
        for sub in ("sorbonne", "tests"):
            shutil.copytree(
                ROOT / sub, d / sub, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
            )
        p = d / "sorbonne" / "physx.py"
        s = (
            (ROOT / "tools/controls/physx.before")
            .read_text()
            .replace(
                "node.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)",
                "node.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)",
            )
            .replace("q.Set(Gf.Quatd", "q.Set(Gf.Quatf")
        )
        if name in ("double", "both"):
            s = s.replace(
                "node.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)",
                "node.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)",
            ).replace("q.Set(Gf.Quatf", "q.Set(Gf.Quatd")
        if name in ("unit", "both"):
            s = s.replace("write_pose(p,s['pose'])", "tr_prop,orient_prop=write_pose(p,s['pose'])")
            s = s.replace("self.dyn[k]=(node,a,com)", "self.dyn[k]=(node,a,com,tr_prop,orient_prop)")
            s = s.replace("node,body,com=self.dyn[k]", "node,body,com,tr_prop,orient_prop=self.dyn[k]")
            s = s.replace(
                "pose=np.asarray(node.GetLocalTransformation()).T.copy()",
                "quat=orient_prop.Get()\n                pose=mat(list(tr_prop.Get()),[*list(quat.GetImaginary()),quat.GetReal()])",
            )
        p.write_text(s)
        print(name, flush=True)
        subprocess.run(
            [sys.executable, "-m", "tests.angles", "isaac", name],
            cwd=d,
            env=dict(os.environ, PYTHONPATH=str(d)),
            check=True,
        )


if __name__ == "__main__":
    main()
