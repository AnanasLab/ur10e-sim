"""Run physical acceptance using a separate candidate tree and result directory."""

from tools.physics_variants import *


def verify(name, engine):
    d = setup(name)
    dst = ROOT / "cache" / "verification" / name
    dst.mkdir(exist_ok=True, parents=True)
    for sub in ("tests", "sorbonne", "examples"):
        shutil.copytree(
            d / sub, dst / sub, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
        )
    for sub in ("artifacts", "source", "tools"):
        p = dst / sub
        if not p.exists():
            p.symlink_to(ROOT / sub)
    path = dst / "results"
    path.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "results/contact-grid.json", path / "contact-grid.json")
    shutil.copyfile(ROOT / "results/contact-held.json", path / "contact-held.json")
    for test in ("mechanics", "angles", "contact", "contract"):
        execute(dst, ["tests." + test, engine, name] if test == "angles" else ["tests." + test, engine])
    execute(dst, ["tests.hold", engine])
    execute(dst, ["tests.solver_control", engine])
    print("passed", name, engine, flush=True)


if __name__ == "__main__":
    verify(*sys.argv[1:3])
