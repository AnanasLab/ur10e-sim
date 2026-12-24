"""Create a self-contained offline runtime and the small code archive from an explicit allowlist."""

from sorbonne.paths import *
import sys, tempfile, subprocess, shutil, hashlib, zipfile, time

PACKAGE = "sorbonne-linux-x86_64.tar.zst"
CODE = "sorbonne-code.zip"
SOURCES = (
    "README.md",
    "bin",
    "configs",
    "docs",
    "examples",
    "job",
    "launchers",
    "requirements.txt",
    "sorbonne",
    "tests",
    "tools",
    "viewer/offline.html",
    "viewer/review.html",
    "viewer/touch.html",
    "viewer/public/index.html",
    "viewer/public/style.css",
    "viewer/public/ui.js",
)
NEEDED = (
    SRC / "Isaac",
    SRC / "Residual.splat",
    ATLAS / "outputs/LightFit",
    ATLAS / "outputs/PanelAngle",
    ATLAS / "work/rounded/touch.npz",
    LOCAL / "2026-12-09/new-chat-2/outputs/robotiq-2f140-opening-validation.csv",
    RESULT / "motion/003656/sequence.json",
)
TOOLS = ("gllib", "wheelhouse", "blender-4.5.3-linux-x64")
EXCLUDE = {
    "__pycache__",
    ".DS_Store",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".git",
    "venv",
    ".venv",
}
OLD_ARTIFACTS = {"chess.xml", "visual.xml", "chess.usdc", "msh"}


def ignore(path, names):
    return [
        k for k in names if k in EXCLUDE or k.startswith("._") or k.endswith((".pyc", ".pyo", ".part"))
    ]


def add(q, t):
    if q.is_dir():
        shutil.copytree(q, t, ignore=ignore, symlinks=False)
    else:
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(q, t)


def files(d):
    return sorted(f for f in d.rglob("*") if f.is_file())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sidecar(path):
    s = digest(path) + "  " + path.name + "\n"
    f = path.with_name(path.name + ".sha256")
    tmp = f.with_suffix(".sha256.new")
    tmp.write_text(s)
    tmp.replace(f)
    print(path, path.stat().st_size, s.strip(), flush=True)


def build(base, ready):
    output = base.resolve()
    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="package-", dir=ROOT / "cache") as tmp:
        tmp = Path(tmp)
        stage = tmp / "sorbonne"
        stage.mkdir()
        for p in SOURCES:
            add(ROOT / p, stage / p)
        with zipfile.ZipFile(tmp / CODE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as z:
            for f in files(stage):
                z.write(f, f.relative_to(tmp))
        with zipfile.ZipFile(tmp / CODE) as z:
            assert z.testzip() is None
        (tmp / CODE).replace(output / CODE)
        sidecar(output / CODE)
        for q in NEEDED:
            add(q, stage / q.relative_to(ROOT))
        casefiles = sorted((RESULT / "cases").glob("*/case.json"))
        assert len(casefiles) == 12
        for f in casefiles:
            add(f, stage / f.relative_to(ROOT))
        for p in ART.iterdir():
            if p.name in OLD_ARTIFACTS or p.name.startswith("deck-") or ignore(ART, [p.name]):
                continue
            add(p, stage / "artifacts" / p.name)
        add(ROOT / "scenes", stage / "scenes")
        for p in TOOLS:
            add(ROOT / "cache" / p, stage / "cache" / p)
        if ready:
            from tools.delivery import assemble, bundle

            assemble()
            bundle(stage / "report")
            for doc in ("speed-quality.csv", "latency.csv"):
                add(RESULT / "report" / doc, stage / "results" / "report" / doc)
        stats = []
        for f in files(stage):
            assert not f.is_symlink()
            rel = f.relative_to(stage)
            if any(c in str(rel) for c in ("\r", "\n", "\\")):
                raise ValueError(rel)
            stats.append(digest(f) + "  " + rel.as_posix() + "\n")
        (stage / "SHA256SUMS").write_text("".join(stats))
        print(len(stats), "files ready", flush=True)
        subprocess.run(
            [
                "tar",
                "--sort=name",
                "--owner=0",
                "--group=0",
                "--numeric-owner",
                "--use-compress-program=zstd -T2 -4",
                "-cf",
                PACKAGE,
                "sorbonne",
            ],
            cwd=tmp,
            check=True,
        )
        (tmp / PACKAGE).replace(output / PACKAGE)
        sidecar(output / PACKAGE)


if __name__ == "__main__":
    build(
        ROOT / "release" if "--test" not in sys.argv else ROOT / "cache" / "candidate",
        "--test" not in sys.argv,
    )
