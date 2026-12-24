"""Assemble the small report and validate its links. Uses only Python's standard library."""

from html.parser import HTMLParser
from pathlib import Path
import argparse
import csv
import json
import shutil
from urllib.parse import urlsplit, unquote

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results"
REPORT = RESULT / "report"
DOCS = ("api.md", "install.md", "verification.md")
PAGES = ("Sorbonne.html", "LED.html", "contacts.html")
METRICS = ("summary.csv", "cross-summary.csv", "per-camera.csv")
DETAIL = (
    "touch.json",
    "touch-bounds.json",
    "touch-rebuild.json",
    "touch-kinematics.json",
    "finite.json",
    "stand-audit.json",
)
COUNTS = {
    "endpoints": 4,
    "handoff": 80,
    "speed-quality": 76,
    "latency": 80,
    "matched-rgb": 2432,
    "transfer": 76,
    "high-rate": 22,
    "threads": 22,
    "endurance": 4,
    "devices": 12,
    "phase-grid": 60,
    "phase-rates": 24,
    "highlight": 21,
    "ledger": 1321,
    "summary": 347,
    "cross-summary": 180,
    "per-camera": 1388,
}


class Anchors(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = set()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if "id" in props:
            self.ids.add(props["id"])
        if tag == "a" and "href" in props:
            self.links.add(props["href"])


def check(folder):
    folder = folder.resolve()
    records = []
    for page in PAGES:
        source = (folder / page).read_text(encoding="utf-8")
        parser = Anchors()
        parser.feed(source)
        assert len(source) > 100_000 and parser.links
        for href in parser.links:
            path = urlsplit(href)
            if path.scheme or path.netloc:
                continue
            if not path.path:
                assert path.fragment in parser.ids, (page, href)
                continue
            dst = (folder / unquote(path.path)).resolve()
            assert folder in dst.parents and dst.is_file() and dst.stat().st_size > 0, (page, href)
    for name, total in COUNTS.items():
        p = folder / "metrics" / (name + ".csv")
        with p.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
            assert len(rows) == total, (p, total, len(rows))
            if name in ("latency", "transfer"):
                assert not any(float(x["pose_max"]) or float(x["velocity_max"]) for x in rows)
            if name == "speed-quality":
                assert all(int(x["count"]) == 45 and int(x["repeats"]) == 3 for x in rows)
                assert len(set((x["engine"], x["mode"], x["kind"]) for x in rows)) == total
        records.append([name, len(rows)])
    with (folder / "contacts.csv").open(encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.DictReader(f))) == 48
    for p in (folder / "metrics").glob("*.json"):
        json.loads(p.read_bytes())
    for name in ("live", "motion"):
        clip = folder / "preview" / (name + ".mp4")
        assert clip.stat().st_size > 100_000
        with clip.open("rb") as f:
            assert f.read(12)[4:8] == b"ftyp"
        json.loads(clip.with_suffix(".json").read_bytes())
    assert all((folder / n).stat().st_size > 1024 for n in DOCS)
    print(
        "Valid report",
        folder,
        "pages",
        len(PAGES),
        "tables",
        len(records),
        "rows",
        sum(x[1] for x in records),
    )
    return records


def assemble():
    dest = REPORT / "metrics"
    dest.mkdir(exist_ok=True, parents=True)
    for name in DOCS:
        shutil.copy2(ROOT / "docs" / name, REPORT / name)
    shutil.copy2(ROOT / "launchers/Compare.command", REPORT / "Compare.command")
    shutil.copy2(RESULT / "contacts.csv", REPORT / "contacts.csv")
    for f in REPORT.glob("*.csv"):
        shutil.copy2(f, dest / f.name)
    for name in METRICS:
        shutil.copy2(RESULT / "quality" / name, dest / name)
    for name in DETAIL:
        shutil.copy2(RESULT / name, dest / name)
    for name in ("ledger.csv", "coverage.json"):
        shutil.copy2(ROOT / "review" / name, dest / name)
    for name in ("source-check.json", "gallery-check.json", "sources.json", "verification.json"):
        shutil.copy2(REPORT / name, dest / name)
    for name in ("acrylic-off.jpg", "acrylic-on.jpg"):
        shutil.copy2(REPORT / name, REPORT / "preview" / name)
    check(REPORT)


def bundle(root):
    root.mkdir(exist_ok=True, parents=True)
    for name in DOCS + PAGES + ("contacts.csv", "Compare.command"):
        shutil.copy2(REPORT / name, root / name)
    for folder in ("metrics", "preview"):
        shutil.copytree(REPORT / folder, root / folder)
    check(root)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check", type=Path)
    opt = args.parse_args()
    if opt.check:
        check(opt.check)
    else:
        assemble()
