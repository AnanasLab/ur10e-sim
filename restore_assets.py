"""Copy missing optional rendering assets from a trusted D415 deployment."""
from pathlib import Path
import argparse
import hashlib
import shutil
import tempfile

ROOT = Path(__file__).resolve().parent

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def restore(source, check_only):
    count = 0
    for line in (ROOT / "external.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        target = ROOT / name
        if target.is_symlink() or not target.resolve().is_relative_to(ROOT):
            raise SystemExit(f"Unexpected path: {name}")
        if target.exists():
            if digest(target) != expected:
                raise SystemExit(f"Local file differs, leaving it intact: {name}")
        elif check_only:
            if digest(source / name) != expected:
                raise SystemExit(f"Source differs: {name}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
                with (source / name).open("rb") as stream:
                    shutil.copyfileobj(stream, tmp)
                tmp.flush()
                if digest(Path(tmp.name)) != expected:
                    raise SystemExit(f"Source differs: {name}")
                target.hardlink_to(tmp.name)
        count += 1
    print(f"Verified {count} assets.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    restore(args.source, args.check_only)
