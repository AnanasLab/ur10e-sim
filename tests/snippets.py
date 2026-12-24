"""Run the five shipped examples as independent client programs, preserving the original text."""

import os, re, subprocess, sys, tempfile
from sorbonne.paths import ROOT, RESULT, write


def run():
    doc = (ROOT / "docs/api.md").read_text()
    snippets = re.findall(r"^```python\n(.*?)^```\s*$", doc, re.S | re.M)
    assert len(snippets) == 5, len(snippets)
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    rows = []
    for i, program in enumerate(snippets, 1):
        with tempfile.TemporaryDirectory(prefix="example-", dir=ROOT / "cache") as d:
            proc = subprocess.run(
                [sys.executable, "-c", program], cwd=d, env=env, text=True, stdout=subprocess.PIPE
            )
            print("Python example", i, proc.returncode, proc.stdout, flush=True)
            proc.check_returncode()
            rows.append(dict(example=i, output=proc.stdout, exit=proc.returncode))
    write(RESULT / "examples.json", rows)


if __name__ == "__main__":
    run()
