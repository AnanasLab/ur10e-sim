"""Source paths, nearest acquisition groups and true camera pixels."""

import numpy as np, cv2 as cv, csv, json
from sorbonne.model import *
from pathlib import Path

src = Path.home() / "chess-recordings"
out = RESULT / "references"
out.mkdir(exist_ok=True)
names = {
    "wrist": "wrist",
    "shoulder_down": "shoulder_down",
    "left": "right",
    "right": "left",
    "shoulder_other": "shoulder_other",
}
sync = {}
for folder in sorted(src.iterdir()):
    if not (folder / "wrist.csv").exists():
        continue
    print(folder.name)
    ts = {}
    for k, f in names.items():
        p = folder / f"{f}.csv"
        if not p.exists():
            continue
        rows = list(csv.DictReader(p.open()))
        if not rows:
            continue
        ts[k] = np.array(
            [[float(r["monotonic_s"]), int(r["first_frame"]), int(r["count"])] for r in rows]
        )
    if not ts:
        continue
    start = max(a[0, 0] for a in ts.values())
    stop = min(a[-1, 0] for a in ts.values())
    mid = ts["wrist"][:, 0]
    mid = mid[(mid >= start) & (mid <= stop)]
    all_m = []
    for t in mid:
        m = {k: a[np.argmin(abs(a[:, 0] - t))] for k, a in ts.items()}
        all_m.append(
            [
                t,
                max(r[0] for r in m.values()) - min(r[0] for r in m.values()),
                *itertools.chain.from_iterable(m.values()),
            ]
        )
    if not all_m:
        continue
    z = np.array(all_m)
    target = z[: min(24, len(z)), 1].argmin()
    shots = {}
    first = {}
    sd = out / folder.name
    sd.mkdir(exist_ok=True)
    with (sd / "frames.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["target", "span_s"] + [f"{k}_{n}" for k in ts for n in ("mono", "frame", "repeat")]
        )
        writer.writerows(all_m)
    for k, a in ts.items():
        cap = cv.VideoCapture(str(folder / (names[k] + ".mp4")))
        assert cap.isOpened()
        j = np.argmin(abs(a[:, 0] - z[target, 0]))
        fi = int(a[j, 1])
        for h in range(fi + 1):
            ok, frame = cap.read()
            if h in (0, fi) and ok:
                if k in ["left", "right"]:
                    if frame.shape[1] != 640:
                        hh, ww = frame.shape[:2]
                        ww1 = int(hh * 4 / 3) // 2 * 2
                        xx = (ww - ww1) // 2
                        frame = cv.resize(
                            frame[:, xx : xx + ww1], (640, 480), interpolation=cv.INTER_AREA
                        )
                    # MP4 is already upright. Four uses the opposite camera names.
                if k in CAMERAS and folder.name.startswith("20261211-000622"):
                    ref = cv.imread(str(ATLAS / "outputs/Four" / f"{k}-real.png"))
                    print(
                        k,
                        h,
                        ref.shape,
                        frame.shape,
                        [
                            round(np.abs(ref.astype(float) - v).mean(), 2)
                            for v in (frame, frame[::-1, ::-1])
                        ],
                    )
                if h == 0:
                    cv.imwrite(str(sd / f"{k}-initial.png"), frame)
                if h == fi:
                    cv.imwrite(str(sd / f"{k}.png"), frame)
        shots[k] = dict(
            monotonic_s=float(a[j, 0]),
            frame=fi,
            count=int(a[j, 2]),
            initial_s=float(a[0, 0]),
            distinct=len(a),
            last_s=float(a[-1, 0]),
        )
        cap.release()
    sync[folder.name] = dict(
        views=shots,
        period_s=stop - start,
        span_first_ms=1000 * np.ptp([r[0, 0] for r in ts.values()]),
        span_selected_ms=1000 * z[target, 1],
        p50_p95_span_ms=np.percentile(z[:, 1] * 1000, [50, 95]).tolist(),
    )
write(out / "sync.json", sync)
for f in sorted((CHESS / "runs").glob("*/recording.json")):
    name = Path(read(f)["folder"]).name
    if name not in sync:
        continue
    j = next(iter(sorted(f.parent.glob("[0-9]*.json"))), None)
    if not j:
        continue
    data = read(j)
    print(name, list(data)[:9], str(data.get("B"))[:118])
    write(out / name / "position.json", data)
    if (f.parent / "001.plan").is_file():
        try:
            write(out / name / "q.json", read(f.parent / "001.plan")[0]["edges"][0]["q"][0])
        except Exception as e:
            print(e)
