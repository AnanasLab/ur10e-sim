"""Monotonic time domains from live/recording.py. Data files only, no device access."""

from tools.plate import *
import csv

REF = RESULT / "references"
PUBLIC = Path.home() / "chess-recordings"
SYNC = read(REF / "sync.json")
RUNS = {Path(read(p)["folder"]).name: p.parent for p in (CHESS / "runs").glob("*/recording.json")}
GAMES = {name[9:15]: name for name in SYNC}
VIEWS = {
    "wrist": "wrist",
    "shoulder_down": "shoulder_down",
    "left": "right",
    "right": "left",
    "shoulder_other": "shoulder_other",
}


def load_frame(k, a, flip=False):
    if flip:
        a = a[::-1, ::-1]
    if k in C[2:] and a.shape[1] != 640:
        # Sensor centers are measured independently of output size.
        assert a.shape[:2] == (800, 1280)
        h, w = 480, 640
        matrix = np.array([[0.6, 0, -64], [0, 0.6, 0]])
        a = cv.warpAffine(a, matrix, (w, h), flags=cv.INTER_LINEAR)
    assert a.shape[1::-1] == tuple(RIG[k]["size"])
    return a


class Game:
    def __init__(self, id):
        self.id = id
        self.name = GAMES[id]
        self.path = PUBLIC / self.name
        self.run = RUNS.get(self.name)
        self.position = sorted(self.run.glob("[0-9]*.json")) if self.run else []
        self.moves = [
            json.loads(line)
            for line in (self.path / "moves.jsonl").read_text().splitlines()
            if line.strip()
        ]
        self.snap = [v["video_s"] for v in self.moves if v["event"] == "snapshot"]
        self.recorded = {}
        for k, r in VIEWS.items():
            f = self.path / (r + ".csv")
            if not f.exists():
                continue
            entries = list(csv.DictReader(f.open()))
            if not entries:
                continue
            a = np.array(
                [[float(e["monotonic_s"]), int(e["first_frame"]), int(e["count"])] for e in entries]
            )
            assert (np.diff(a[:, 1]) == a[:-1, 2]).all()
            self.recorded[k] = a
        z = np.concatenate(list(self.recorded.values()))
        t = z[:, 0] - (z[:, 1] + z[:, 2] - 1.0) / 15
        low, high = (
            t.max() - 1 / 30.0 - 5.1e-7,
            min(t.min() + 1 / 30.0 + 5.1e-7, z[:, 0].min() + 5.1e-7),
        )
        self.time0 = (low + high) * 0.5
        self.bounds = (low, high)
        assert low <= high + 2e-6, (self.name, high - low)

    def nearest(self, t, k):
        a = self.recorded[k]
        idx = int(abs(a[:, 0] - (self.time0 + t)).argmin())
        z, n, count = a[idx]
        return dict(
            i=idx,
            frame=int(n),
            count=int(count),
            monotonic_s=z,
            t=z - self.time0,
            error_ms=1.0e3 * (z - self.time0 - t),
        )

    def select(self, t, width=0.15):
        times = self.recorded["wrist"][:, 0] - self.time0
        times = times[abs(times - t) <= width]

        def choice(u):
            x = {k: self.nearest(u, k) for k in C}
            delta = np.ptp([r["t"] for r in x.values()])
            return delta + 0.12 * abs(t - u), dict(
                shots=x, target_s=u, requested_s=t, span_ms=delta * 1000
            )

        return min((choice(u) for u in times), key=lambda q: q[0])[1]

    def frames(self, k, ids):
        ids = set(ids)
        if not ids:
            return {}
        cap = cv.VideoCapture(str(self.path / (VIEWS[k] + ".mp4")))
        assert cap.isOpened()
        frames = {}
        # Sequential decoding, including the intervening GOP for fragmented MP4.
        for n in range(max(ids) + 1):
            ok = cap.grab()
            assert ok, (self.name, n)
            if n not in ids:
                continue
            ok, b = cap.retrieve()
            assert ok
            frames[n] = load_frame(k, b[:, :, ::-1])
        cap.release()
        return frames

    def rgb(self, shot):
        return {k: self.frames(k, [r["frame"]])[r["frame"]] for k, r in shot["shots"].items()}

    def plan(self, j=0):
        edge = read(self.run / "001.plan")[0]["edges"][j]
        return edge


def summary():
    d = {}
    for id in GAMES:
        game = Game(id)
        views = game.recorded
        times = views["wrist"][:, 0] - game.time0
        span = np.array([np.ptp([game.nearest(t, k)["t"] for k in C]) for t in times])
        d[id] = dict(
            path=game.name,
            recorded={k: len(v) for k, v in views.items()},
            snapshot_s=game.snap,
            positions=[v.name for v in game.position],
            t0=game.time0,
            t0_bounds=game.bounds,
            p50_p95_max_ms=np.percentile(span * 1000, [50, 95, 100]).tolist(),
            halfwidth_ms=(game.bounds[1] - game.bounds[0]) * 500,
        )
        print(
            id,
            "bound ms",
            round(d[id]["halfwidth_ms"], 4),
            "snapshots",
            len(game.snap),
            len(game.position),
            "4x span",
            np.round(d[id]["p50_p95_max_ms"], 2),
        )
    write(REF / "timebase.json", d)


if __name__ == "__main__":
    summary()
