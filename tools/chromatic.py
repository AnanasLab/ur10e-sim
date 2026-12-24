"""Choose additional colour regularisation on the same reserved blocks, independently of held-out games."""

from tools.optical_variants import *
from functools import lru_cache

HOME = F / "chromatic"


@lru_cache(None)
def sample_area(k, led):
    ref = real(k, ON if led else OFF)
    m, mask, d, pools, q = labels(k, led)
    groups = [[0], [5], [6, 11], [2, 3], [7, 8, 9], [4]]
    inside = []
    rng = np.random.default_rng(C.index(k) * 7 + led + 19)
    for ids in groups:
        valid = cv.erode(np.isin(m, ids).astype("u1"), np.ones((6, 6), "u1")).astype(bool) & mask
        u = np.flatnonzero(valid)
        if len(u) < 100:
            continue
        pos = np.unravel_index(rng.choice(u, min(len(u), 3600), replace=False), valid.shape)
        a = ref[pos]
        inside.append((pos, a, lab(a), np.ptp(a.astype("f"), axis=1)))
    return inside


def check(k, led, x):
    details = []
    for pos, a, b, chroma in sample_area(k, led):
        y = x[pos]
        c = lab(y)
        delta = c - b
        de = float(np.mean(np.linalg.norm(delta, axis=1)))
        hue = float(np.mean(np.linalg.norm(delta[:, 1:], axis=1)))
        color = float(np.linalg.norm(np.median(c[:, 1:], axis=0) - np.median(b[:, 1:], axis=0)))
        contrast = abs(float(np.std(c[:, 0])) - float(np.std(b[:, 0])))
        ov = float(np.mean(np.all(y > 250, 1)))
        details.append([de, hue, color, contrast, ov])
    return dict(zip(("de", "chroma", "wb", "contrast", "white"), np.mean(details, axis=0)))


def find(mode, led):
    stem = mode + ("-on" if led else "-off")
    dst = HOME / stem
    dst.mkdir(parents=True, exist_ok=True)
    stats = {}
    profile = read(ART / "optics" / (stem + ".json"))
    for k in C:
        raw = img(F / "set7" / stem / (k + "-raw.png"))
        original = convert(mode, led, k)(raw, None)
        target = real(k, ON if led else OFF)
        indata = xy(k, raw, led)

        def val(frame):
            m = evaluate(k, led, frame, target)
            m.update(check(k, led, frame))
            m["quality"] = (
                m["objective"]
                + 0.30 * m["de"]
                + 0.42 * m["chroma"]
                + 0.10 * m["contrast"]
                + 0.125 * m["wb"]
            )
            return m

        a = val(original)
        best = a["quality"]
        name = "baseline"
        scores = {"baseline": a}
        y = original
        for j, (wc, cp, bg, neutral) in enumerate(
            product([0.99, 1.42], [76.0, 160.0], [0.31, 1.0], [0.85, 2.0, 4.0, 8.0])
        ):
            p = response(k, *indata, wc, cp, bg, 460.0, neutral)
            key = f"c{j:02d}"
            x = Response(warp(k), p)(raw)
            d = scores[key] = val(x)
            d["settings"] = dict(cell=wc, cp=cp, room=bg, neutral=neutral)
            if (
                d["quality"] + 0.08 < best
                and d["all"] <= a["all"] + 0.25
                and d["cell"] <= a["cell"] + 0.78
                and d["objective"] <= a["objective"] + 0.12
                and d["wall"] <= a["wall"] + 0.48
                and d["apparatus"] <= a["apparatus"] + 0.19
                and d["fg"] <= a["fg"] + 0.68
                and d["clip"] <= max(0.012, a["clip"] + 0.003)
            ):
                name = key
                best = d["quality"]
                profile[k] = p
                y = x
        vals = ["quality", "all", "apparatus", "de", "chroma", "contrast", "other"]
        print(stem, k, name, "delta", np.round([scores[name][i] - a[i] for i in vals], 3), flush=True)
        stats[k] = dict(winner=name, scores=scores)
        put(dst / (k + ".png"), y)
        if k in ("left", "right"):
            montage([target, original, y], ["source", "before", name], dst / (k + ".jpg"), 3, 370, 493)
    write(dst / "scores.json", plain(stats))
    write(dst / "chosen.json", profile)
    return profile


def main():
    save = "--save" in sys.argv
    for m in sys.argv[1:]:
        if m.startswith("--"):
            continue
        for led in (False, True):
            stem = m + ("-on" if led else "-off")
            p = find(m, led)
            if save:
                import shutil

                before = HOME / stem / "prior.json"
                loc = ART / "optics" / (stem + ".json")
                if not before.exists():
                    shutil.copyfile(loc, before)
                write(loc, p)
                shutil.copyfile(loc, F / "optics" / stem / "chosen.json")
                for k in C:
                    shutil.copyfile(HOME / stem / (k + ".png"), F / "optics" / stem / (k + ".png"))


if __name__ == "__main__":
    main()
