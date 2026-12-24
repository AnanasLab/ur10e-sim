"""Compact visual comparisons. Original pixels remain in results/ and source/."""

from sorbonne.model import *
import sys, cv2 as cv

d = RESULT / "preview"
dirs = sys.argv[1:] or [f.name for f in d.iterdir() if f.is_dir()]
for k in CAMERAS:

    def scale(p):
        a = cv.imread(str(p))
        if a is None:
            return
        return cv.resize(a, (480, round(480 * a.shape[0] / a.shape[1])), interpolation=cv.INTER_AREA)

    tiles = []
    for p, label in [(ATLAS / f"outputs/Four/{k}-real.png", "Four")] + [
        (d / tag / f"{k}-0.png", tag) for tag in dirs
    ]:
        a = scale(p)
        if a is not None:
            cv.putText(a, label, (4, 18), 0, 0.51, (5, 5, 5), 3, cv.LINE_AA)
            cv.putText(a, label, (4, 18), 0, 0.51, (240, 240, 240), 1, cv.LINE_AA)
            tiles.append(a)
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    cv.imwrite(
        str(d / (k + ".jpg")),
        np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]),
        [1, 93],
    )
