"""Install the selected renderer profiles, keeping measurements and controls separate."""

from sorbonne.paths import *
import sys

F = RESULT / "fit"


def set_gl():
    profiles = {}
    for mode in ("studio", "sh3", "fast", "room"):
        profiles[mode] = read(F / "residual" / mode / "ranked.json")[0]["profile"]
    studio = read(F / "ceiling/chosen.json")
    studio["roomProfile"] = profiles.pop("studio")
    write(ART / "light-studio.json", studio)
    p = read(ART / "light-raster.json")
    p["roomProfiles"] = dict(profiles, soft=profiles["fast"], draft=profiles["fast"])
    write(ART / "light-raster.json", p)


def set_mj():
    write(ART / "light-mj.json", read(F / "mj-deck/chosen.json"))


def set_rtx():
    p = read(ART / "light.json")
    for key in ("rtx-live", "rtx-now"):
        trials = read(F / "rtx-room" / key / "joint.json")
        best = trials[0]["p"]
        p.setdefault("backgrounds", {})[key] = best
        if key == "rtx-now":
            p["backgrounds"]["rtx-room"] = next(
                a["p"] for a in trials if a["p"]["field"] is None and a["p"].get("walls")
            )
    write(ART / "light.json", p)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("gl", "mj", "rtx"):
        {"gl": set_gl, "mj": set_mj, "rtx": set_rtx}[name]()
