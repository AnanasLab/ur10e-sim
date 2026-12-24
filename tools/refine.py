"""Install the selected calibration. Only needed to reproduce the fit."""

from tools.shield_fields import *
import shutil


def install(root):
    root = Path(root)
    result = read(root / "aperture4" / "results.json")
    top = result[0]
    print("Independent RTX ranking", [(r["name"], round(r["loss"], 4)) for r in result])
    p = top["p"]
    if "shadow_field" in p:
        p["shield"] = build(**p["shadow_field"], tag="brackets")
        write(ART / "shields" / "geometry.json", plain(supports()))
    write(ART / "light.json", p)
    q = read(ART / "light-mj.json")
    doc = read(root / "relight-inward" / "selected.json")
    selected = doc["selected"]
    print("MJ", selected["mode"], selected["trial"], selected["value"])
    q.update(selected["p"])
    write(ART / "light-mj.json", q)
    path = root / "capture" / doc["tag"]
    if selected["mode"] != "prior":
        dest = ART / "surround"
        for f in [
            *(path.glob("view_*.png")),
            path / "proxy.pkl",
            path / "display.json",
            path / "mesh.json",
        ]:
            shutil.copyfile(f, dest / f.name)
        summary = dest / "counts.json"
        if summary.exists():
            c = read(summary)
            c["refined"] = read(path / "mesh.json")
            c["refined_triangles"] = sum(c["refined"].values())
            write(summary, c)
    write(
        ART / "refinement.json",
        dict(
            kit=top["name"],
            kit_objective=top["loss"],
            classic=selected["mode"],
            classic_objective=selected["value"],
            display=doc["tag"],
        ),
    )


if __name__ == "__main__":
    install(sys.argv[1] if len(sys.argv) > 1 else DEST)
