"""Read-only salvage for interrupted MPEG-4 part 2 files, no edits to originals."""

from tools.decode import *
import subprocess as sp

base = out / "salvage"
base.mkdir(exist_ok=True)
inventory = read(out / "inventory.json")
for i, source in ((152, 140), (153, 141)):
    row = inventory[i]
    f = Path(row["server"])
    raw = f.read_bytes()
    assert raw[40:44] == b"mdat"
    with av.open(inventory[source]["server"]) as c:
        s = c.streams.video[0]
        data = s.codec_context.extradata
        fps = s.average_rate
    assert raw[44:52] == open(inventory[source]["server"], "rb").read(52)[44:]
    marks = [m.start() for m in __import__("re").finditer(b"\x00\x00\x01\xb6", raw)]
    # Only complete VOPs, bounded by the next picture header.
    es = base / f"{i}.m4v"
    mp4 = es.with_suffix(".mp4")
    marks = [x - 7 if raw[x - 7 : x - 3] == b"\x00\x00\x01\xb3" else x for x in marks]
    assert marks[0] == 44
    es.write_bytes(data + raw[44 : marks[-1]])
    with av.open(inventory[source]["server"]) as donor, av.open(str(mp4), "w") as dest:
        stream = dest.add_stream_from_template(donor.streams.video[0])
        from fractions import Fraction

        for n, (x, y) in enumerate(zip(marks, marks[1:])):
            packet = av.Packet(raw[x:y])
            packet.stream = stream
            packet.time_base = Fraction(1, 7)
            packet.pts = packet.dts = n
            packet.duration = 1
            packet.is_keyframe = raw[x + 3] == 179
            dest.mux(packet)
    sp.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-err_detect",
            "explode",
            "-i",
            str(mp4),
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    old = out / f"{i:04d}"
    new = base / f"{i:04d}"
    import tools.decode as auditmod

    auditmod.out = base
    auditmod.audit(dict(row, server=str(mp4), sha=sha(mp4)))
    res = read(new / "result.json")
    print(i, len(marks), res.get("n"), res.get("end"))
    assert res["n"] == len(marks) - 1 and res["ok"]
    meta = dict(
        original=row,
        derivative=str(mp4),
        header_reference=inventory[source]["server"],
        fps_assumed=float(fps),
        vop_count=len(marks),
        dropped_last_bytes=len(raw) - marks[-1],
        status="no original PTS or moov, VOP order intact, last VOP discarded as incomplete",
        recovered=res,
    )
    write(new / "recovery.json", meta)
