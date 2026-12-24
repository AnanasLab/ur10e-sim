"""Join recorded observations, timestamps and per-file hashes. No elapsed time inferred from file names."""

from sorbonne.paths import *
from collections import Counter
import csv, re, numpy as np

root = ROOT / "review"
items = read(root / "inventory.json")
native = read(ROOT / "tools/native.json")
supplement = read(ROOT / "tools/supplement.json")
aux = read(ROOT / "tools/multicam.json") if (ROOT / "tools/multicam.json").is_file() else {}
points = read(root / "support.json")
page = {}
for r in csv.DictReader(open(root / "proxy.csv")):
    i = int(r["source_id"])
    page.setdefault(i, []).append((float(r["time"]), float(r["pts"])))
idx = {r["path"]: r["id"] for r in items}
records = [
    (r["host"], r["path"])
    for r in csv.DictReader(open(ATLAS / "outputs/SceneAtlas/videos.csv", encoding="utf-8-sig"))
]
assert records == [(x["host"], x["path"]) for x in items[:154]]
assert all(items[i]["path"] == a["p"] for i, a in enumerate(native))
labels = [
    "right (cam0, перевёрнута)",
    "left (cam1, перевёрнута)",
    "wrist (cam2)",
    "shoulder_down (cam3)",
    "shoulder_other (cam4)",
]


def camera(name):
    return {
        "left": "right (файл left)",
        "right": "left (файл right)",
        "shoulder": "shoulder_down",
        "side": "right / side",
    }.get(name, name)


by_session = {}
for l in (58, 66, 74, 82, 90, 98, 106, 114, 122, 130, 135):
    nm = Path(items[l]["path"]).parent.name
    s = points[nm]
    hi = s["left"]["percentiles"][2][0]
    lo = s["right"]["percentiles"][2][0]
    on = l in (106, 114, 122, 130)
    vote = "on" if on else "off"
    ch = (
        "Светящиеся стойки, ломаная полоса на акриле и световые дорожки вдоль краёв."
        if on
        else "Стойки тусклые, нет ломаной полосы. Отдельно видны пятна потолочных панелей."
    )
    if l == 135:
        ch += " Светлый предмет над стендом виден в нескольких ракурсах, пересекает один участок измерения."
    for i in range(l, l + 5):
        by_session[i] = (
            vote,
            "high",
            f"{ch} Стороны #{l}, #{l + 1}, запястье #{l + 4}. Медианы сигнала на стойках {hi:.0f} и {lo:.0f} из 255.",
        )
for a, b in [(36, 84), (37, 86), (38, 92), (39, 94)]:
    by_session[a] = by_session[b]


def video(i, p, d):
    k = camera(p.stem)
    kind = "real"
    if p.name == "IMG_1277.mp4":
        return (
            "phone",
            kind,
            "unknown",
            "none",
            "Часы вне стенда на деревянном столе. Состояние LED стенда ненаблюдаемо. 0–21 с обход, 22–26 с корпус и кнопка, 27 с переключение, 31–35 с автор объясняет, что идёт время поднятой стороны. ЖК и три кнопки видны в 40,33 с.",
        )
    if p.name == "IMG_1279.mp4":
        return (
            "phone",
            kind,
            "off",
            "medium",
            "Фигуры на акриле без доски. Вид с торца 0 и 48–61 с. Подвижные прямоугольные отражения и царапины на 11,11 и 66–76,6 с, характерных непрерывных ярких полос нет. Из-за крупного плана стойки видны частично, голос не подтверждает режим. Вне подгонки.",
        )
    if i < 5 or i == 54:
        return (
            labels[i if i < 5 else 3],
            kind,
            "unknown",
            "low",
            "Короткий тест камер, прямоугольные пятна света, нет достаточного участка стойки с устойчивой экспозицией.",
        )
    if i in by_session:
        return k, kind, *by_session[i]
    if i in (47, 48):
        return (
            (
                "phone",
                kind,
                "off",
                "high",
                "IMG_1271. Подтверждение автора в START. Несветящиеся полосы, виден профиль металла. Материалы в звуке 0–26 и 28–45 с, болты 49–72 и 121–140 с, трапеция 97–118 с.",
            )
            if i == 47
            else (
                "phone",
                kind,
                "on",
                "high",
                "IMG_1272. Лента и повторные отражения видны на 3.125, 9.375, 15.625, 18.75, 21.875, 27.125 с. Голос 11–18 с о направлениях и около 30 с о заглушках.",
            )
        )
    if 44 <= i <= 46:
        return (
            "wrist",
            kind,
            "on",
            "high",
            "Непрерывная отражённая ломаная из трёх полос, сохраняется после стабилизации экспозиции и при движении губок.",
        )
    if 26 <= i <= 34 or i >= 160:
        return (
            "render / composite",
            "simulation",
            "n/a",
            "n/a",
            "Сгенерированные игровые виды, графика и титры. Не источник измерения освещения.",
        )
    if 12 <= i <= 25:
        if i == 23:
            return (
                "shoulder_down",
                "edit-real",
                "off",
                "medium",
                "Ускоренное плечо из #8. Нет двух светящихся стоек. Видны прямоугольные блики и тени.",
            )
        return (
            "shoulder_down + render",
            "edit-mixed",
            "off",
            "medium",
            "Реальная часть из серии #8 с метками, сравнение с рендером. LED относится только к записи. Кромки и пустой виртуальный стенд в части вариантов.",
        )
    if i in (35, 40, 41, 42, 43, 154, 155):
        return (
            ("shoulder_down + side" if i == 35 else k),
            "edit-real" if i == 35 else kind,
            "off",
            "medium",
            "Два ракурса и соседние фотографии #698–719 и #775–800. Нет яркой полосы на стойках, есть прямоугольный блик и тени. В начале меняются экспозиция и цвет.",
        )
    if i in (5, 6, 7, 8, 9, 10, 11, 140, 141, 146, 147, 148, 149, 150, 151, 152, 153):
        view = {5: "shoulder_down", 6: "side", 7: "shoulder_down + side"}.get(i, k)
        status = "partial-real" if i in (152, 153) else "edit-real" if i <= 7 else kind
        if i in (140, 141, 146, 147, 148, 149):
            companion = i if i % 2 else i + 1
            q = next(x for x in read(root / "ambiguous-signals.json") if x["id"] == companion)
            signal = q["median"][0]
            return (
                view,
                status,
                "off",
                "medium",
                f"Короткая пара #{companion - 1}/#{companion}. Стойка видна на правой камере в 0.000, 0.571 и 1.000 с. Медиана по второй половине {signal:.1f} из 255 при 252.3 на #106. Полосы нет. Оценка вне подгонки из-за автоэкспозиции.",
            )
        return (
            view,
            status,
            "off",
            "medium",
            "Сложенная доска, метки, отражение потолочных прямоугольников, без яркого контура из трёх полос и свечения стоек на боковом плане. Начальный оттенок меняется с автоэкспозицией.",
        )
    if not d.get("n"):
        return (
            k,
            kind,
            "unknown",
            "none",
            "Нет кадров, контейнер без видеосэмплов. ffprobe показывает нулевую длительность.",
        )
    raise ValueError((i, p))


stills_index = read(ROOT / "tools/other-stills.json")
other_check = root / "photos" / "conventions.json"
view_tests = (
    {q["sha"]: q["tests"][0] for q in read(other_check).values()} if other_check.is_file() else {}
)


def photo(i, p):
    k = p.stem
    kind = "photo"
    if str(p) in stills_index:
        view, kind, led, conf, note = stills_index[str(p)]
        x = view_tests.get(items[i]["sha"])
        if x:
            view = x["view"]
            note += (
                f" Соответствие Four {view}, поворот на 180° {int(x['rotated'])}, MAE {x['mean']:.3f}."
            )
        return view, kind, led, conf, note
    if p.name == "clock.jpg" and "variable/v2" in str(p):
        return (
            "phone + render",
            "edit-mixed",
            "unknown",
            "none",
            "Сравнение часов с кадрами IMG_1277. Фотографии и рендер вне стенда, его освещение не видно.",
        )
    if i in (720, 742, 751, 765, 846, 842):
        return (
            "-",
            "metadata"
            if i == 846
            else "plot"
            if i == 720
            else "mask"
            if i in (742, 751, 765)
            else "texture",
            "n/a",
            "n/a",
            "Служебный файл, график, маска или текстура. Не фотография стенда.",
        )
    if i < 523:
        return (
            k.split("-")[0],
            kind,
            "off",
            "high",
            "Four. Тусклые стойки и отсутствие ломаной полосы, согласуется с #90–94.",
        )
    if i < 687:
        on = i >= 623
        view = ["wrist", "shoulder_down"][int(k[-1])]
        other = i + 1 if k[-1] == "0" else i - 1
        return (
            view,
            kind,
            "on" if on else "off",
            "high" if on or i >= 591 else "medium",
            (
                (
                    "Видны яркие стойки и ломаный блик."
                    if on
                    else "Обычный широкий блик, без узких дорожек. Стойки не светятся."
                )
                + f" Парный кадр #{other} с тем же идентификатором времени. Различия баланса белого и заслонения рукой учтены."
            ),
        )
    if i < 690:
        return (
            "wrist / detail",
            "crop",
            "unknown",
            "low",
            "Кроп коня из партии с LED on. В самом фрагменте нет прямого признака, исключён из калибровки.",
        )
    if i < 698:
        return (
            ["wrist", "shoulder_down", labels[0], labels[1]][int(k[-1])],
            kind,
            "off",
            "high",
            "Парные снимки 4 камер. Поднятый белый предмет и отдельное прямоугольное отражение, без светящихся стоек и их дорожек.",
        )
    if i < 720:
        return (
            labels[int(k[-1])],
            kind,
            "off",
            "medium",
            "Серия до, во время и после хода. Сопоставлены стойки и запястье, прямоугольник есть, отражённой ломаной нет.",
        )
    if i == 721:
        return (
            "wrist + clock",
            "edit-real",
            "off",
            "medium",
            "Компоновка кадров до и после хода из #698–719.",
        )
    if i in (
        722,
        723,
        724,
        725,
        726,
        727,
        729,
        730,
        732,
        733,
        735,
        736,
        737,
        738,
        739,
        740,
        741,
        743,
        747,
        749,
        750,
        756,
        757,
        762,
        778,
        785,
    ):
        return (
            (
                "shoulder_down"
                if i in (723, 725, 727, 732, 733, 750, 757)
                else "multiple"
                if i in (729, 730, 735, 762)
                else "wrist"
            ),
            "crop / montage",
            "unknown",
            "low",
            "Фрагмент, диагностика или крупный план. Полоса вне кадра или закрыта. В соседних полных видах LED off.",
        )
    if i < 749:
        return (
            camera({"v": "wrist"}.get(k, k)),
            kind,
            "off",
            "high",
            "Извлечение из #82–86 или #90–94. Свет рассеян, прямое наблюдение стоек на парных видах.",
        )
    if i < 842:
        j = re.search(r"(\d)$", k)
        if i in (752, 753, 754, 755, 759, 760, 763, 764, 766, 767, 768, 769):
            view = ["wrist", "shoulder_down"][int(k[-1])]
        else:
            view = labels[int(j[1])] if j else camera(k)
        if i in (783, 796):
            return (
                view,
                kind,
                "unknown",
                "low",
                "Видна часть поля, освещение по одному этому ракурсу неоднозначно.",
            )
        return (
            view,
            "edit-real" if i == 761 else kind,
            "off",
            "medium",
            "Соседние виды live и две попытки #40–43. Потолочные прямоугольники без ломаной полосы. Учтена начальная смена экспозиции.",
        )
    if "cam" in k:
        v = labels[int(k[-1])]
        if int(k[-1]) == 0:
            return (
                v,
                kind,
                "unknown",
                "low",
                "Стартовый кадр, тёплый сдвиг цвета и пересвет. Стойки не различимы уверенно.",
            )
        return (
            v,
            kind,
            "off",
            "medium",
            "Общий вид сложенной доски с метками. Нет дорожек от стоек на акриле, видны прямоугольники от потолка.",
        )
    return (
        "wrist",
        kind,
        "off"
        if i
        in (
            849,
            851,
            852,
            853,
            854,
            855,
            856,
            858,
            860,
            861,
            863,
            865,
            866,
            867,
            868,
            869,
            870,
            871,
            872,
            873,
            874,
            875,
            876,
            877,
            878,
            879,
        )
        else "unknown",
        "medium"
        if i
        in (
            849,
            851,
            852,
            853,
            854,
            855,
            856,
            858,
            860,
            861,
            863,
            865,
            866,
            867,
            868,
            869,
            870,
            871,
            872,
            873,
            874,
            875,
            876,
            877,
            878,
            879,
        )
        else "low",
        "Частичный вид с метками, #8–11 или родственные пробы. Видимые прямоугольные блики согласуются с LED off. При малом поле или закрытом акриле состояние оставлено неопределённым.",
    )


out = []
for r in items:
    i = r["id"]
    p = Path(r["path"])
    j = r["duplicate"] if r["duplicate"] is not None else i
    sub = root / f"{j:04d}"
    d = read(sub / "result.json")
    anchor = Path(items[j]["path"])
    if j in [152, 153]:
        sub = root / "salvage" / f"{j:04d}"
        d = read(sub / "result.json")
    isvideo = r["media"] == "video"
    k, kind, led, confidence, notes = video(j, anchor, d) if isvideo else photo(j, anchor)
    if i in range(55, 140):
        k = camera(p.stem)
    if not d["ok"] and j == 846:
        status = "AppleDouble"
    elif j in (152, 153):
        status = "no moov, recovered 264 complete VOPs, last partial omitted, relative t~n/7"
    else:
        status = "ok" if d["ok"] else "zero frames"
    native_times = ""
    sound = ""
    npix = d.get("n", 0)
    coverage = "image" if not isvideo and npix else "none"
    glance = ""
    if isvideo and npix:
        coverage = f"{d['pts_start']:.6f}..{d['pts_last']:.6f}"
        glance = " ".join("%.3f" % v for v in d["ts"])
        if j < 49:
            v = native[j]
            native_times = " ".join(f"{x:.3f}" for x in v.get("sampled_pts", []))
            if v.get("audio_windows"):
                native_times = "phone, native windows per audio ranges + decoded full stream"
                sound = " ".join(f"{a:.3f}..{b:.3f}" for a, b in v["audio_windows"])
            if not native_times:
                native_times = "metadata only, two native decode attempts failed"
        if p.name in supplement:
            v = supplement[p.name]
            native_times = " ".join(f"{x:.3f}" for x in v["sampled_pts"])
            sound = " ".join(f"{a:.3f}..{b:.3f}" for a, b in v["audio_windows"])
        if i in page or j in page:
            rows = page[i if i in page else j]
            hits = [t for t in aux.get("pts", []) if rows[0][0] <= t < rows[-1][0] + 0.125]
            nt = " ".join("%.3f" % min(rows, key=lambda a: abs(t - a[0]))[1] for t in hits)
            if nt:
                native_times += " via proxy " + nt
    if i != j:
        notes = f"SHA-256 = #{j}. " + notes
    out.append(
        dict(
            id=i,
            atlas=i < 154,
            host=r["host"],
            path=r["path"],
            server=r["server"],
            sha256=r["sha"],
            same_sha_id=r["duplicate"],
            camera=k,
            type=kind,
            medium=r["media"],
            status=status,
            frames=npix,
            expected=d.get("expected", ""),
            coverage_pts=coverage,
            end_s=d.get("end", ""),
            fps=d.get("fps", ""),
            audio=d.get("audio_streams", ""),
            native_audio_s=sound,
            native_pts_s=native_times,
            LED=led,
            confidence=confidence,
            check_pts_s=glance,
            evidence=notes,
            review_dir=str(sub.relative_to(ROOT)),
            interval="whole available range" if isvideo and npix else "single" if npix else "none",
        )
    )
from tools.other_photos import merge_census

merge_census(out, root)
with open(root / "ledger.csv", "w", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=out[0].keys())
    w.writeheader()
    w.writerows(out)
stats = {}
for name, rows in [
    ("atlas", out[:154]),
    ("other", out[154:160]),
    ("generated", out[160:519]),
    ("stills", out[519:907]),
    ("supplement", out[907:910]),
    ("additional_views", out[910 : len(items)]),
    ("archive_photos", out[len(items) :]),
]:
    unique = [x for x in rows if x["same_sha_id"] is None]
    counts = lambda key: dict(Counter(x[key] for x in rows))
    stats[name] = dict(
        rows=len(rows),
        unique=len(unique),
        LED=counts("LED"),
        types=counts("type"),
        status=counts("status"),
        frames=sum(x["frames"] for x in rows),
        unique_frames=sum(x["frames"] for x in unique),
        duration_s=sum(float(x["end_s"] or 0) for x in unique),
    )
print(stats)
write(root / "coverage.json", stats)
assert all(x["frames"] > 0 or x["status"] in ["zero frames", "AppleDouble"] for x in out)
