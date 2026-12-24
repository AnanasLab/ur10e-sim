from tools.folded import *

orig = np.fromfile(SRC / "verification/review/orig.bin", np.uint8).reshape(246, 48, 64, 3)
sha = read(ROOT / "tools/original-246.sha.json")
report = read(D / "frames.json")
errors = []
for i, x in enumerate(report["rows"]):
    name = f"real_{i:04d}.png"
    a = photo(i)
    cup = cv.resize(a, (64, 48), interpolation=cv.INTER_AREA)
    e = cv.absdiff(cup, orig[i])
    x["fingerprint_mae"] = float(e.mean())
    errors.append(e.mean())
    ref = SRC / "verification/frame-check" / name
    if ref.is_file():
        digest = hashlib.sha256(ref.read_bytes()).hexdigest()
        assert digest == sha[name]
        r = img(ref)
        e = cv.absdiff(a, r)
        x["original_check"] = dict(
            sha=digest,
            local=rows[i]["image"],
            server=str(ref),
            mean=float(e.mean()),
            max=int(e.max()),
            quantiles=np.percentile(e, [50, 90, 99, 99.9]).tolist(),
            signed=[float(t) for t in (a.astype(float) - r).mean((0, 1))],
        )
        print(i, x["original_check"])
write(D / "verified.json", report)
print("fingerprint", np.percentile(errors, [0, 50, 95, 100]))
print("worst", np.argsort(errors)[-9:])
