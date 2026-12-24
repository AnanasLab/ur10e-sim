"""Paired CPU-thread controls in the worker's own session. No persistent Kit settings."""

from tests.benchmark import *
import hashlib

D = RESULT / "speed" / "kit-threads"


def single(limit):
    name = f"physics-{limit}"
    if limit:
        os.environ["SORBONNE_KIT_PHYSICS_THREADS"] = str(limit)
    else:
        os.environ.pop("SORBONNE_KIT_PHYSICS_THREADS", None)
    init, actions = target()
    traj = []
    costs = []
    samples = {}
    start = now()
    reverse = [dict(q=r["q"], pre=r["pre"]) for r in actions[-2::-1]] + [
        dict(q=init["q"], pre=init["pre"])
    ]
    commands = actions + reverse
    with Env(Config(engine="isaac", quality="off", chess=True, led=True, seed=1209)) as env:
        env.reset(options=init)
        ready = (now() - start) / 1e9
        for j in range(12):
            times = []
            for cmd in commands:
                start = now()
                _, _, _, _, info = env.step(cmd)
                dt = (now() - start) * 1.0e-6
                times.append(dt)
                traj.append(
                    np.r_[
                        state(info).ravel(),
                        len(info["contacts"]),
                        sum(t["normal_N"] for t in info["contacts"]),
                    ]
                )
            if j:
                costs.extend(times)
        samples["moving"] = dist(costs)
        samples["uninterrupted_15"] = dist(np.array(costs).reshape(-1, 15).sum(1))
        times = []
        for i in range(75):
            start = now()
            _, _, _, _, info = env.step()
            times.append((now() - start) * 1.0e-6)
            traj.append(
                np.r_[
                    state(info).ravel(),
                    len(info["contacts"]),
                    sum(t["normal_N"] for t in info["contacts"]),
                ]
            )
        samples["held"] = dist(times[15:])
    D.mkdir(parents=True, exist_ok=True)
    reference = D / "baseline.npy"
    x = np.array(traj)
    if not reference.exists():
        assert limit == 0
        np.save(reference, x)
    e = np.abs(x - np.load(reference))
    trial = dict(
        limit=limit,
        startup=ready,
        samples=samples,
        difference=dict(states=e[:, :-2].max(), contact_count=e[:, -2].max(), force=e[:, -1].max()),
        sha256=hashlib.sha256(x.tobytes()).hexdigest(),
    )
    write(D / (name + ".json"), plain(trial))
    print(
        name,
        round(ready, 2),
        np.round([samples["moving"][k] for k in ("p50", "p95", "max")] + [samples["held"]["p50"]], 2),
        trial["difference"],
        flush=True,
    )


if __name__ == "__main__":
    single(int(sys.argv[1]))
