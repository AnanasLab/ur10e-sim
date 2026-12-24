"""Select the pad contact response vs a moving plane, validate on other speeds and clearances.
The analytic reference is unilateral and frictionless in the normal direction. No test rollout is used to set kinematics."""

from sorbonne import *
from sorbonne.model import *
import sys


def simulate(env, rate, initial, clearance, which=0, radius=0.005, params=None):
    k, other = ["left_inner_finger_pad", "right_inner_finger_pad"][:: (-1 if which else 1)]
    count = 15
    f = last(fk(Q0, initial))
    A = f[k]
    B = f[other]
    axis = B[:3, 3] - A[:3, 3]
    axis /= np.linalg.norm(axis)
    pos = A[:3, 3] + axis * (0.00375 + radius + clearance)
    spec = dict(
        name="probe",
        kind="sphere",
        size=radius,
        mass=0.003,
        velocity=np.r_[np.zeros(3), [0.25, -0.4, 0.15]],
        pos=pos,
    )
    o, i = env.reset(options=dict(pre=initial, objects=[spec]))
    if params is not None:
        m = env.backend.m
        for g in ["left_inner_finger_pad", "right_inner_finger_pad"]:
            id = m.geom("arm_" + g).id
            m.geom_solref[id] = params[:2]
            m.geom_margin[id] = params[2]
    true = []
    obs = []
    events = []
    for j in range(1, count + 1):
        o, r, t, l, i = env.step(dict(pre=initial + rate * j))
        a = i["objects"]["probe"]
        cs = [c for c in i["contacts"] if "probe" in (c["a"], c["b"])]
        dp = a["pose"][:3, 3] - pos
        dz = np.array([0, 0, -9.81 * j * (j + 1) / (2 * 240**2)])
        true.append(max(0.0, float((i["links"][k][:3, 3] - A[:3, 3] - dz) @ axis - clearance)) * 1000)
        obs.append(float((dp - dz) @ axis) * 1000)
        if cs:
            events.append(j)
    err = np.subtract(obs, true)
    return dict(
        observed=obs,
        analytical=true,
        first=events[0] if events else None,
        rmse=float(np.sqrt((err**2).mean())),
        max_under=float(-err.min()),
        max_over=float(err.max()),
        final=float(err[-1]),
    )


training = [(3, 120, 0.0015), (2, 120, 0.0015), (1, 120, 0.0015)]
held = [
    (1, 90, 0.00055, 1),
    (2, 100, 0.0011, 1),
    (2.8, 130, 0.002, 0, 0.006),
    (1.6, 155, 0.0016, 1),
    (3.1, 70, 0.0004),
    (1.75, 35, 0.0017, 1),
    (2.35, 47, 0.0023),
    (2, 80, 0.0008, 1, 0.003),
]


def fit():
    with Env(Config(engine="mujoco", hz=240)) as env:
        records = {}
        for par in itertools.product(
            [0.0085, 0.0095, 0.011], [1.0, 1.5, 2.0, 4.0, 8.0], [0.0, 0.00015, 0.0003, 0.0005]
        ):
            r = [simulate(env, *args, params=par) for args in training]
            loss = float(
                np.mean(
                    [x["rmse"] + 0.5 * max(x["max_under"], 0) + 0.25 * max(x["max_over"], 0) for x in r]
                )
            )
            records[str(par)] = dict(loss=loss, parameters=par, data=r)
        win = min(records.values(), key=lambda x: x["loss"])
        print("best", win["loss"], win["parameters"], "default", next(iter(records.values()))["loss"])
        write(RESULT / "contact-grid.json", dict(train=training, winner=win, options=records))


def validate():
    par = read(RESULT / "contact-grid.json")["winner"]["parameters"]
    a = {}
    for e in ("mujoco", "isaac"):
        with Env(Config(engine=e, hz=240)) as env:
            for tag, p in (
                [
                    ("default", [0.0085, 1.0, 0.0]),
                    ("lowest_single_contact_loss", par),
                    ("production", None),
                ]
                if e == "mujoco"
                else [("physx", None)]
            ):
                r = [simulate(env, *s, params=p) for s in held]
                a[tag] = r
                print(
                    tag,
                    [
                        (k, np.round(np.mean([x[k] for x in r]), 4), np.round(max(x[k] for x in r), 4))
                        for k in ("rmse", "max_under", "max_over")
                    ],
                )
    write(RESULT / "contact-held.json", dict(cases=held, **a))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        fit()
    validate()
