from sorbonne import *
import argparse


class Drop(Task):
    def reset(self, rng, options):
        self.count = 0
        options.setdefault("objects", [block(xyz=at_table(0.22, rng.uniform(-0.08, 0.08), 0.18))])
        return options

    def transition(self, obs, info):
        self.count += 1
        supported = any({"working_surface", "block"} == {c["a"], c["b"]} for c in info["contacts"])
        done = supported and self.count >= 10
        return float(done), done, self.count >= 60 and not done, {"supported": supported}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["isaac", "mujoco"])
    p.add_argument("--quality", default="off")
    args = p.parse_args()
    with Env(Config(engine=args.engine, quality=args.quality), task=Drop()) as env:
        obs, info = env.reset(seed=17)
        print("t=0", obs.get("q"), obs.get("gap_m"), {k: v.shape for k, v in obs["rgb"].items()})
        for i in range(60):
            obs, r, done, limit, info = env.step()
            print(
                obs["tick"],
                round(obs["time_s"], 5),
                info["objects"]["block"]["pose"][:3, 3].round(6),
                len(info["contacts"]),
                r,
            )
            if done or limit:
                break
        assert done and r == 1
