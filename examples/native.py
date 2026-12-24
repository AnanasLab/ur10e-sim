"""Load exported assets without building the Env stage, run either solver, optionally acquire native raw RGB."""

from sorbonne import Config
from sorbonne.paths import ROOT, RESULT, write
from sorbonne.portable import run_mj
from pathlib import Path
import sys, argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["isaac", "mujoco"])
    parser.add_argument("scene", nargs="*", default=["drop"])
    parser.add_argument("--root", type=Path, default=ROOT / "scenes")
    parser.add_argument("--out", type=Path, default=RESULT / "exports")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--no-png", action="store_true")
    a = parser.parse_args()
    client = None
    if a.engine == "isaac":
        from sorbonne.kit import Kit

        client = Kit(Config(engine=a.engine), render=True)
    try:
        for name in a.scene:
            assert name in ("empty", "stand", "drop", "chess", "chess_led")
            input = a.root / a.engine / (name + (".usdc" if client else ".xml"))
            d = a.out / a.engine / name
            d.mkdir(exist_ok=True, parents=True)
            args = (str(input.resolve()), str(d.resolve()), a.steps, not a.no_png)
            data = client.call("file", *args) if client else run_mj(*args)
            write(d / "verified.json", data)
            print(
                a.engine,
                name,
                "time",
                data["time"],
                "contacts",
                data["contacts"],
                "images",
                list(data["images"]),
            )
    finally:
        if client:
            client.close()


if __name__ == "__main__":
    main()
