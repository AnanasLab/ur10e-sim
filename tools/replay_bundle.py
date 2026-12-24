from tests.benchmark import target, RESULT, ART, write, read
from sorbonne.cycles import plain


def bundle():
    initial, actions = target()
    seq = read(RESULT / "motion/003656/sequence.json")
    write(
        ART / "replay.json",
        plain(
            dict(
                initial=initial,
                actions=actions,
                rate_hz=15,
                led=True,
                group="20261211-003656-game6-3543248",
                pose_source=seq["pose_source"],
                source_video_s=[r["video_s"] for r in seq["rows"]],
                description="First 15 commands sampled from the saved plan. No servo telemetry. Subsequent steps hold.",
            )
        ),
    )


if __name__ == "__main__":
    bundle()
