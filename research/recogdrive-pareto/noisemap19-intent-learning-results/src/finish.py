"""Export only durations, aggregate control checks and version digests from this run."""
from assemble import *

phases = {
    "smoke": "smoke",
    "crossfit": "oof",
    "candidate_dry": "dev_interface",
    "pilot_19.43": "pilot",
    "repeat_19.91_37.91": "repeat_19_37",
    "repeat_71.91_19.137": "repeat_71_key137",
}


def finish():
    runs = []
    for file in sorted(work.glob("invoke-*.json"), key=lambda p: p.name.split("-")[-1]):
        name = phases[file.name.split("-")[2]]
        a = read(file)
        assert a["ExecutionState"] == "completed"
        if name == "pilot":
            # The outer remote shell re-read a replaced command file after all seven child shells finished.
            assert a["Code"] == "REMOTE_EXIT" and "Stale file handle" in a["Stderr"]
        else:
            assert a["Code"] == "Success" and a["RemoteExitCode"] == 0
        runs.append(
            dict(name=name, seconds=a["DurationMs"] / 1000, exit=a["RemoteExitCode"])
        )
    assert len(runs) == 6
    for p in (work / "shards").glob("*/*.log"):
        log = p.read_text()
        assert (
            "Traceback" not in log
            and log.rstrip().endswith("UTC 2026")
            and "single_PDMS" in log
        )
    assert len(list((work / "shards").glob("*/*.log"))) == 35
    assert read(work / "mf8-pilot-paired.json") == read(
        release / "mf8-pilot-paired.json"
    )
    assert read(work / "mf8-repeat-paired.json") == read(
        release / "mf8-repeat-paired.json"
    )
    for trial in ("mf8-repeat-19", "mf8-repeat-19-key137"):
        assert read(release / trial / "weights.json") == read(
            release / "mf8-pilot" / "weights.json"
        )
        for a in mf.ARMS[1:]:
            assert sha(release / trial / a / "learning.jsonl") == sha(
                release / "mf8-pilot" / a / "learning.jsonl"
            )
    p = Path(__file__).resolve().parents[2]
    kit = p / "noisemap19-intent-learning"
    prev = read(p / "noisemap19-grpo-results" / "manifest.json")
    size = {
        d.name: sha(d)
        for d in kit.iterdir()
        if d.suffix in (".py", ".sh", ".json", ".md")
    }
    assert sha(kit / "derived.json") == sha(work / "audit.check")
    requests = dict(
        smoke=4 * 4 * 57,
        pilot=7 * 210 * 57,
        repeat=3 * 7 * 322 * 57,
        key137=7 * 322 * 57,
        calibration=718 * 24,
        interface=2 * 112,
        extra=322 * 144,
    )
    total = sum(requests.values())
    checks = read(release / "p2_checks.json")
    assert sum(d["requests"] for d in checks["cost"]) == requests["extra"]
    assert read(work / "dry" / "run.json")["requests"] == requests["interface"]
    write(
        release / "manifest.json",
        dict(
            task="781e0c0b8bce67afbe54ad331209d0e4ed9bb7d2",
            input_files=size,
            environment={
                k: prev[k]
                for k in ["python", "torch", "numpy", "actor_sha256", "il_sha256"]
            },
            decision_sha256=sha(work / "decision.md"),
            commands=runs,
            dev_interface=read(work / "dry" / "run.json"),
            requested_eval=requests,
            total_eval=total,
            ddim_steps=total * 5,
            launch_checks=36,
            child_logs_closed=35,
            training=dict(
                pilot_and_repeats=6 * 1440 * 5,
                crossfit=sum(
                    d["updates"] for d in read(release / "calibration.json")["folds"]
                ),
                smoke=24,
                grpo=0,
            ),
        ),
    )


if __name__ == "__main__":
    finish()
