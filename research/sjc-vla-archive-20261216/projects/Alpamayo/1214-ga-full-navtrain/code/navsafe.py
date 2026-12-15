"""Run the generic fast NavSafe release against a newly selected checkpoint."""

import argparse
from contextlib import suppress
import json
from pathlib import Path
import signal
import subprocess
import sys

from assets import CHECKPOINT, EVAL_SEED, ROOT, read, sha, write


TEAM = Path("/mnt/data/NavSafe/eval-3ff667e-ppu22-generic")
DRIVER = ROOT.parent / "1214-navsafe-official-eval-optimization/external/driver.py"
PYTHON = Path("/mnt/data/alpasim/0.197.0-ppu22/public/envs/alpamayo-drivers-ppu22/bin/python")
SOURCE = ROOT.parent / "1214-navsafe-eight-fast/records/configs/g2v2-inertial.json"
sys.path.insert(0, str(ROOT.parent.parent / "compute-pool"))
from poollib.monitor import progress


def run(choice, output, smoke):
    checkpoint = Path(choice["checkpoint"])
    proof = read(checkpoint / "accepted.json")
    assert (choice["status"], choice["seed"], choice["group"], choice["checkpoint_sha256"]) == (
        "PASS", EVAL_SEED, proof["group"], proof["state_sha256"])
    inertial = choice["model"] == "ga2-ec"
    config = dict(group=choice["group"], checkpoint=str(checkpoint), backbone=str(CHECKPOINT), inertial=inertial)
    if inertial:
        config["dependencies"] = read(SOURCE)["dependencies"]
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "driver.json"
    write(config_path, config)
    target = output / "simulation"
    command = [TEAM / "fast/run", "--driver", DRIVER, "--driver-python", PYTHON,
               "--driver-config", config_path, "--seed", str(EVAL_SEED), "--layout", "4/4/1",
               "--output", target]
    if smoke:
        scenes = ["03b66343e1ac5d68", "00185dab0ba153b9"] if inertial else ["03b66343e1ac5d68"]
        listing = output / "scenes.txt"
        listing.write_text("\n".join(scenes) + "\n")
        command.extend(["--list", listing, "--frames", "19", "--audit"])
    else:
        scenes = sorted(p.name for p in (TEAM / "data/full_test").iterdir() if p.is_dir())
        assert len(scenes) == 280

    def interrupted(*_):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, interrupted)
    with (output / "launcher.log").open("a") as log:
        with subprocess.Popen(command, cwd=output, stdout=log, stderr=subprocess.STDOUT) as child:
            try:
                while child.poll() is None:
                    if not smoke:
                        progress(len(list((target / "receipts").glob("*.json"))), 280, "NavSafe generic fast")
                    with suppress(subprocess.TimeoutExpired):
                        child.wait(timeout=12)
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
            if child.returncode:
                raise RuntimeError(f"NavSafe exited {child.returncode}. See {output / 'launcher.log'}")
    result = read(target / "result.json")
    cfg = result["config"]
    assert (result["status"], cfg["seed"], cfg["mode"], cfg["harmonizer"]) == ("COMPLETE", EVAL_SEED, "fast", True)
    assert cfg["driver"]["sha256"] == sha(DRIVER) and cfg["driver"]["config_sha256"] == sha(config_path)
    assert set(scenes) == {row["token"] for row in result["rows"]}
    assert result["harmonized"] == sum(row["images"] for row in result["rows"]) > 0
    if not smoke:
        assert cfg["frames"] == 1200 and len(cfg["devices"]) == 16
        assert [cfg[k] for k in ("lanes", "renderers", "drivers")] == [4, 4, 1]
        assert result["summary"]["scored"] == result["starts"] == 280
        progress(280, 280, "NavSafe generic fast")
    elif inertial:
        for token in scenes:
            rows = [json.loads(line) for line in (target / "scenarios" / token / "calls.jsonl").read_text().splitlines()]
            assert rows[0]["info"]["adjacent"] is False and any(r["info"]["adjacent"] for r in rows[1:])
    write(output / "accepted.json", dict(status="PASS", kind="navsafe", seed=EVAL_SEED,
          checkpoint_sha256=proof["state_sha256"], coverage=len(scenes), scores=result["summary"],
          protocol="generic_fast_4_4_1", receipt=str(target / "result.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("choice", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(read(args.choice), args.output.resolve(), args.smoke)
