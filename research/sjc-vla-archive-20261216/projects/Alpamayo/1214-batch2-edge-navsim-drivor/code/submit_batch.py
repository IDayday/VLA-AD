"""Register the four independent new-backbone training and NAVTEST lines."""

from pathlib import Path
import sys

from assets import EVAL_SEED, ROOT, write


FACILITY = ROOT.parent.parent / "compute-pool"
sys.path.insert(0, str(FACILITY))
from poollib.common import Pool, read, stamp
from poollib.queue import submit, verify_code


PREFIX = "edge1214-drivor-b2"
POOL = Pool(FACILITY / "pools/main")
ORDER = ("g5", "g2v2", "g1", "g2")
ADMISSION = "/dev/shm/edge1214-drivor-b2-admitted"
INPUTS = ROOT / "records/inputs.json"
SMOKE16 = ROOT / "runs/smoke16-g2v2/accepted.json"
SOURCE = ROOT.parent / "1213-batch1-edge-navsim-drivor"


def task(suffix, runner, argv, gates, *, priority, mem):
    ident = f"{PREFIX}-{suffix}"
    watched = [*sorted((ROOT / "code").glob("*.py")), ROOT / "code/environment.sh", ROOT / "code-fast/data.py"]
    if runner.startswith("eval-pipeline/"):
        watched.extend((ROOT / "eval-pipeline/run.py", ROOT / "eval-pipeline/predict.py"))
    path = POOL.path / "tasks" / f"{ident}.json"
    if not path.exists():
        submit(POOL, ["/bin/bash", str(ROOT / runner), *map(str, argv)], 128, mem, 16, ident, PREFIX, priority,
               cwd=str(ROOT), labels={"mode": "production"}, required_paths=[ADMISSION],
               requires_status=[dict(path=str(gate), status="PASS") for gate in gates],
               code_files=[str(item) for item in watched], timeout_seconds=14400 if runner.startswith("eval-") else None)
    actual = read(path)
    verify_code(POOL, actual)
    assert actual["required_paths"] == [ADMISSION] and actual["resources"]["gpus"] == 16
    return ident


def main():
    entries = {}
    for group in ORDER:
        dsw = ROOT / f"runs/dsw-{group}/accepted.json"
        gates = [INPUTS, dsw]
        if group == "g2v2":
            smoke = task("smoke16-g2v2", "code/run_fast.sh", ["smoke16", group, SMOKE16.parent],
                         gates, priority=1, mem=384)
            gates.append(SMOKE16)
            write(ROOT / "records/eval-pipeline-cutover.json", dict(status="PASS", smoke=smoke))
        else:
            gates.append(SOURCE / f"runs/smoke16-r4-{group}/accepted.json")
        run = ROOT / f"runs/formal-{group}"
        ident = task(f"formal-{group}", "code/run_fast.sh", ["train16", group, run], gates, priority=1, mem=384)
        entries[group] = dict(training=ident, directory=str(run), evaluation=[])
        print(group, ident, flush=True)
    for epoch in range(1, 11):
        for group, entry in entries.items():
            checkpoint = Path(entry["directory"]) / f"epoch-{epoch:02d}"
            dest = ROOT / f"runs/navtest-{group}/epoch-{epoch:02d}/seed-{EVAL_SEED}"
            ident = task(f"navtest-{group}-e{epoch:02d}-s{EVAL_SEED}", "eval-pipeline/run.sh",
                         [checkpoint, dest], [ROOT / "runs/dsw-eval/accepted.json", checkpoint / "accepted.json"],
                         priority=2, mem=640)
            entry["evaluation"].append(dict(epoch=epoch, seed=EVAL_SEED, prediction=ident, scores=[], directory=str(dest)))
    write(ROOT / "records/formal-submission.json", entries)
    write(ROOT / "records/admission.json", dict(status="PASS", time=stamp(), seed=EVAL_SEED, group_order=ORDER,
          placement_marker=ADMISSION, allowed_nodes=[f"{job}-master-0" for job in
          ("dlcvy04jvbvkwf4k", "dlc1lm9slngzahc4", "dlc1kgae4r1bi2iq", "dlc1tbxednwlxv82")],
          excluded_nodes=["dlc1tdyfbfyzmun6-master-0", "dlcm5crnvab9d4pd-master-0"],
          training=4, evaluation=40, smoke16=smoke))


if __name__ == "__main__":
    main()
