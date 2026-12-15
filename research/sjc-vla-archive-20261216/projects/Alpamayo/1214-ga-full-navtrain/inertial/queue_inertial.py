"""Register all twenty fixed-pool evaluations on the existing public workers."""

from pathlib import Path

from common import EGO_ACCEPTANCE, FACILITY, GROUPS, ROOT, SCORER, SEED, atomic, read
from poollib.common import Pool
from poollib.queue import submit, verify_code


HERE = Path(__file__).resolve().parent
POOL = Pool(FACILITY / "pools/main")
CAMPAIGN = "edge1214-drivor-b2-inertial"
MARKER = "/dev/shm/edge1214-drivor-b2-navtest-admitted"
RECORD = ROOT / "records/inertial-submission.json"
SMOKES = {"g5": ROOT / "runs/inertial-smoke/g5-e10/accepted.json",
          "g2v2": ROOT / "runs/inertial-smoke/g2v2-e09/accepted.json"}


def task(name, script, args, gates, cpus, memory):
    ident = f"{CAMPAIGN}-{name}"
    path = POOL.path / "tasks" / f"{ident}.json"
    if not path.is_file():
        files = [HERE / n for n in ("common.py", f"{script}.py")]
        if script == "navtest":
            files.extend((HERE / "geometry.py", HERE / "rescore.py", SCORER / "score.py", SCORER / "aggregate.py"))
        submit(POOL, ["/bin/bash", str(HERE / "code.sh"), script, *map(str, args)],
               cpus, memory, 0, ident, CAMPAIGN, priority=4, cwd=str(ROOT),
               labels={"mode": "production"}, required_paths=[MARKER],
               requires_status=[dict(path=str(gate), status="PASS") for gate in gates],
               code_files=[str(x) for x in files], timeout_seconds=28800)
    actual = read(path)
    verify_code(POOL, actual)
    assert actual["resources"]["gpus"] == 0 and actual["required_paths"] == [MARKER]
    return ident


if __name__ == "__main__":
    setup = task("ego-manifest", "prepare_ego", [], [EGO_ACCEPTANCE.with_name("inertial-ego-smoke.json")], 16, 52)
    tasks = {}
    for epoch in range(1, 11):
        for group in GROUPS:
            baseline = ROOT / f"runs/navtest-{group}/epoch-{epoch:02d}/seed-{SEED}/accepted.json"
            output = ROOT / f"runs/inertial-navtest/{group}/epoch-{epoch:02d}/seed-{SEED}"
            ident = task(f"{group}-e{epoch:02d}", "navtest", [group, epoch, output],
                         [EGO_ACCEPTANCE, baseline, SMOKES[group]], 24, 72)
            tasks.setdefault(group, []).append(dict(epoch=epoch, task=ident, directory=str(output)))
    atomic(RECORD, dict(status="PASS", seed=SEED, setup=setup, tasks=tasks))
    print(RECORD, flush=True)
