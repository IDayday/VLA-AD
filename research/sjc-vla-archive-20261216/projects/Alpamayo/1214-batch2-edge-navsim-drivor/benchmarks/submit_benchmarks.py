"""Submit one public 16-card task per selected checkpoint and benchmark."""

import argparse
from pathlib import Path
import sys

from select_checkpoint import PRIMARY, ROOT, SEED, select, selection_path


FACILITY = ROOT.parent.parent / "compute-pool"
sys.path.insert(0, str(FACILITY))
from poollib.common import Pool, atomic, read
from poollib.queue import submit, verify_code


HERE = Path(__file__).resolve().parent
POOL = Pool(FACILITY / "pools/main")
CAMPAIGN = "edge1214-drivor-b2-bench"
MARKER = "/dev/shm/edge1214-drivor-b2-navtest-admitted"
LEDGER = ROOT / "records/benchmark-submission.json"
TEAM = Path("/mnt/data/alpasim/0.197.0-ppu22")
HUGSIM = Path("/mnt/data/hugsim/eval-ppu22")
EARLY = ROOT.parent / "1127-batch4-edge-navsim-posttraining/selection/early_test"
SPECS = {
    "navhard": (128, 640, 4, HERE / "navhard_run.sh", HERE / "navhard_run.py", EARLY / "index/navhard-accepted.json"),
    "hugsim": (160, 1250, 12, HERE / "closed_loop.sh", HERE / "closed_loop.py", HUGSIM / "fast4"),
    "alpasim": (160, 1300, 12, HERE / "closed_loop.sh", HERE / "closed_loop.py", TEAM / "single-eval/run"),
    "navsafe": (160, 1000, 12, HERE / "closed_loop.sh", HERE / "navsafe_run.py", TEAM / "bin/nurec-ppu"),
}


def submit_benchmark(group, kind, revision=1):
    selection = select(group)
    if selection is None:
        return None
    cpus, mem, hours, runner, implementation, asset = SPECS[kind]
    smoke = ROOT / "runs" / "benchmark-smoke" / f"{kind}-g1" / "accepted.json"
    output = ROOT / "runs" / "benchmarks" / group / kind / f"epoch-{selection['epoch']:02d}" / f"seed-{SEED}"
    argv = ["/bin/bash", str(runner)]
    files = [implementation, *sorted((ROOT / "code").glob("*.py")), ROOT / "code/environment.sh"]
    if kind == "navhard":
        files.extend((HERE / "navhard_predict.py", HERE / "navhard_score.py", EARLY / "run.py",
                      EARLY / "index/navhard-cases.json", EARLY / "index/navhard-pairs.json",
                      ROOT / "code-fast/data.py"))
    else:
        argv.append(kind)
        files.extend((HERE / "planner.py", HERE / "closed_loop.py"))
        adapters = {
            "hugsim": ("hugsim_actor.py", "hugsim_actor.sh"),
            "alpasim": ("alpasim_factory.py", "alpasim_actor.py", "alpasim_actor.sh"),
            "navsafe": ("navsafe_policy.py", "navsafe_eval_entry.py", "navsafe_server.py"),
        }
        files.extend(HERE / name for name in adapters[kind])
    selected = selection_path(group)
    ident = f"{CAMPAIGN}-{kind}-{group}-e{selection['epoch']:02d}-s{SEED}"
    if revision > 1:
        ident += f"-r{revision}"
        output = output.with_name(f"{output.name}-r{revision}")
    argv.extend((str(selected), str(output)))
    path = POOL.path / "tasks" / f"{ident}.json"
    dependencies = [selected, Path(selection["checkpoint"]) / "accepted.json", smoke]
    if not path.is_file():
        submit(POOL, argv, cpus, mem, 16, ident, CAMPAIGN, 3, cwd=str(ROOT), exclusive=True,
               labels={"mode": "production"}, code_files=[str(file) for file in files],
               required_paths=[MARKER, str(asset)],
               requires_status=[dict(path=str(dep), status="PASS") for dep in dependencies],
               timeout_seconds=hours * 3600)
    actual = read(path)
    verify_code(POOL, actual)
    assert [POOL.resolve(part) for part in actual["argv"]] == argv
    assert actual["required_paths"] == [MARKER, str(asset)]
    return dict(task=ident, output=str(output), smoke=str(smoke), selection=str(selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=tuple(PRIMARY))
    parser.add_argument("--kind", action="append", choices=tuple(SPECS))
    args = parser.parse_args()
    ledger = read(LEDGER) if LEDGER.is_file() else dict(status="PASS", seed=SEED, jobs={})
    for group in args.groups:
        for kind in args.kind or SPECS:
            task = submit_benchmark(group, kind)
            if task is None:
                print(f"{group}: waiting for NAVTEST receipts")
                break
            ledger["jobs"].setdefault(group, {})[kind] = task
            atomic(LEDGER, ledger)
            print(task["task"], flush=True)


if __name__ == "__main__":
    main()
