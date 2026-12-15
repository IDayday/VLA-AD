"""Queue and verify the four reranking benchmarks for each selected model."""

import argparse
import os
from pathlib import Path
import sys
import time

from common import BATCH4, ROOT, SCORER, SEED, atomic, read
from poollib.common import stamp
from poollib.monitor import snapshot
from poollib.queue import submit, verify_code
from queue_inertial import CAMPAIGN as NAVTEST_CAMPAIGN, HERE, MARKER, POOL


LEDGER = ROOT / "records/inertial-cross-submission.json"
WATCH = ROOT / "records/inertial-cross-watch.json"
CAMPAIGN = f"{NAVTEST_CAMPAIGN}-cross"
BENCH = ROOT / "benchmarks"
EARLY = BATCH4 / "selection/early_test"
TEAM = Path("/mnt/data/alpasim/0.197.0-ppu22")
SPECS = {
    "navsafe": (280, 160, 1000, TEAM / "bin/nurec-ppu"),
    "alpasim": (875, 160, 1300, TEAM / "single-eval/run"),
    "hugsim": (436, 160, 1250, Path("/mnt/data/hugsim/eval-ppu22/fast4")),
    "navhard": (5912, 128, 640, EARLY / "index/navhard-accepted.json"),
}


def command(benchmark, choice, output, smoke=False):
    script = ("navhard_runner",) if benchmark == "navhard" else ("closed_runner", benchmark)
    return ["/bin/bash", str(HERE / "cross.sh"), *script, str(choice), str(output),
            *(("--smoke",) if smoke else ())]


def watched(benchmark):
    serving = [HERE / n for n in ("common.py", "geometry.py")]
    serving += sorted((ROOT / "code").glob("*.py"))
    serving += [ROOT / "code/environment.sh", SCORER / "score.py", SCORER / "contract.py"]
    if benchmark == "navhard":
        return serving + [HERE / n for n in ("navtest.py", "navhard_runner.py", "navhard_predict.py")] + [
            BENCH / "navhard_predict.py", ROOT / "code-fast/data.py", EARLY / "run.py", EARLY / "navhard_score.py",
            EARLY / "index/navhard-cases.json", EARLY / "index/navhard-pairs.json"]
    serving += [HERE / "closed_runner.py", HERE / "closed_policy.py", HERE / "navsafe_proxy.py",
                BENCH / "planner.py", BENCH / "closed_loop.py", BENCH / "navsafe_run.py"]
    if benchmark == "hugsim":
        serving.extend((HERE / "hugsim_actor.sh", HERE / "hugsim_actor.py"))
    elif benchmark == "navsafe":
        serving.extend(HERE / n for n in ("navsafe_server.py", "navsafe_policy.py", "navsafe_eval_entry.py"))
    elif benchmark == "alpasim":
        serving.extend(HERE / n for n in ("alpasim_factory.py", "alpasim_actor.sh", "alpasim_inertial_actor.py"))
        serving.append(BENCH / "alpasim_actor.py")
    return serving


def queue():
    choice = read(ROOT / "records/inertial-best.json")
    assert (choice["status"], choice["seed"]) == ("PASS", SEED)
    assert set(choice["groups"]) == {"g5", "g2v2"}
    rows = {}
    for benchmark, (_, cpus, mem, asset) in SPECS.items():
        assert asset.exists(), asset
        smoke = ROOT / "runs/inertial-benchmark-smoke/g5" / benchmark / "accepted.json"
        for group, selected in choice["groups"].items():
            source = ROOT / f"records/inertial-selected-{group}.json"
            assert read(source) == selected
            dest = ROOT / "runs" / "inertial-benchmarks" / group / benchmark / f"epoch-{selected['epoch']:02d}" / f"seed-{SEED}"
            ident = f"{CAMPAIGN}-{benchmark}-{group}-e{selected['epoch']:02d}-s{SEED}"
            task = POOL.path / "tasks" / f"{ident}.json"
            args = command(benchmark, source, dest)
            deps = (source, Path(selected["checkpoint"]) / "accepted.json", Path(selected["navtest_receipt"]), smoke)
            if not task.is_file():
                submit(POOL, args, cpus, mem, 16, ident, CAMPAIGN, priority=3, cwd=str(ROOT), exclusive=False,
                       labels={"mode": "production"}, required_paths=[MARKER, str(asset)], timeout_seconds=12 * 3600,
                       code_files=list(map(str, watched(benchmark))),
                       requires_status=[dict(path=str(dependency), status="PASS") for dependency in deps])
            spec = read(task)
            verify_code(POOL, spec)
            assert [POOL.resolve(arg) for arg in spec["argv"]] == args
            assert spec["required_paths"] == [MARKER, str(asset)]
            rows.setdefault(group, {})[benchmark] = dict(task=ident, directory=str(dest), smoke=str(smoke),
                                                        epoch=selected["epoch"], selection=str(source))
    atomic(LEDGER, dict(status="PASS", time=stamp(), seed=SEED, jobs=rows))
    return rows


def inspect():
    rows = read(LEDGER)["jobs"]
    assert set(rows) == {"g5", "g2v2"} and all(set(group) == SPECS.keys() for group in rows.values())
    withdrawal = ROOT / "records/navsafe-withdrawal.json"
    withdrawn = {task for task, proof in read(withdrawal)["tasks"].items() if proof["status"] == "WITHDRAWN"} if withdrawal.is_file() else set()
    view = snapshot(POOL, CAMPAIGN, heartbeat_seconds=180)
    jobs = {task["id"]: task for task in view["tasks"]}
    relevant = set(jobs) | {task.get("node") for task in jobs.values()}
    alerts = [a for a in view["alerts"] if a["subject"] in relevant and a["subject"] not in withdrawn
              and a["code"] != "LIFETIME_UTILIZATION_UNHEALTHY"]
    output = {}
    for group, tasks in rows.items():
        output[group] = {}
        for kind, task in tasks.items():
            if task["task"] in withdrawn:
                output[group][kind] = dict(task=task["task"], status="WITHDRAWN", receipt=str(withdrawal))
                continue
            state = jobs.get(task["task"], {})
            out = dict(status=state.get("status", "MISSING"), node=state.get("node"), task=task["task"])
            output[group][kind] = out
            if not state:
                alerts.append(dict(code="MISSING_INERTIAL_CROSS_TASK", subject=task["task"]))
            if out["status"] != "COMPLETE":
                continue
            path = Path(task["directory"]) / "accepted.json"
            try:
                result, selection = read(path), read(task["selection"])
                assert (result["status"], result["group"], result["seed"], result["epoch"], result["coverage"],
                        result["checkpoint_sha256"], result["policy"]) == (
                    "PASS", group, SEED, task["epoch"], SPECS[kind][0], selection["checkpoint_sha256"],
                    "causal-inertial-lambda1")
                if kind == "navhard":
                    assert (result["pairs"], result["continuity_pairs"]) == (225, 2956)
                out["accepted"] = str(path)
            except (OSError, KeyError, ValueError, AssertionError) as error:
                alerts.append(dict(code="INVALID_INERTIAL_CROSS_RECEIPT", subject=task["task"], error=repr(error)))
    return dict(time=view["time"], complete=all(task.get("accepted") or task["status"] == "WITHDRAWN"
                                               for group in output.values() for task in group.values()),
                alerts=alerts, results=output)


def watch():
    while True:
        state = inspect()
        atomic(WATCH, state)
        if state["complete"] or state["alerts"]:
            print(state, flush=True)
            return 2 if state["alerts"] else 0
        time.sleep(60)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-command", nargs=2, metavar=("GROUP", "BENCHMARK"))
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    if args.smoke_command:
        group, kind = args.smoke_command
        source = ROOT / f"records/inertial-selected-{group}.json"
        output = ROOT / "runs/inertial-benchmark-smoke" / group / kind
        invocation = command(kind, source, output, smoke=True)
        os.execv(invocation[0], invocation)
    elif args.watch:
        sys.exit(watch())
    else:
        print(queue(), flush=True)
