"""Run one ranked configuration on the frozen full TEST and TRAIN splits."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from cpfs_claims import exclusive
from full_prepare import ROOT, pack
from prepare import MAIN, PROJECT, TASK, read, write

NODES = ("dlcecowzv1nijwr0-master-0","dlc1w5979ncgqbmd-master-0")
CARDS = 16
LANES = 4


def load(path):
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


def rank_root(rank):
    return ROOT/f"rank-{rank:02d}"


def blocks():
    full = read(ROOT/"inputs.json")
    assert full["status"] == "accepted" and full["seed"] == MAIN
    rows = {part: (split,tokens) for split,info in full["splits"].items() for part,tokens in info["blocks"]}
    assert sum(len(xs) for _,xs in rows.values()) == 97959
    return rows


@contextmanager
def claim(path):
    try:
        with exclusive(path):
            yield True
    except BlockingIOError as error:
        if error.filename != str(path.with_name(f".{path.name}.v4.claim")):
            raise
        yield False


def available(root, directory):
    return {p.name.partition(".")[0] for p in (root/directory).glob("*.json.gz") if not p.name.startswith(".")}


def crosscheck(runner, device_lane):
    node = os.environ["COMPUTE_POOL_NODE"]
    path = ROOT/"node-gates"/node/f"lane-{device_lane:02d}.json"
    if path.exists():
        assert read(path)["status"] == "accepted"
        return
    control = read(ROOT/"smoke.json")
    oracle = control["samples"][device_lane % len(control["samples"])]
    cases = load(ROOT/"inputs"/f'{oracle["part"]}.json.gz')
    case = next(r for r in cases if r["query"]["token"] == oracle["token"])
    inputs = runner.scene(case)
    result = runner.run(inputs,case,control["scheme"],(MAIN,))
    assert result == oracle["output"], (node,device_lane,oracle["token"])
    write(path,{"status":"accepted","token":oracle["token"],"scheme":control["scheme"]})


def gpu_worker(rank, worker_lane):
    from infer_stable import Runner

    node = os.environ["COMPUTE_POOL_NODE"]
    node_index = NODES.index(node)
    scheme = read(ROOT/"schedule.json")["schemes"][rank-1]
    plan = list(blocks())
    width = CARDS*LANES
    global_lane = node_index*width + worker_lane
    root = rank_root(rank)
    runner = Runner()
    crosscheck(runner,worker_lane)
    total_lanes = len(NODES)*width
    mine = plan[global_lane::total_lanes]
    shared = [part for i,part in enumerate(plan) if i % total_lanes != global_lane]
    own = 0
    while True:
        missing = False
        for part in mine + shared:
            path = root/"predictions"/f"{part}.json.gz"
            if path.exists():
                continue
            missing = True
            with claim(root/"gpu-claims"/(part+".lock")) as claimed:
                if not claimed or path.exists():
                    continue
                predictions = []
                for case in load(ROOT/"inputs"/f"{part}.json.gz"):
                    inputs = runner.scene(case)
                    result = runner.run(inputs,case,scheme,(MAIN,))
                    predictions.append({"token":case["query"]["token"],**result})
                pack(path,predictions)
                own += len(predictions)
                if own <= 16 or own % 256 == 0:
                    print(node,worker_lane,part,own,flush=True)
        if not missing:
            return
        time.sleep(2)


def scorer_start():
    from score_campaign import runtime
    runtime()


def score(root, part, tokens, scheme):
    from score_campaign import score_case

    path = root/"scores"/f"{part}.json.gz"
    with claim(root/"score-claims"/(part+".lock")) as claimed:
        if not claimed or path.exists():
            return
        inputs = load(ROOT/"inputs"/f"{part}.json.gz")
        predictions = load(root/"predictions"/f"{part}.json.gz")
        assert [r["token"] for r in predictions] == tokens
        assert all(r["scheme"] == scheme and list(r["plans"]) == [str(MAIN)] for r in predictions)
        rows = []
        for old,new in zip(inputs,predictions,strict=True):
            assert old["query"]["token"] == new["token"]
            row = score_case(old,new["plans"][str(MAIN)])
            rows.append({"token":new["token"],"baseline":old["old"],"score":row})
        pack(path,rows)


def start_admitted(rank, root):
    marker = root/"start.json"
    decision = root/"deadline-closed.json"
    with exclusive(root/"start.lock",wait=True):
        if marker.exists():
            return True
        schedule = read(ROOT/"schedule.json")
        cutoff = datetime.fromisoformat(schedule["cutoff_utc"])
        now = datetime.now(timezone.utc)
        if now >= cutoff:
            if not decision.exists():
                write(decision,{"status":"closed_before_start","checked_utc":now.isoformat()})
            return False
        write(marker,{"status":"started","rank":rank,"scheme":schedule["schemes"][rank-1],
                      "utc":now.isoformat(),"first_node":os.environ["COMPUTE_POOL_NODE"]})
        return True


def launch(rank):
    root = rank_root(rank)
    node = os.environ["COMPUTE_POOL_NODE"]
    assert node in NODES
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(devices)) == CARDS
    if (root/"acceptance.json").exists() or not start_admitted(rank,root):
        return
    identity = read(root/"start.json")
    parts = blocks()
    total = sum(len(v[1]) for v in parts.values())
    sys.path.insert(0,str(PROJECT.parent/"compute-pool"))
    from poollib.monitor import progress

    workers = []
    pending = {}
    venue = root/"workers"/node
    venue.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(32,mp_context=mp.get_context("spawn"),initializer=scorer_start) as scores:
        try:
            for lane,device in enumerate(devices*LANES):
                with (venue/f"{lane:02d}.log").open("a") as stream:
                    argv = [sys.executable,"-B",__file__,"gpu",str(rank),str(lane)]
                    workers.append(subprocess.Popen(argv,env=os.environ|{"CUDA_VISIBLE_DEVICES":device},
                                                    stdout=stream,stderr=subprocess.STDOUT))
            while True:
                for k,future in list(pending.items()):
                    if future.done():
                        future.result()
                        del pending[k]
                done = available(root,"scores")
                inferred = available(root,"predictions")
                assert done<=inferred<=parts.keys()
                scored = {s:sum(len(parts[p][1]) for p in done if parts[p][0]==s) for s in ("TEST","TRAIN")}
                generated = {s:sum(len(parts[p][1]) for p in inferred if parts[p][0]==s) for s in ("TEST","TRAIN")}
                write(root/f"live-{node}.json",{"scored":scored,"generated":generated,"unix":time.time()})
                progress(sum(scored.values()),total,f"rank-{rank:02d}")
                stopped = [i for i,p in enumerate(workers) if p.poll() not in (None,0)]
                if stopped:
                    raise RuntimeError(f"GPU lanes {stopped} stopped; see {venue}")
                if done == parts.keys() and not pending:
                    break
                if all(p.poll() is not None for p in workers) and inferred != parts.keys():
                    raise RuntimeError("GPU workers exited with missing trajectories")
                todo = sorted(inferred-done-pending.keys())
                for part in todo[:max(0,64-len(pending))]:
                    pending[part] = scores.submit(score,root,part,parts[part][1],identity["scheme"])
                time.sleep(5)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
            for worker in workers:
                worker.wait()
    with exclusive(root/"finish.lock",wait=True):
        if not (root/"acceptance.json").exists():
            from full_summary import finish
            finish(rank)


def stop_lane(signum,_frame):
    raise SystemExit(128+signum)


if __name__ == "__main__":
    kind, rank, *rest = sys.argv[1:]
    if kind == "gpu":
        signal.signal(signal.SIGTERM,stop_lane)
        gpu_worker(int(rank),int(rest[0]))
    else:
        launch(int(rank))
