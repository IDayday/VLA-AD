"""Submit GA training, main-seed NAVTEST and selected-model benchmarks."""

import argparse
import math
from pathlib import Path
import sys

from assets import (
    BATCH4, BATCH_SIZE, EVAL_SEED, PREVIOUS, ROOT, SCORING,
    TRAIN_EPOCHS, TRAIN_SCENES, TRAIN_SEED,
)

FACILITY = ROOT.parent.parent / "compute-pool"
sys.path.insert(0, str(FACILITY))
from poollib.common import Pool, age, atomic, read, sha, stamp
from poollib.queue import submit, verify_code


POOL = Pool(FACILITY / "pools/main")
CAMPAIGN = "edge1214-ga-full-navtrain"
MARKER = "/dev/shm/edge1214-drivor-b2-navtest-admitted"
RECORDS = ROOT / "records"
RUNS = ROOT / "runs"
DATA = RECORDS / "data-accepted.json"
MODELS = {"ga1": "g2", "ga2": "g2v2", "ga2-ec": "g2v2"}
STEPS = math.ceil(TRAIN_SCENES / BATCH_SIZE)
EGO = PREVIOUS / "records/inertial-ego-manifest.json"
NAVSAFE = Path("/mnt/data/NavSafe/eval-3ff667e-ppu22-generic")
NAVSAFE_DRIVER = ROOT.parent / "1214-navsafe-official-eval-optimization/external/driver.py"
SHARED_CODE = [*sorted((ROOT / "code").glob("*.py")), ROOT / "code/environment.sh", ROOT / "code-fast/data.py"]


def admission():
    previous = read(PREVIOUS / "records/admission.json")
    nodes = []
    idle = []
    for name in previous["navtest_allowed_nodes"]:
        binding = read(POOL.path / "bindings" / f"{name}.json")
        live = read(POOL.path / "nodes" / name / "LIVE.json")
        hello = read(POOL.path / "nodes" / name / "HELLO.json")
        if (binding["status"] != "BOUND" or live["instance_id"] != binding["instance_id"]
                or live["session"] != hello["session"] or age(live["time"]) >= 120):
            continue
        assert len(set(hello["devices"])) == 16 and hello["labels"]["mode"] == "production"
        nodes.append(name)
        if not live["tasks"] and live["status"] == "READY_IDLE":
            idle.append(name)
    assert nodes and read(POOL.path / "CONTROL.json")["status"] == "RUNNING"
    atomic(RECORDS / "admission.json", dict(time=stamp(), navtest_allowed_nodes=nodes, ready_idle=idle,
                                            marker=MARKER, excluded_nodes=previous["excluded_nodes"]))


def task(suffix, command, gates, cpus, memory, gpus, priority, files=(), after=()):
    ident = f"{CAMPAIGN}-{suffix}"
    target = POOL.path / "tasks" / f"{ident}.json"
    argv = list(map(str, command))
    if not target.exists():
        submit(POOL, argv, cpus, memory, gpus, ident, CAMPAIGN, priority, cwd=str(ROOT),
               requires_status=[dict(path=str(gate), status="PASS") for gate in gates],
               after=after, labels={"mode": "production"}, required_paths=[MARKER],
               code_files=list(map(str, files)), allow_idle_fill=False, exclusive=gpus == 16)
    spec = read(target)
    verify_code(POOL, spec)
    assert [POOL.resolve(arg) for arg in spec["argv"]] == argv
    return ident


def output(model, epoch):
    group = MODELS[model]
    if model == "ga2-ec":
        return RUNS / "inertial-navtest" / group / f"epoch-{epoch:02d}" / f"seed-{EVAL_SEED}"
    return RUNS / f"navtest-{group}" / f"epoch-{epoch:02d}" / f"seed-{EVAL_SEED}"


def state(group, epoch):
    return RUNS / f"formal-{group}" / f"epoch-{epoch:02d}"


def enqueue():
    admission()
    ledger = {}
    for model in ("ga1", "ga2"):
        group = MODELS[model]
        launch = ROOT / "code/run_fast.sh"
        one = RUNS / f"dsw-{group}/accepted.json"
        smoke = RUNS / f"smoke16-{group}/accepted.json"
        task(f"{model}-smoke16", ["/bin/bash", launch, "smoke16", group, smoke.parent],
             [DATA, one], 128, 384, 16, 0, SHARED_CODE)
        ledger[model] = dict(training=task(
            f"{model}-train", ["/bin/bash", launch, "train16", group, state(group, 1).parent],
            [DATA, one, smoke], 128, 384, 16, 1, SHARED_CODE), evaluations=[])
    ledger["ga2-ec"] = dict(evaluations=[])
    navtest_code = SHARED_CODE + sorted((ROOT / "eval-pipeline").glob("*.py")) + [
        SCORING / name for name in ("score.py", "contract.py", "aggregate.py")]
    ec_code = [*sorted((ROOT / "inertial").glob("*.py")), ROOT / "code/environment.sh",
               SCORING / "score.py", SCORING / "aggregate.py"]
    manifest = read(EGO)
    assert manifest["status"] == "PASS" and manifest["coverage"] == 12146
    assert sha(BATCH4 / "selection/index/TEST-scoring.json") == manifest["inputs_sha256"]
    atomic(RECORDS / "inertial-ego-manifest.json", manifest)
    for epoch in range(1, TRAIN_EPOCHS + 1):
        for model in MODELS:
            group = MODELS[model]
            ckpt = state(group, epoch)
            dest = output(model, epoch)
            if model == "ga2-ec":
                cmd = ["/bin/bash", ROOT / "inertial/code.sh", "navtest", group, epoch, dest]
                gates = [output("ga2", epoch) / "accepted.json", RECORDS / "inertial-ego-manifest.json"]
                resources = (24, 72, 0, 2, ec_code)
            else:
                cmd = ["/bin/bash", ROOT / "eval-pipeline/run.sh", ckpt, dest]
                gates = [ckpt / "accepted.json", RUNS / "dsw-eval/accepted.json"]
                resources = (128, 640, 16, 2, navtest_code)
            ident = task(f"{model}-navtest-e{epoch:02d}", cmd, gates, *resources)
            ledger[model]["evaluations"].append(dict(epoch=epoch, task=ident, directory=str(dest)))
    for model in MODELS:
        gates = [output(model, epoch) / "accepted.json" for epoch in range(1, TRAIN_EPOCHS + 1)]
        if model == "ga2-ec":
            gates.append(RECORDS / "ga2-selected.json")
        ledger[model]["selection"] = task(
            f"{model}-select", [sys.executable, "-B", Path(__file__), "select", model],
            gates, 4, 8, 0, 0, [Path(__file__), ROOT / "code/assets.py"])
    atomic(RECORDS / "submission.json", dict(time=stamp(), seed=EVAL_SEED, groups=ledger))
    print(RECORDS / "submission.json", flush=True)


def select(model):
    group = MODELS[model]
    training = read(DATA)
    options = []
    for epoch in range(1, TRAIN_EPOCHS + 1):
        checkpoint = state(group, epoch)
        epoch_ack = read(checkpoint / "accepted.json")
        assert (epoch_ack["status"], epoch_ack["group"], epoch_ack["epoch"], epoch_ack["step"]) == (
            "PASS", group, epoch, epoch * STEPS)
        binding = epoch_ack["binding"]
        assert binding == dict(manifest_sha256=training["manifest_sha256"], scenes=TRAIN_SCENES,
                               seed=TRAIN_SEED, batch_size=BATCH_SIZE, epochs=TRAIN_EPOCHS, smoke=False)
        assert epoch_ack["coverage"]["count"] == TRAIN_SCENES
        assert epoch_ack["coverage"]["token_sha256"] == training["official_token_sha256"]
        path = output(model, epoch) / "accepted.json"
        proof = read(path)
        assert proof["status"] == "PASS"
        if model == "ga2-ec":
            assert (proof["epoch"], proof["seed"], proof["checkpoint_sha256"], proof["coverage"]) == (
                epoch, EVAL_SEED, epoch_ack["state_sha256"], 12146)
            metrics = proof["reranked"]
        else:
            assert (proof["identity"]["seed"], proof["identity"]["state"], proof["groups"][group]["coverage"]) == (
                EVAL_SEED, epoch_ack["state_sha256"], 12146)
            metrics = proof["groups"][group]
        assert all(math.isfinite(metrics[key]) and 0 <= metrics[key] <= 100 for key in ("pdms", "epdms"))
        options.append(dict(epoch=epoch, checkpoint=str(checkpoint), checkpoint_sha256=epoch_ack["state_sha256"],
                            navtest_receipt=str(path), pdms=metrics["pdms"], epdms=metrics["epdms"]))
    primary, secondary = ("pdms", "epdms") if model == "ga1" else ("epdms", "pdms")
    best = max(options, key=lambda r: (r[primary], r[secondary], -r["epoch"]))
    choice = RECORDS / f"{model}-selected.json"
    atomic(choice, dict(status="PASS", model=model, group=group, seed=EVAL_SEED,
                        primary=primary, compared=options, **best))
    register_benchmarks(model, choice)


def register_benchmarks(model, choice):
    gates = [choice]
    paths = {k: RUNS / "benchmarks" / model / k for k in ("navhard", "hugsim", "navsafe")}
    proof = read(choice)
    checkpoint = Path(proof["checkpoint"])
    gates += [checkpoint / "accepted.json", Path(proof["navtest_receipt"])]
    files = SHARED_CODE + sorted((ROOT / "benchmarks").glob("*.py")) + sorted((ROOT / "inertial").glob("*.py"))
    specs = {}
    for benchmark, dest in paths.items():
        cmd = [sys.executable, "-B", ROOT / "code/benchmark.py", benchmark, choice, dest]
        files_safe = [NAVSAFE_DRIVER, NAVSAFE / "fast/run"] if benchmark == "navsafe" else []
        cpus, memory = (128, 640) if benchmark == "navhard" else (160, 1300)
        gpus = 16
        dependencies = list(gates)
        if model == "ga2-ec" and benchmark == "navhard":
            ga2 = read(RECORDS / "ga2-selected.json")
            if ga2["checkpoint_sha256"] == proof["checkpoint_sha256"]:
                dependencies.append(RUNS / "benchmarks/ga2/navhard/accepted.json")
                cpus, memory, gpus = 40, 128, 0
        ident = task(f"{model}-{benchmark}", cmd, dependencies, cpus, memory, gpus, 3, files + files_safe)
        specs[benchmark] = dict(task=ident, directory=str(dest))
    atomic(RECORDS / f"{model}-benchmarks.json", dict(status="SUBMITTED", jobs=specs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("submit", "select"))
    parser.add_argument("model", nargs="?", choices=MODELS)
    args = parser.parse_args()
    if args.action == "submit":
        enqueue()
    else:
        select(args.model)
