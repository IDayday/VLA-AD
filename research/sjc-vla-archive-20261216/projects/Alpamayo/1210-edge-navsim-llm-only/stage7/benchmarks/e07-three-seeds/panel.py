"""Complete and verify the revised three-seed panel for epoch seven."""
import argparse
import os
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from campaign_stage7_v2 import POOL, STAGE, TASK, require_node
from poollib.common import atomic, read, sha
from poollib.queue import submit

ROOT = Path(__file__).resolve().parent
EXT = STAGE / "extension"
PREVIOUS = ROOT.parent / "e07-s20261122"
SELECTION = TASK.parent / "1127-batch4-edge-navsim-posttraining/selection"
CHECKPOINT = EXT / "formal/train/checkpoint-11095"
CHECKPOINT_RECEIPT = CHECKPOINT.parent / "epoch-07.json"
EPOCH = 7
SEEDS = (20261122, 20261123, 20261124)
MISSING = (("navtest", 20261124), ("navhard", 20261123), ("navhard", 20261124))
GROUP = "edge1210-s7-e07-three-seeds"
PRIORITY = 100


def check_checkpoint():
    state = read(CHECKPOINT_RECEIPT)
    assert (state["status"], state["epoch"], state["step"], state["checkpoint"]) == (
        "PASS", EPOCH, 11095, str(CHECKPOINT))
    assert all((CHECKPOINT / name).stat().st_size == state["files"][name]
               for name in ("model.safetensors", "config.json", "tokenizer.json"))


def navtest(seed, out, smoke):
    import run_evaluation
    from evaluation import runtime
    from verify_frozen import verify

    frozen = None if smoke else verify(TASK.parent / "public/models/Alpamayo2-Edge", CHECKPOINT)
    run_evaluation.SEL = runtime(False)
    scores = run_evaluation.run(
        "edge-frozen-vision", EPOCH, CHECKPOINT, "TEST", out,
        workers_per_card=1 if smoke else 4, smoke=smoke, seed=seed,
    )
    count = 3 if smoke else 12146
    validate_navtest(scores, seed, count)
    return dict(coverage=count, pdms=scores["v1"]["value"], epdms=scores["v2"]["value"],
                acceptance=str(out / "accepted.json"), seconds=scores["seconds"], frozen=frozen)


def validate_navtest(scores, seed, count):
    reference = read(EXT / "eval/navtest-e07-s20261122/accepted.json")["identity"]
    assert scores["identity"] == dict(reference, seed=seed)
    for key, metric in (("v1", "PDMS"), ("v2", "ePDMS")):
        result = scores[key]
        assert (result["seed"], result["coverage"], result["metric"], result["split"]) == (
            seed, count, metric, "TEST")
        assert 0 <= result["value"] <= 100
    assert (scores["gpu_processes_per_card"], scores["cpu_scorers_total"]) == (
        (1, 2) if count == 3 else (4, 32))


def navhard(seed, out, smoke):
    from early_bench import smoke as smoke_pair
    from native_agent import EARLY, load_module

    runner = load_module("epoch7_navhard", EARLY / "run.py")
    runner.ROOT = PREVIOUS / "navhard-runtime"
    if smoke:
        result = smoke_pair("navhard", CHECKPOINT, "plain", seed, runner.ROOT, out, None, runner.DRIVER)
        assert (result["coverage"], result["pairs"], result["seed"]) == (12, 1, seed)
    else:
        runner.output = lambda *args: out
        runner.run(SimpleNamespace(kind="navhard", group="plain", epoch=EPOCH, seed=seed,
                                   checkpoint=CHECKPOINT, controller=None))
        result = read(out / "accepted.json")
        validate_navhard(result, seed)
    return result


def validate_navhard(result, seed):
    reference = read(PREVIOUS / "records/navhard-00.json")["identity"]
    assert result["identity"] == dict(reference, seed=seed)
    assert (result["coverage"], result["pairs"], result["seed"], result["split"]) == (
        5912, 225, seed, "NAVHARD")
    assert all(0 <= result[key] <= 100 for key in ("value", "stage1", "stage2"))


def evaluate(kind, seed, smoke):
    check_checkpoint()
    if smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        require_node()
    name = f"{kind}-s{seed}"
    out = ROOT / ("dsw" if smoke else "runs") / name
    result = (navtest if kind == "navtest" else navhard)(seed, out, smoke)
    receipt = dict(result, status="PASS", epoch=EPOCH, seed=seed, checkpoint=str(CHECKPOINT),
                   output=str(out))
    atomic(ROOT / "records" / (f"dsw-{name}.json" if smoke else f"{name}.json"), receipt)
    print(name, "PASS", receipt["coverage"], flush=True)


def submit_missing(selected, attempt):
    check_checkpoint()
    for kind, seed in selected:
        name = f"{kind}-s{seed}"
        ident = f"{GROUP}-{name}" + (f"-retry{attempt - 1}" if attempt > 1 else "")
        queue_file = POOL.path / "tasks" / f"{ident}.json"
        smoke_receipt = ROOT / "records" / f"dsw-{name}.json"
        smoke = read(smoke_receipt)
        assert (smoke["status"], smoke["seed"], smoke["checkpoint"]) == ("PASS", seed, str(CHECKPOINT))
        if kind == "navtest":
            files = [TASK / "code/generation.py", TASK / "code/score_stream.py",
                     EXT / "evaluation.py", SELECTION / "code/run_evaluation.py",
                     SELECTION / "index/accepted.json"]
        else:
            files = [TASK / "stage4/code/navhard_predict.py", TASK / "stage4/code/native_agent.py",
                     TASK / "stage4/code/early_bench.py", TASK / "stage6/code/navhard_score_v2.py",
                     *(SELECTION / "early_test" / p for p in (
                         "run.py", "index/navhard-cases.json", "index/navhard-pairs.json"))]
        if not queue_file.exists():
            submit(POOL, ["/bin/bash", str(ROOT / "entry.sh"), "run", kind, str(seed)],
                   ident=ident, group=GROUP, priority=PRIORITY, cwd=ROOT,
                   gpus=16, cpus=160, memory_gb=1250, exclusive=True, labels={"mode": "production"},
                   required_paths=[str(CHECKPOINT / "model.safetensors")],
                   requires_status=[dict(path=POOL.portable(p), status="PASS")
                                    for p in (CHECKPOINT_RECEIPT, smoke_receipt)],
                   code_files=[ROOT / "panel.py", *files], timeout_seconds=5400)
        task = read(queue_file)
        assert task["priority"] == PRIORITY
        atomic(ROOT / "records" / f"queue-{ident}.json", task)
        print(ident, task["priority"], flush=True)


def summarize():
    check_checkpoint()
    rows = []
    for seed in SEEDS:
        navtest_file = (ROOT / "records" / f"navtest-s{seed}.json" if seed == 20261124
                        else EXT / "records" / f"navtest-e07-s{seed}.json")
        navhard_file = (PREVIOUS / "records/navhard-00.json" if seed == 20261122
                        else ROOT / "records" / f"navhard-s{seed}.json")
        test, hard = read(navtest_file), read(navhard_file)
        for row in (test, hard):
            assert (row["status"], row["epoch"], row["seed"], row["checkpoint"]) == (
                "PASS", EPOCH, seed, str(CHECKPOINT))
        detail = read(Path(test["acceptance"]))
        validate_navtest(detail, seed, 12146)
        validate_navhard(hard, seed)
        assert (test["pdms"], test["epdms"]) == (detail["v1"]["value"], detail["v2"]["value"])
        rows.append(dict(seed=seed, pdms=test["pdms"], epdms=test["epdms"], navhard=hard["value"],
                         navhard_stage1=hard["stage1"], navhard_stage2=hard["stage2"],
                         navtest_coverage=test["coverage"], navhard_coverage=hard["coverage"],
                         navhard_pairs=hard["pairs"], navtest_receipt=str(navtest_file),
                         navhard_receipt=str(navhard_file)))
    mean = {key: fmean(row[key] for row in rows)
            for key in ("pdms", "epdms", "navhard", "navhard_stage1", "navhard_stage2")}
    populations = {p: sha(SELECTION / "early_test/index" / p)
                   for p in ("navhard-cases.json", "navhard-pairs.json")}
    result = dict(status="PASS", epoch=EPOCH, checkpoint=str(CHECKPOINT),
                  primary_seed=SEEDS[0], seeds=list(SEEDS), rows=rows, mean=mean,
                  navtest_observation_sha=detail["identity"]["observation_sha"],
                  navhard_source_sha256=populations)
    atomic(ROOT / "records/accepted.json", result)
    print(mean, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "run", "submit", "summarize"))
    parser.add_argument("kind", nargs="?", choices=("navtest", "navhard"))
    parser.add_argument("seed", nargs="?", type=int)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    pair = (args.kind, args.seed)
    if pair not in MISSING and not (pair == (None, None) and args.action in ("submit", "summarize")):
        parser.error("Specify a missing benchmark and seed")
    if args.action == "submit":
        submit_missing([pair] if args.kind else MISSING, args.attempt)
    elif args.action == "summarize":
        summarize()
    else:
        evaluate(*pair, smoke=args.action == "smoke")


if __name__ == "__main__":
    main()
