"""Benchmark one accepted checkpoint over three frozen scene populations."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from campaign_stage7_v2 import POOL, TASK, require_node
from poollib.common import atomic, read, sha
from poollib.queue import submit

ROOT = Path(__file__).resolve().parent
STAGE = ROOT.parents[1]
EPOCH = 7
SEED = 20261122
WEIGHTS = STAGE/"extension/formal/train/checkpoint-11095"
CHECKPOINT = WEIGHTS.parent/"epoch-07.json"
GROUP = "edge1210-s7-e07-s20261122-bench"
PRIORITY = 100
HUGSIM = Path("/mnt/data/hugsim/eval-ppu22")
HUGSIM_META = HUGSIM.parent/"metadata/scenarios.json"
ALPA = Path("/mnt/data/alpasim/0.197.0-ppu22")
ALPA_STAGES = {"hugsim":5, "alpasim":5}
KINDS = ("navhard","hugsim","alpasim")
CONTROLLER = "corrected_heading_v1"
HOST = "/usr/local/bin/python3"


def verify_checkpoint():
    state = read(CHECKPOINT)
    assert (state["status"], state["epoch"],state["step"],state["checkpoint"]) == (
        "PASS",EPOCH,11095,str(WEIGHTS))
    for name in ("model.safetensors","config.json","tokenizer.json"):
        assert (WEIGHTS/name).stat().st_size == state["files"][name]


def split(rows, shards):
    quotient, rest = divmod(len(rows), shards)
    offset = 0
    for i in range(shards):
        count = quotient + int(i < rest)
        yield rows[offset:offset+count]
        offset += count
    assert offset == len(rows)


def prepare():
    verify_checkpoint()
    info = {"checkpoint":str(WEIGHTS), "epoch":EPOCH, "seed":SEED, "priority":PRIORITY}
    hmeta = read(HUGSIM_META)
    hug = sorted(row["scenario"].removesuffix(".yaml") for row in hmeta)
    reference = TASK.parent/"1121-first-baselines/work/hugsim/population.json"
    assert len(set(hug)) == len(hug) == 436
    assert set(hug) == {row["scenario_id"] for row in read(reference)}
    alpa_ref = TASK/"stage4/alpasim-handoff/complete-final/plan.json"
    plan = read(alpa_ref)
    alpa = plan["scenes"]
    assert (plan["steps"],plan["campaign"]["navigation"],plan["candidates"]) == (199,"recorded",1)
    with (ALPA/"public/manifests/nurec-26.01-eval875.csv").open(newline="") as stream:
        official = {row["clip_id"] for row in csv.DictReader(stream)}
    assert len(alpa) == len(official) == 875 and {row["clip"] for row in alpa} == official
    manifest = ROOT/"manifests"
    manifest.mkdir(exist_ok=True)
    info["sources"] = {"hugsim":sha(HUGSIM_META), "alpasim":sha(alpa_ref)}
    for kind, rows in (("hugsim",hug),("alpasim",alpa)):
        info[kind] = []
        for shard, names in enumerate(split(rows,ALPA_STAGES[kind])):
            if kind == "hugsim":
                file = manifest/f"{kind}-{shard:02}.txt"
                file.write_text("\n".join(names)+"\n")
            else:
                file = manifest/f"{kind}-{shard:02}.json"
                atomic(file,names)
            info[kind].append(dict(shard=shard,path=str(file),count=len(names),sha256=sha(file)))
    atomic(manifest/"alpasim-smoke.json",alpa[:1])
    info["navhard"] = [dict(shard=0,count=5912,pairs=225)]
    atomic(ROOT/"plan.json",dict(status="PASS", **info))


def manifest_for(kind, shard):
    row = read(ROOT/"plan.json")[kind][shard]
    file = Path(row["path"])
    assert sha(file) == row["sha256"] and row["shard"] == shard
    return file,row["count"]


def navhard(out, smoke):
    from early_bench import smoke as real_smoke
    from native_agent import EARLY, load_module

    runner = load_module("bound_navhard_run", EARLY/"run.py")
    runner.ROOT = ROOT/"navhard-runtime"
    runner.ROOT.mkdir(exist_ok=True)
    for leaf, target in {
        "navhard_predict.py": TASK/"stage4/code/navhard_predict.py",
        "navhard_score.py": TASK/"stage6/code/navhard_score_v2.py",
    }.items():
        link = runner.ROOT/leaf
        try:
            link.symlink_to(target)
        except FileExistsError:
            assert link.resolve() == target
    if smoke:
        return real_smoke("navhard", WEIGHTS, "plain", SEED, runner.ROOT, out, None, runner.DRIVER)
    runner.output = lambda *args: out
    runner.run(SimpleNamespace(kind="navhard", group="plain", epoch=EPOCH, seed=SEED,
                               checkpoint=WEIGHTS, controller=None))
    result = read(out/"accepted.json")
    assert (result["coverage"],result["pairs"],result["seed"]) == (5912,225,SEED)
    return result


def hugsim(shard,out,smoke):
    roster, count = manifest_for("hugsim", shard)
    args = ["--scenario","kitti360/scene-10320_10520-easy-00"] if smoke else ["--list",roster]
    subprocess.run([HUGSIM/"single","--seed",str(SEED),"--checkpoint",WEIGHTS,"--output",out,*args],check=True)
    config = read(out/"run.json")
    result = read(out/"summary.json")
    count = 1 if smoke else count
    assert (config["controller"],config["seed"],config["checkpoint"],config["lanes_per_card"]) == (
        CONTROLLER,SEED,str(WEIGHTS),1)
    assert result["count"] == count and set(result["scores"]) == set(config["scenes"])
    if not smoke:
        assert set(result["scores"]) == set(roster.read_text().splitlines())
    return dict(coverage=count,controller=CONTROLLER,scores=result["mean"])


def alpasim(shard,out,smoke):
    roster,count = manifest_for("alpasim",shard)
    if smoke:
        roster = ROOT/"manifests/alpasim-smoke.json"
        count = 1
    subprocess.run([ALPA/"single-eval/run","--scenes",roster,"--output",out,
        "--checkpoint",WEIGHTS,"--seed",str(SEED),"--steps",str(32 if smoke else 199),
        "--layout","6/2/3","--driver-factory",ROOT/"alpa_factory.py"],check=True)
    result = read(out/"result.json")
    audit = read(out/"checks/p00/verified.json")
    assert result["phase"] == "verified"
    assert (audit["status"],audit["seed"],audit["candidates"],audit["model"]["checkpoint"],audit["navigation"]) == (
        "PASS",SEED,1,str(WEIGHTS),"recorded")
    assert len(audit["cases"]) == count and {case["clip"] for case in audit["cases"]} == (
        {case["clip"] for case in read(roster)})
    return dict(coverage=count,metrics=result["metrics"],evaluator=audit["evaluator"],
                versions=audit["versions"])


def evaluate(kind,shard,attempt,smoke):
    verify_checkpoint()
    if smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        require_node()
    output = ROOT/("dsw" if smoke else "runs")/f"{kind}-{shard:02}"
    if attempt > 1 and kind != "navhard":
        output = output.with_name(f"{output.name}-retry{attempt-1}")
    output.parent.mkdir(parents=True,exist_ok=True)
    result = navhard(output,smoke) if kind == "navhard" else {"hugsim":hugsim,"alpasim":alpasim}[kind](shard,output,smoke)
    label = f"dsw-{kind}" if smoke else f"{kind}-{shard:02}"
    receipt = dict(result,status="PASS",checkpoint=str(WEIGHTS),seed=SEED,epoch=EPOCH,shard=shard,output=str(output))
    atomic(ROOT/"records"/f"{label}.json",receipt)
    print(label,"PASS",receipt.get("coverage"),flush=True)


def submit_shard(kind,shard,attempt):
    ident = f"{GROUP}-{kind}-{shard:02}" + (f"-retry{attempt-1}" if attempt>1 else "")
    path = POOL.path/"tasks"/f"{ident}.json"
    deps = [ROOT/"records"/f"dsw-{kind}.json", CHECKPOINT, ROOT/"plan.json"]
    files = [ROOT/"campaign.py",ROOT/"plan.json"]
    if kind in ALPA_STAGES:
        files.append(manifest_for(kind,shard)[0])
    if kind == "alpasim":
        files += [ROOT/"alpa_factory.py",ROOT/"alpa_actor.sh",TASK/"stage4/code/edge_alpasim_actor.py"]
        required = [ALPA/"single-eval/run"]
    elif kind == "hugsim":
        required = [HUGSIM/"single"]
    else:
        files += [TASK/"stage4/code/navhard_predict.py",TASK/"stage6/code/navhard_score_v2.py"]
        required = [WEIGHTS/"model.safetensors"]
    if not path.is_file():
        submit(POOL,["/bin/bash",str(ROOT/"entry.sh"),"run",kind,str(shard),"--attempt",str(attempt)],
               cwd=ROOT, ident=ident, group=GROUP, priority=PRIORITY, gpus=16, cpus=160,
               memory_gb=1300 if kind=="alpasim" else 1250, exclusive=True,labels={"mode":"production"},
               code_files=files,required_paths=[str(x) for x in required],
               requires_status=[dict(path=POOL.portable(p),status="PASS") for p in deps],
               timeout_seconds={"navhard":14400,"hugsim":18000,"alpasim":18000}[kind])
    queued = read(path)
    assert queued["priority"]==PRIORITY
    atomic(ROOT/"records"/f"queue-{ident}.json",queued)
    print(ident,queued["priority"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","queue","run","smoke"])
    parser.add_argument("kind",nargs="?",choices=KINDS)
    parser.add_argument("shard",nargs="?",type=int,default=0)
    parser.add_argument("--attempt",type=int,default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "queue":
        if args.kind:
            submit_shard(args.kind,args.shard,args.attempt)
        else:
            submit_shard("navhard",0,1)
            for shard in range(5):
                for kind in ("hugsim","alpasim"):
                    submit_shard(kind,shard,1)
    elif args.kind:
        evaluate(args.kind,args.shard,args.attempt,args.action=="smoke")
    else:
        parser.error("A benchmark is required")


if __name__ == "__main__":
    main()
