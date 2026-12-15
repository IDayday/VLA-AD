"""Run two independent reactive winner searches, then open separate native truth."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import sys
from time import monotonic
import traceback

import numpy as np

from decision_policy import answer, priority_from_progress
from engine_acquire import Board, run_strategy
from engine_nuplan import WORLDS
from reactive_vla_policy import run_decision, verify_decision
from study_common import TASK, digest, load, save

NAMES=[s[0] for s in WORLDS]
CODE=("reactive_vla_campaign.py","reactive_vla_policy.py","engine_acquire.py","engine_nuplan.py",
      "acquisition_trace.py","decision_policy.py","study_common.py")


def run(record, identity, output):
    name=record["token"]
    dest=output/(name+".json")
    if dest.is_file():
        old=load(dest)
        if old.get("binding")!=identity or old.get("status")!="accepted":
            raise ValueError("An existing scientific receipt requires versioned recovery")
        return name,len(old["canonical_slots"])
    src=TASK/record["source_prediction"]
    if digest(src)!=record["source_sha256"]:raise ValueError("Camera-generated candidates changed after freezing")
    donor=load(src)
    if donor["token"]!=name or donor["observation"]["published_timestamps_us"][-1]!=record["timestamp_us"]:
        raise ValueError("Prediction no longer matches the scenario anchor")
    slots=donor["actions"]
    unique=[];aliases=[];by_value={}
    for i,slot in enumerate(slots):
        traj=np.asarray(slot["submitted_trajectory"],dtype=np.float64)
        if slot["candidate_index"]!=i or traj.shape!=(8,3) or not np.isfinite(traj).all():raise ValueError("Malformed candidate")
        key=tuple(traj.ravel())
        if key not in by_value:by_value[key]=len(unique);unique.append(i)
        aliases.append(by_value[key])
    if len(unique)!=record["unique_submissions"]:raise ValueError("Frozen alias count mismatch")
    submitted=[dict(candidate_index=i,submitted_trajectory=slots[i]["submitted_trajectory"],times_s=[.5*j for j in range(1,9)]) for i in unique]
    public=np.asarray(record["public_progress"])[unique]
    priority=priority_from_progress(public)
    def new_board():
        b=Board(record,4.0,[],NAMES,submitted)
        if list(b.plans)!=list(map(str,unique)) or b.candidate_errors:
            raise ValueError("Original plans and canonical board do not correspond")
        return b
    order=("within","across") if int(hashlib.sha256(name.encode()).hexdigest()[-1],16)%2==0 else ("across","within")
    decisions={}
    for family in order:
        start=monotonic()
        board=new_board()
        outcome=run_decision(board,priority,family)
        outcome["independent_elapsed_s"]=monotonic()-start
        decisions[family]=outcome
        del board
    start=monotonic()
    board=new_board()
    stock,frames=run_strategy(board,"stock")
    native_s=monotonic()-start
    native_records=stock["records"]
    methods={}
    quals=np.array([[native_records[str(a),w]["bit"] for a in unique] for w in NAMES],int)
    if not np.isin(quals,[0,1]).all():raise ValueError("Missing native qualifications")
    best_unique=answer(1-quals,priority)
    for family,outcome in decisions.items():
        if str(outcome["winner"])!=str(unique[best_unique]):
            raise ValueError(f"Wrong {family} certified best action")
        methods[family]=verify_decision(board,priority,outcome,native_records,frames)
    risk=(1-quals[:,aliases]).sum(axis=0)
    res=dict(status="accepted",case=name,recording=record["recording"],city=record["city"],binding=identity,
             native_prediction_sha256=record["source_sha256"],canonical_slots=unique,slot_to_canonical=aliases,
             actual_run_order=list(order)+["stock"],worlds=NAMES,native_one_means="qualified",
             native_qualifications=quals.tolist(),public_progress_m=record["public_progress"],
             failures_per_raw_slot=risk.tolist(),winner_raw_index=unique[best_unique],
             fastest_raw_index=int(np.argmax(record["public_progress"])),risk_improves_original=bool(risk[0]>risk.min()),
             stock_source_executions=len(native_records),stock_elapsed_s=native_s,decisions=decisions,native_validation=methods)
    save(dest,res,immutable=True)
    return name,len(unique)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("split",choices=("engineering","locked"))
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--shard",type=int,default=0)
    cli.add_argument("--shards",type=int,default=1)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    if args.workers<1 or not 0<=args.shard<args.shards or (args.smoke and args.split!="engineering"):
        cli.error("Invalid shard/worker/smoke request")
    manifest=TASK/"inputs/reactive-vla"/(args.split+".json")
    board=load(manifest)
    if digest(TASK/"notes/reactive-vla-paired.md")!=board["contract_sha256"]:
        raise ValueError("Changed target contract")
    sample=board["scenarios"][:1] if args.smoke else board["scenarios"][args.shard::args.shards]
    identity=dict(manifest_sha256=digest(manifest),source_sha256={n:digest(TASK/"src"/n) for n in CODE},
                  split=args.split,canonical_order="first exact numeric occurrence")
    root=TASK/"results/reactive-vla"/("smoke" if args.smoke else args.split)
    root.mkdir(parents=True,exist_ok=True)
    errors={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run,row,identity,root):row["token"] for row in sample}
        for future in as_completed(futures):
            try:print("accepted",*future.result(),flush=True)
            except Exception:
                errors[futures[future]]=traceback.format_exc()
                print(errors[futures[future]],file=sys.stderr,flush=True)
    summary=dict(status="failed" if errors else "accepted",binding=identity,errors=errors,
                 expected=[r["token"] for r in sample],receipts={r["token"]:digest(root/(r["token"]+".json"))
                     for r in sample if r["token"] not in errors})
    save(root/f"rank-{args.shard}-of-{args.shards}.json",summary)
    if errors:raise SystemExit(2)


if __name__=="__main__":main()
