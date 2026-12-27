"""Persistent export/commit/push of execution records at fixed milestones only.

Run on the coordinator with --runtime pointing to the private parent of a/ and b/.
Never opens weights, per-scene simulator outputs, or historical verification tools.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from emit32 import compressed, export, live_progress
from queue32 import read_progress, save

BRANCH = "research/recogdrive-experiments"
MILESTONES = (200, 6650, 13300, 19950, 26600)


def publish(args, stage):
    repo = Path(__file__).resolve().parents[3]
    results = repo/"research/recogdrive-pareto/noisemap32-results"
    results.mkdir(parents=True,exist_ok=True)
    table = []
    complete = True
    seen = set()
    states = {}
    for node in ("a","b"):
        root = args.runtime/node/"seed901931"
        state = read_progress(root/"queue.json")
        states[node] = state
        for arm in state.get("arms",[]):
            now = live_progress(root/"training"/arm)
            step = now.get("step",0)
            status = "completed" if state.get("finished",{}).get(arm)==0 else (
                "running" if arm in state.get("running",{}) else "retry pending")
            table.append((arm,node,status,step,now.get("training_scores",0),now.get("optimizer_steps",0)))
            for milestone in MILESTONES:
                if step >= milestone:
                    seen.add(f"{arm}:{milestone}")
        if state.get("running") or not all(arm in state.get("finished",{}) for arm in state.get("arms",[])):
            complete = False
        expected = 2+21*len(state.get("arms",[]))
        evals = [k for k,v in state.get("finished",{}).items() if "/" in k and v == 0]
        seen.update("eval/"+node+"/"+key for key in evals)
        if len(evals) != expected:
            complete = False
    if complete and len(table)==6:
        seen.add("all-evaluations-finished")
    prior = read_progress(args.runtime/"published.json")
    new = seen-set(prior.get("milestones",[]))
    if not stage and not new:
        return False
    for node in ("a","b"):
        root = args.runtime/node/"seed901931"
        dest = results/"data"/("node-"+node)
        export(root,dest/"seed901931")
        telemetry = args.runtime/node/"device-telemetry.jsonl"
        if telemetry.exists():
            compressed(telemetry,dest/"devices.jsonl.gz")
        sample = args.runtime/node/"util-v4-90s.json"
        if sample.exists():
            save(dest/"util-v4-90s.json",read_progress(sample))
            compressed(sample.with_suffix(".jsonl"),dest/"util-v4-90s.jsonl.gz")
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    lines = ["# R32 execution record", "",f"Coordinator UTC: {stamp}", "",
             "Seed 901931. Six arms, each 20 epochs / 26,600 sampled batches / 27,238,400 training feedback calls. A uses two optimizer updates per sampled batch; B–F use one.", "",
             "Two allocated nodes, each with 16 PPU devices, 176 usable CPU cores and 1,843,396,608 kB MemTotal. Node a runs B/F/D; node b runs A/E/C. Each arm uses four devices. Four devices per node are reserved for independent evaluation. Simulator and reader concurrency are recorded in each arm's exported runtime metadata. Separate output roots and queue writers; cache counts run on node a.", "",
             "| Arm | Node | State | Completed sampled batches | Training feedback calls | Optimizer steps |",
             "|---|---|---|---:|---:|---:|"]
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in sorted(table))
    lines += ["", "Training progress comes directly from completed batch records. Feedback totals count sampled trajectories once, including A's two sweeps. Evaluation logical/actual/reused calls and fixed sums are exported separately for each panel.", "",
              "Original D0 epoch200, per-token VLM features, intent design and NAVSIM caches are reused directly. No SFT, dataset generation, historical file verification, result analysis, ranking or score-based scheduling is performed. Model weights, per-frame outputs and private paths are excluded.", "",
              "Raw per-device utilization/memory/power observations are in each node's devices.jsonl.gz. The requested utilization target is 70% per card; observations are retained without claiming every card meets it. Node clock timestamps are retained as observed; batch durations use monotonic clocks.", "",
              "All six arms use one shared execution-profile.json. The original effective batch is 4 ranks × microbatch 2 × accumulation 8 = 64 scenes. Throughput v2 uses 4 × 8 × 2 = 64; v3/v4 use 4 × 16 × 1 = 64. The original cosine learning-rate schedule, AdamW settings, seeds, noise keys, algorithms and 20-epoch budget remain fixed. Per-arm runtime metadata records actual activation steps, workers and retained previous settings.", "",
              "Runtime optimizations include packed gradient communication, retaining GPU inputs between rollout and backward, parallel per-token feature reads and additional independent CPU simulator workers. Training workers may use the existing equivalent array state conversion and disjoint-envelope map pruning; evaluation retains the original simulator path. Evaluation may partition existing panel rows across two processes on the same device, retaining one-scene/one-trajectory calls, fixed keys and the original full-panel sums and denominators.", "",
              "V4 additionally stages only the next batch's inputs on CPU and uses the existing sharing.transform prediction operations for the actor and frozen reference. R32 does not consume the original forward's per-layer CoT diagnostic scalars; omitting those diagnostic updates avoids repeated device-to-host synchronization. CUDA graph replay remains disabled. New execution-profile versions request a saved-batch reload; the 75 worker exit code is an intentional reload, although torchrun reports it as launcher exit code 1.", "",
              "Read-only CPU prefetch warms existing feature pages. Saved-boundary handoffs preserve weights and optimizer state; their counters are recorded in technical.json. No completed batch is deliberately discarded. A supervisor resumes the same private output root, and the publication daemon continues fixed milestone commits. Raw hardware observations include transition periods and idle evaluation devices; those periods must not be presented as sustained training utilization.", "",
              "Technical records are in technical.json. Initial environment setup succeeded on both nodes. The coordinator observed transient shared-filesystem OSError errno 116 during publication; publication retries continued and training remained active. Bounded retries for transient I/O are now included in the R32 entry code. Subsequent process failures are recorded with exit codes and retry state. No other research job is stopped."]
    (results/"RUN.md").write_text("\n".join(lines)+"\n")
    technical = dict(time=stamp,stage=stage or sorted(new),notes=read_progress(args.runtime/"technical-notes.json"),nodes={n:dict(
        arms=s.get("arms",[]),running=list(s.get("running",{})),finished=s.get("finished",{}),
        failures=s.get("failures",{}),prefetch=read_progress(args.runtime/n/"prefetch-progress.json"),
        initial_handoff=read_progress(args.runtime/n/"handoff-progress.json"),
        v3_handoff=read_progress(args.runtime/n/"handoff-v3-progress.json"))
        for n,s in states.items()})
    save(results/"technical.json",technical)
    perf = read_progress(args.runtime/"performance-observations.json")
    if perf:
        save(results/"performance.json",perf)
    env = dict(os.environ,GIT_AUTHOR_NAME="Codex",GIT_AUTHOR_EMAIL="codex@openai.com",
               GIT_COMMITTER_NAME="Codex",GIT_COMMITTER_EMAIL="codex@openai.com")
    def git(*cmd):
        return subprocess.run(["git",*cmd],cwd=repo,env=env,check=True)
    git("add","research/recogdrive-pareto/noisemap32-dial")
    git("add","-f","research/recogdrive-pareto/noisemap32-results")
    label = stage or ", ".join(sorted(new))
    changes = subprocess.run(["git","diff","--cached","--quiet"],cwd=repo)
    if changes.returncode:
        git("commit","-m","R32 execution progress: "+label)
    try:
        git("push",args.remote,"HEAD:"+BRANCH)
    except subprocess.CalledProcessError:
        git("fetch",args.remote,BRANCH)
        git("merge","--no-edit","FETCH_HEAD")
        git("push",args.remote,"HEAD:"+BRANCH)
    save(args.runtime/"published.json",dict(time=stamp,milestones=sorted(seen)))
    return complete


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--remote",default="origin")
    p.add_argument("--stage")
    p.add_argument("--once",action="store_true")
    a = p.parse_args()
    with (a.runtime/"publisher.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                complete = publish(a,a.stage)
                a.stage = None
                if a.once or complete:
                    break
            except Exception as exc:
                print(type(exc).__name__,str(exc),flush=True)
                if a.once:
                    raise
            time.sleep(30)
