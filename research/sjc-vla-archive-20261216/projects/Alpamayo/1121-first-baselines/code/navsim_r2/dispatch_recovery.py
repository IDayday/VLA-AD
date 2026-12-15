"""Replace unclaimed NAVSIM jobs after the transient CPFS progress-read failure."""

import fcntl
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

from contract import DATA, NAVHARD, PROJECT, TASK, V1_RUN, V2, V2_RUN, WORK, read, write


CODE = Path(__file__).parent
sys.path[:0] = [str(CODE.parent / "navsim"), str(PROJECT.parent / "compute-pool")]
from handoff import LEDGER, PEER_QUEUE, POOL, QUEUE, command, drained, load, now, pair, record, timestamp
from dispatch import GROUP
from poollib.common import atomic


REPAIR = WORK / "recovery-r2"
ARMED = WORK / "recovery-active.json"
MANIFEST = WORK / "submission-r2.json"
FINAL = WORK / "finalization-r2.json"
HASHED = (
    *(CODE / f"{name}.py" for name in ("contract", "launch", "infer", "score")),
    TASK / "code/hugsim/actor.py", TASK / "code/hugsim/common.py", PROJECT / "env.sh",
    PROJECT / "bin/with-team-weights-readonly", V1_RUN / "inputs/binding.json",
    V1_RUN / "runtime/navsim/evaluate/pdm_score.py", V2 / "navsim/evaluate/pdm_score.py",
)


def queue_status(task):
    receipt = QUEUE / "results" / f"{task}.json"
    if receipt.exists():
        return load(receipt)["status"]
    if (QUEUE / "claims" / task).exists():
        return "CLAIMED"
    invalid = QUEUE / "invalid" / f"{task}.json"
    return "INVALID" if invalid.exists() else "QUEUED"


def submit_task(item, argv, hashes, stall):
    required = [*item["required"], f"{ARMED}=ready"]
    options = [
        *(arg for item_id in item["after"] for arg in ("--after", item_id)),
        *(arg for condition in required for arg in ("--require-status", condition)),
        *(arg for path in hashes for arg in ("--code", str(path))),
    ]
    result = subprocess.run([
        POOL / "bin/pool", "submit", "--id", item["id"], "--group", GROUP,
        "--gpus", str(item["gpus"]), "--cpus", str(item["cpus"]), "--mem-gb", str(item["mem_gb"]),
        "--priority", str(item["priority"]), "--stall-seconds", str(stall), "--cwd", TASK,
        "--require-path", "/dev/shm/alpamayo-1121-pool-eligible",
        "--require-path", str(DATA), "--require-path", str(NAVHARD), *options, "--", *argv,
    ], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{item['id']}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def submit_shard(item):
    return submit_task(item, ["bash", CODE / "run.sh", item["mode"], item["plan"],
                              item["output"], "--task-id", item["id"]],
                       [*HASHED, Path(item["plan"])], 1800)


def hold_local(state):
    for ident, row in state["nodes"].items():
        own, peer = pair(ident, row)
        if row["phase"] != "borrowed" or own["control"] != row["own_accept"] or not drained(peer):
            raise RuntimeError(f"Unexpected pool ownership; cannot pause new local claims: {ident}")
    receipts = {}
    for ident, row in state["nodes"].items():
        receipts[ident] = command(POOL, QUEUE, "drain", row["own"]["node"])
        write(REPAIR / "local-drains.json", receipts)
    for _ in range(40):
        views = {ident: pair(ident, row) for ident, row in state["nodes"].items()}
        if all(own["control"] == receipts[ident] and own["status"] in ("DRAINING", "DRAINED")
               and timestamp(own) >= timestamp(receipts[ident]) and drained(peer)
               for ident, (own, peer) in views.items()):
            print("Four workers acknowledged the local hold; current tasks are preserved", flush=True)
            return receipts
        sleep(3)
    raise RuntimeError("Workers did not acknowledge the hold")


def supersede(ident, replacement):
    if queue_status(ident) != "QUEUED":
        raise RuntimeError(f"Expected an unclaimed queue task: {ident}")
    atomic(QUEUE / "invalid" / f"{ident}.json",
           {"status": "INVALID", "time": now().isoformat(), "task": ident,
            "error": "Superseded before claim by the CPFS-resilient attempt.", "replacement": replacement},
           exclusive=True)


def recovered_selection(old_jobs):
    replacement = {}
    selection = []
    for old in old_jobs:
        ident = old["id"]
        status = queue_status(ident)
        if status in ("CLAIMED", "COMPLETE"):
            if status == "COMPLETE":
                marker, expected = ("INFERRED.json", "inferred") if old["mode"] == "infer" else ("ACCEPTED.json", "accepted")
                if load(Path(old["output"]) / marker)["status"] != expected:
                    raise RuntimeError(f"Original launch lacks its scientific receipt: {ident}")
            selection.append(old)
            continue
        if old["mode"] == "gate" or status not in ("QUEUED", "FAILED", "INVALID"):
            raise RuntimeError(f"Unexpected initial task state: {ident}: {status}")
        current = dict(old, id=ident + "-r2")
        if old["mode"] == "infer":
            current.update(cpus=64, after=old["after"][:1])
        else:
            current["after"] = []
        replacement[ident] = (status, current)
        selection.append(current)
    return selection, replacement


def submit_final(scores):
    conditions = [f"{Path(row['output']) / 'ACCEPTED.json'}=accepted" for row in scores]
    conditions.append(f"{WORK / 'dsw/navhard-group-acceptance.json'}=accepted")
    item = {"id": "alpa1121-navsim-finalize-r2", "after": [], "required": conditions,
            "gpus": 0, "cpus": 8, "mem_gb": 64, "priority": 0}
    hashes = [CODE / "contract.py", CODE / "aggregate.py", CODE / "score.py",
              TASK / "code/campaign.py", TASK / "code/render_report.py", PROJECT / "env.sh",
              MANIFEST, WORK / "provenance.json",
              V2 / "navsim/planning/script/run_pdm_score_one_stage.py",
              V2 / "navsim/planning/script/run_pdm_score.py", V2_RUN / "frozen_code/r035/nv2_fast_ec.py"]
    return submit_task(item, ["bash", CODE / "finalize.sh"], hashes, 7200)


def main():
    with LEDGER.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = load(LEDGER)
        if not state["progress"]["faults"] or MANIFEST.exists() or ARMED.exists():
            raise RuntimeError("Expected a first recovery from an actual NAVSIM failure")
        if load(REPAIR / "parity/ACCEPTED.json")["status"] != "accepted":
            raise RuntimeError("Recovery must retain the original DSW scoring outputs")
        holds = hold_local(state)
        original = load(WORK / "submission.json")
        old_final = load(WORK / "finalization-submission.json")["id"]
        selected, replaced = recovered_selection(original["jobs"])
        write(REPAIR / "replacement-map.json", {old: {"status": status, "replacement": new["id"]}
                                               for old, (status, new) in replaced.items()})
        for old, (status, new) in replaced.items():
            if status == "QUEUED":
                supersede(old, new["id"])
            elif new["mode"] == "infer":
                evidence = Path(new["output"]) / "execution.json"
                if evidence.exists():
                    write(REPAIR / f"{old}-execution.json", load(evidence))
            submit_shard(new)
        supersede(old_final, "alpa1121-navsim-finalize-r2")
        write(MANIFEST, {"status": "submitted", "group": GROUP, "jobs": selected, "created": now().isoformat()})
        scores = [item for item in selected if item["mode"] == "score"]
        if len(scores) != 62 or len(selected) != 128:
            raise RuntimeError("Recovery lost a logical shard")
        write(FINAL, submit_final(scores))
        write(ARMED, {"status": "ready", "time": now().isoformat(), "manifest": str(MANIFEST)})
        for ident, row in state["nodes"].items():
            own, peer = pair(ident, row)
            if own["control"] != holds[ident] or not drained(peer):
                raise RuntimeError(f"Pool ownership changed while staging replacements: {ident}")
            row["own_accept"] = command(POOL, QUEUE, "accept", row["own"]["node"])
        state["progress"] = {"total": 129, "complete": 0, "active": [], "faults": []}
        state.pop("last_error", None)
        state["checked"] = now().isoformat()
        record(state, "recovery_r2_admitted", replaced=len(replaced), manifest=str(MANIFEST))


if __name__ == "__main__":
    main()
