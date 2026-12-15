"""Drain, borrow, and return the four authorized NAVSIM nodes."""

import argparse
from datetime import datetime, timezone
import errno
import fcntl
import json
from pathlib import Path
import subprocess
from time import sleep

from contract import WORK, read, write
from dispatch import GROUP, POOL, QUEUE


PEER = Path("/mnt/yehr_workspace/compute-pool")
PEER_QUEUE = PEER / "pools/main"
LEDGER = WORK / "node-handoff/state.json"
ROSTER = ("dlc1jgcjkbbibjpw", "dlc1pk3lzf988kgb", "dlcee21hnmtvm4gb", "dlck7tiiz5wwidro")


def now():
    return datetime.now(timezone.utc)


def timestamp(value):
    return datetime.fromisoformat(value["time"])


def load(path):
    for attempt in range(4):
        try:
            return read(path)
        except OSError as error:
            if error.errno not in (errno.ESTALE, errno.EIO, errno.EAGAIN) or attempt == 3:
                raise
            sleep(attempt + 1)


def node_view(queue, ident):
    node = f"{ident}-master-0"
    root = queue / "nodes" / node
    hello = load(root / "HELLO.json")
    life = load(root / "LIVE.json")
    binding = load(queue / "bindings" / f"{node}.json")
    control = load(root / "CONTROL.json")
    if (life["session"], life["identity"]) != (hello["session"], hello["identity"]):
        raise RuntimeError(f"{queue}: worker identity changed on {ident}")
    if not 0 <= (now() - timestamp(life)).total_seconds() < 120:
        raise RuntimeError(f"{queue}: stale heartbeat on {ident}")
    if (life["instance_id"], hello["instance_id"], binding["instance_id"]) != (ident, ident, ident):
        raise RuntimeError(f"{queue}: unexpected DLC identity on {ident}")
    if (binding["status"], binding["fingerprint"], binding["shared_id"]) != (
            "BOUND", hello["fingerprint"], hello["shared_id"]):
        raise RuntimeError(f"{queue}: invalid preserved binding on {ident}")
    if len(set(hello["devices"])) != 16 or life.get("unresolved") or life["status"] == "RECOVERY_REQUIRED":
        raise RuntimeError(f"{queue}: device coverage or unresolved work on {ident}")
    return {"node": node, "session": hello["session"], "identity": hello["identity"],
            "status": life["status"], "time": life["time"], "control": control,
            "binding": binding, "tasks": [task["id"] for task in life["tasks"]],
            "fill": life["idle_fill"]["status"]}


def pair(ident, original=None):
    own, peer = node_view(QUEUE, ident), node_view(PEER_QUEUE, ident)
    if (own["binding"]["shared_id"] == peer["binding"]["shared_id"]
            or own["identity"]["pid"] == peer["identity"]["pid"]
            or any(own["identity"][key] != peer["identity"][key] for key in ("boot", "pid_namespace"))):
        raise RuntimeError(f"Expected separate pool workers on the same DLC Pod: {ident}")
    if original and any(view["session"] != original[key]["session"] or
                        view["binding"] != original[key]["binding"]
                        for key, view in (("own", own), ("peer", peer))):
        raise RuntimeError(f"An operator changed a worker or binding: {ident}")
    return own, peer


def command(root, queue, operation, node):
    result = subprocess.run(
        [root / "bin/pool", "--pool", queue, "node", operation, node],
        check=True, capture_output=True, text=True, timeout=25,
    )
    receipt = json.loads(result.stdout)
    if receipt["drain"] != (operation == "drain"):
        raise RuntimeError(f"Unexpected {operation} receipt on {node}")
    return receipt


def drained(view):
    return (view["control"]["drain"] and view["status"] == "DRAINED"
            and timestamp(view) >= timestamp(view["control"]) and not view["tasks"]
            and view["fill"] == "STOPPED")


def accepted(view):
    return (not view["control"]["drain"] and view["status"] in ("READY_IDLE", "COMPUTING")
            and timestamp(view) >= timestamp(view["control"]))


def unfinished(queue, roster):
    rows = {node: [] for node in roster}
    if not rows:
        return rows
    for claim in (queue / "claims").iterdir():
        owner = claim / "OWNER.json"
        if owner.is_file() and not (queue / "results" / (claim.name + ".json")).is_file():
            node = load(owner)["node"]
            if node in rows:
                rows[node].append(claim.name)
    return rows


def record(state, event, **details):
    state["updated"] = now().isoformat()
    write(LEDGER, state)
    print(state["updated"], event, details, flush=True)


def prepare():
    if LEDGER.exists():
        return load(LEDGER)
    state = {"status": "prepared", "group": GROUP, "nodes": {}}
    for ident in ROSTER:
        own, peer = pair(ident)
        if not drained(own) or not accepted(peer):
            raise RuntimeError(f"Unexpected starting ownership: {ident}")
        state["nodes"][ident] = {"own": own, "peer": peer, "peer_tasks": peer["tasks"], "phase": "ready"}
    record(state, "preflight_verified", job_ids=ROSTER)
    return state


def begin(state):
    for ident, row in state["nodes"].items():
        if row["phase"] != "ready":
            continue
        own, peer = pair(ident, row)
        if not drained(own) or peer["control"] != row["peer"]["control"]:
            raise RuntimeError(f"Ownership changed before drain: {ident}")
        row["peer_drain"] = command(PEER, PEER_QUEUE, "drain", own["node"])
        row["phase"] = "waiting_peer"
        record(state, "peer_drain_requested", job_id=ident, in_flight=row["peer_tasks"])
    if state["status"] == "prepared":
        state["status"] = "active"
        record(state, "four_nodes_registered")


def project_progress():
    activation = WORK / "recovery-active.json"
    recovered = activation.is_file() and load(activation)["status"] == "ready"
    staged = load(WORK / ("submission-r2.json" if recovered else "submission.json"))
    final = load(WORK / ("finalization-r2.json" if recovered else "finalization-submission.json"))["id"]
    if staged["group"] != GROUP or staged["status"] != "submitted":
        raise RuntimeError("NAVSIM submission changed")
    ids = [job["id"] for job in staged["jobs"]] + [final]
    retries_path = WORK / "recovery-r2/followup.json"
    if recovered and retries_path.is_file():
        retries = load(retries_path)
        if set(retries) - set(ids):
            raise RuntimeError("Unexpected NAVSIM follow-up identity")
        ids = [retries.get(ident, ident) for ident in ids]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Recovery aliases have duplicate queue IDs")
    complete, faults, active = [], [], []
    for ident in ids:
        receipt = QUEUE / "results" / f"{ident}.json"
        if receipt.exists():
            status = load(receipt)["status"]
            (complete if status == "COMPLETE" else faults).append(ident)
        elif (QUEUE / "invalid" / f"{ident}.json").exists():
            faults.append(ident)
        elif (QUEUE / "claims" / ident / "OWNER.json").exists():
            active.append(ident)
    return {"total": len(ids), "complete": len(complete), "faults": faults, "active": active}


def advance(state):
    nodes = state["nodes"]
    own_claims = unfinished(QUEUE, [row["own"]["node"] for row in nodes.values()
                                    if row["phase"] in ("waiting_peer", "returning")])
    peer_claims = unfinished(PEER_QUEUE, [row["peer"]["node"] for row in nodes.values()
                                         if row["phase"] == "waiting_peer"])
    project = project_progress()
    done = project["complete"] == project["total"]
    if done and load(WORK / "summary/summary.json")["status"] != "accepted":
        raise RuntimeError("Queue completed without an accepted NAVSIM summary")
    for ident, row in nodes.items():
        own, peer = pair(ident, row)
        if row["phase"] == "returned":
            if not drained(own) or peer["control"] != row["peer_accept"]:
                raise RuntimeError(f"Ownership changed after return: {ident}")
            continue
        if row["phase"] == "return_claimed":
            if peer["control"] != row["peer_accept"] or not drained(own):
                raise RuntimeError(f"Ownership changed while confirming return: {ident}")
            if accepted(peer):
                row["phase"] = "returned"
                record(state, "peer_accept_confirmed", job_id=ident, peer_status=peer["status"])
            continue
        if peer["control"] != row["peer_drain"]:
            raise RuntimeError(f"Peer drain was changed by another operator: {ident}")
        if row["phase"] == "waiting_peer":
            detected = sorted(set(row["peer_tasks"]) | set(peer["tasks"]) | set(peer_claims[peer["node"]]))
            if detected != sorted(row["peer_tasks"]):
                row["peer_tasks"] = detected
                record(state, "peer_tasks_recorded", job_id=ident, in_flight=detected)
            if not drained(own):
                if own["control"] != row.get("own_wait_drain") or own["status"] != "DRAINING":
                    raise RuntimeError(f"Local worker became available early: {ident}")
                continue
            if not drained(peer) or peer_claims[peer["node"]]:
                continue
            auxiliary = PEER_QUEUE / "nodes" / peer["node"] / "concurrent_fill" / "STATUS.json"
            if auxiliary.is_file() and load(auxiliary)["status"] != "STOPPED":
                continue
            for task in row["peer_tasks"]:
                result = PEER_QUEUE / "results" / f"{task}.json"
                if not result.is_file():
                    raise RuntimeError(f"Peer drained without final receipt: {task}")
                if load(result)["status"] != "COMPLETE":
                    raise RuntimeError(f"Peer task ended abnormally: {task}")
            if own_claims[own["node"]]:
                raise RuntimeError(f"Unexpected local claim before handoff: {ident}")
            if not done:
                row["own_accept"] = command(POOL, QUEUE, "accept", own["node"])
                row["phase"] = "borrowed"
                record(state, "local_accept_requested", job_id=ident, finished=detected)
                continue
            row["phase"] = "returning"
            row["own_drain"] = own["control"]
            record(state, "local_work_already_complete", job_id=ident)
        if row["phase"] == "borrowed":
            if own["control"] != row["own_accept"] or not drained(peer):
                raise RuntimeError(f"Unexpected local or peer scheduling control: {ident}")
            if done:
                row["own_drain"] = command(POOL, QUEUE, "drain", own["node"])
                row["phase"] = "returning"
                record(state, "local_drain_requested", job_id=ident)
            continue
        if row["phase"] == "returning":
            if own["control"] != row["own_drain"] or not drained(peer):
                raise RuntimeError(f"Unexpected ownership while returning: {ident}")
            if drained(own) and not own_claims[own["node"]]:
                row["peer_accept"] = command(PEER, PEER_QUEUE, "accept", peer["node"])
                row["phase"] = "return_claimed"
                record(state, "peer_accept_requested", job_id=ident)
    return project


def supervise(once):
    state = prepare()
    if state["status"] == "completed":
        return
    begin(state)
    while True:
        try:
            project = advance(state)
        except (RuntimeError, OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
            state["last_error"] = str(error)
            record(state, "handoff_requires_attention", error=state["last_error"])
            raise
        state.pop("last_error", None)
        state["progress"] = project
        state["checked"] = now().isoformat()
        if all(row["phase"] == "returned" for row in state["nodes"].values()):
            state["status"] = "completed"
            record(state, "all_nodes_returned", project=project)
            return
        if project["faults"]:
            record(state, "navsim_requires_recovery", faults=project["faults"])
            raise RuntimeError("Investigate the named NAVSIM jobs before continuing")
        write(LEDGER, state)
        if once:
            print(project, flush=True)
            return
        sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("The authorized handoff is already being supervised") from error
        supervise(args.once)


if __name__ == "__main__":
    main()
