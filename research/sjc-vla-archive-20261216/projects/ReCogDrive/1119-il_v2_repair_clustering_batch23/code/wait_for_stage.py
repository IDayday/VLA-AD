"""Foreground, resumable wait for B23 events that need the experiment owner."""
import datetime as dt
import errno
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
POOL = Path("/mnt/workspace/compute-pool/pools/main")
STATE = ROOT / "resources/STAGE_WATCH_V1.json"
KNOWN_RECOVERED = {
    "b23_s0_ward_k32_shard0_v1",
    "b23_s0_average_k32_shard0_v1",
}


def read(path, missing=None):
    for attempt in range(6):
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            return missing
        except (OSError, json.JSONDecodeError) as error:
            if isinstance(error, OSError) and error.errno not in (errno.EIO, errno.ESTALE, errno.EAGAIN):
                raise
            if attempt == 5:
                raise
            time.sleep(.2 * (attempt + 1))


def commit(events, seen):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "time": stamp(), "seen": sorted(seen), "last_events": events,
        "status": "WAITING" if not events else "EVENT",
    }, indent=2) + "\n")
    tmp.replace(STATE)


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def age(d, field="time"):
    return time.time() - dt.datetime.fromisoformat(d[field]).timestamp()


def main():
    seen = set(read(STATE, {}).get("seen", []))
    nodes = [r["node"] for r in read(ROOT / "resources/NODE_PREFLIGHT_V2.json")["rows"]]
    commit([], seen)
    while True:
        events = []

        def add(identity, **evidence):
            if identity not in seen:
                seen.add(identity)
                events.append(dict(event=identity, **evidence))

        for node in nodes:
            heart = read(POOL / "nodes" / node / "LIVE.json")
            if heart and (age(heart) > 240 or heart["status"] in ("WORKER_FAILED", "STOPPED")):
                add(f"node_needs_attention:{node}", state=heart["status"], age=round(age(heart)))
            metric = read(ROOT / "resources/utilization_observer_v1" /
                          node.removesuffix("-master-0") / "STATE.json")
            if metric and time.time() - metric.get("last_success_epoch", time.time()) > 600:
                add(f"utilization_stale:{node}:{metric.get('as_of')}", measured_until=metric.get("as_of"))
            elif metric and metric.get("average_percent") is not None:
                for target in (75,80):
                    if metric["average_percent"] >= target:
                        add(f"utilization_target:{node}:{target}",
                            lower_bound=metric["average_percent"], measuring_until=metric.get("as_of"))


        for task in sorted((POOL / "tasks").glob("b23_*.json")):
            identity = task.stem
            if identity.startswith("b23_node_probe_") or identity.startswith("b23_feedback_gate_") or identity == "b23_s0_isolated_real16_v2":
                continue
            receipt = read(POOL / "results" / task.name)
            if receipt:
                obsolete_gate = identity.startswith("b23_microbatch_check_") and identity.endswith("_v1")
                if identity not in KNOWN_RECOVERED and not (obsolete_gate and receipt["status"]=="FAILED"):
                    add(f"terminal:{identity}", status=receipt["status"],
                        node=receipt.get("node"), returncode=receipt.get("returncode"),
                        receipt=str(POOL / "results" / task.name))
                continue
            invalid = read(POOL / "invalid" / task.name)
            if invalid:
                add(f"invalid:{identity}", result=invalid)
                continue
            if not (POOL / "claims" / identity).exists():
                continue
            started = read(POOL / "claims" / identity / "STARTED.json")
            if not started:
                continue
            progress = read(POOL / "claims" / identity / "PROGRESS.json")
            if progress and age(progress, "advanced_at") > 1200:
                add(f"stalled:{identity}", progress=progress)
            if identity.startswith("b23_s0_") and progress and progress["completed"] > 0 and age(started) >= 300:
                add(f"early_feedback:{identity}", progress=progress)
            if "_A_v" in identity and progress and progress["completed"] > 0 and age(started) >= 300:
                add(f"early_training:{identity}", progress=progress)

        final = ROOT / "acceptance/COMPLETE.json"
        if final.is_file():
            add("batch_complete", receipt=str(final))
        if events:
            commit(events, seen)
            print(json.dumps(dict(time=stamp(), events=events), ensure_ascii=False), flush=True)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
