"""Incremental, restartable interaction bank. Never modify the previous banks."""

from reserve19 import *
import fcntl
import traceback
from datetime import datetime, timezone

OUT = DIR / "interaction_bank"
SCHEMA = "interaction-19.1"


def metrics(q):
    stats = Counter(processed=1)
    if not q["active"]:
        return stats
    labels = q["labels"]
    stats.update(active=1, labels=len(labels), moving=int(q["moving"]), with_labels=int(bool(labels)))
    for l in labels:
        assert l["lead"] == q["actor"] and l["action"] in {"follow", "pass", "divert"}
        assert l["error"] <= 1e-6 and l["gap"] >= 0.1 and all(l["raw"][j] == 1 for j in [0, 1, 2, 3, 5])
        assert (l["grade"] == "strict") == (l["action"] == "follow")
        assert l["action"] != "divert" or l["counterfactual"]
        stats[l["grade"]] += 1
    for part in ["old", "joint", "all"]:
        for name in ("choice", "nominal", "paced", "both", "blocked", "traffic_choice", "gap_pair"):
            stats[part + "_" + name] += int(q[part][name])
    assert q["all"]["paced"] <= q["all"]["nominal"] <= q["all"]["choice"]
    return stats


def solve(i):
    for attempt in range(3):
        try:
            q = None
            if i in audited:
                f = audited[i] / (str(i) + ".json.gz")
                if f.is_file():
                    a = json.loads(gzip.decompress(report.read(f)))
                    if not a["active"] or a["prior_reproduced"]:
                        q = a
            if q is None:
                q = complete(i)
            assert old.rows[i]["token"] == q["token"] and i == q["row"]
            stats = metrics(q)
            if q["active"]:
                q["schema"] = SCHEMA
                dest = OUT / "data" / f"{i // 512:04d}"
                dest.mkdir(parents=True, exist_ok=True)
                write(q, dest)
            return i, stats, None
        except Exception:
            if attempt == 2:
                return i, {}, traceback.format_exc()
            time.sleep(1.5)


def main():
    global audited
    assert __debug__ and not os.getenv("STAGE")
    OUT.mkdir(exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        src = PREV / "expansion/selected.json"
        ids = json.loads(report.read(src))
        assert len(ids) == len(set(ids)) == 11993
        n = int(os.getenv("TRAFFIC_WORKERS", "4"))
        assert n >= 1
        version = OUT / "version"
        if not version.exists():
            atomic_write(version, SCHEMA.encode())
        assert report.read(version) == SCHEMA.encode()
        total = Counter()
        errors = 0
        pending = set(ids)
        events = OUT / "events.jsonl"
        if events.exists():
            lines = report.read(events)
            if lines and not lines.endswith(b"\n"):
                lines = lines[: lines.rfind(b"\n") + 1]
                atomic_write(events, lines)
            for line in lines.splitlines():
                i, stats = json.loads(line)
                pending.remove(i)
                total.update(stats)

        def status(mode):
            d = dict(
                schema=SCHEMA,
                utc=datetime.now(timezone.utc).isoformat(),
                phase=mode,
                workers=n,
                source=103288,
                queue=len(ids),
                errors=errors,
                **total,
            )
            atomic_write(OUT / "status.json", encode(d))
            print(d, flush=True)

        if (OUT / "STOP").exists():
            status("paused")
            return
        status("loading")
        load19()
        audited = {
            i: DIR / f for k, f in [("dev", "testpaced"), ("hold", "checkpaced")] for i in selected(k)
        }
        assert len(old.rows) == 103288
        with (
            mp.get_context("fork").Pool(n, initializer=init, maxtasksperchild=200) as pool,
            events.open("ab", buffering=0) as ledger,
        ):
            tick = time.monotonic()
            status("solving")
            for i, stats, err in pool.imap_unordered(solve, [i for i in ids if i in pending]):
                if err:
                    errors += 1
                    print(i, err, flush=True)
                    if errors >= 5:
                        status("review")
                        return
                else:
                    ledger.write(encode([i, stats]) + b"\n")
                    total.update(stats)
                    pending.remove(i)
                if total["processed"] in (1, 20, 100) or time.monotonic() - tick >= 25:
                    status("solving")
                    tick = time.monotonic()
                if (OUT / "STOP").exists():
                    status("paused")
                    return
        assert len(pending) == errors and total["processed"] + errors == len(ids)
        status("review" if errors else "complete")


if __name__ == "__main__":
    main()
