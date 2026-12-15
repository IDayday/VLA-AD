"""Freeze NAVSIM populations and submit gates and gated formal work to our pool."""

import argparse
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

from contract import DATA, MODELS, NAVHARD, PROJECT, SEEDS, TASK, V1_RUN, V2, WORK, navhard_population, population, read, write


CODE = Path(__file__).parent
POOL = PROJECT.parent / "compute-pool"
QUEUE = POOL / "pools/main"
GROUP = "alpamayo-1121-navsim"
GENERATION = "v1"
RANKS = 16
SHARD_LIMIT = 4096
PRIORITY = 0
HASHED = (
    *(CODE / name for name in ("run.sh", "launch.py", "contract.py", "infer.py", "score.py")),
    TASK / "code/hugsim/actor.py", TASK / "code/hugsim/common.py", PROJECT / "env.sh",
    PROJECT / "bin/with-team-weights-readonly", V1_RUN / "inputs/binding.json",
    V1_RUN / "runtime/navsim/evaluate/pdm_score.py", V2 / "navsim/evaluate/pdm_score.py",
)


def freeze(path, payload):
    if path.exists():
        if read(path) != json.loads(json.dumps(payload)):
            raise ValueError(f"Existing plan differs: {path}")
    else:
        write(path, payload)


def preview(reference, cases, *, navhard):
    matched = {row["token"]: row for row in cases}
    chosen = [matched[row["token"]] for row in reference]
    taken = {row["token"] for row in chosen}
    if navhard:
        for synthetic in (False, True):
            need = RANKS - sum(row["synthetic"] == synthetic for row in chosen)
            others = [r for r in cases if r["synthetic"] == synthetic and r["token"] not in taken]
            chosen.extend(others[i * len(others) // need] for i in range(need))
    else:
        others = [r for r in cases if r["token"] not in taken]
        need = 2 * RANKS - len(chosen)
        chosen.extend(others[i * len(others) // need] for i in range(need))
    if len({r["token"] for r in chosen}) != 2 * RANKS:
        raise ValueError("Invalid real input coverage for 16-PPU acceptance")
    return chosen


def job(ident, mode, plan, out, *, after=(), required=()):
    cpu_only = mode == "score"
    return {
        "id": ident, "mode": mode, "plan": str(plan), "output": str(out),
        "after": list(after), "required": [f"{p}={status}" for p, status in required],
        "gpus": 0 if cpu_only else RANKS, "cpus": 32 if cpu_only else 96,
        "mem_gb": 96 if cpu_only else 256, "priority": PRIORITY,
    }


def prepare(gates_only):
    data = dict(population())
    data["NAVHARD"] = navhard_population()
    jobs, gates, test = [], {}, {model: [] for model in MODELS}
    for model in MODELS:
        for scope in ("single", "navhard"):
            hard = scope == "navhard"
            ident = f"alpa1121-navsim-{model}-gate-{scope}-{GENERATION}"
            root = WORK / "gates" / ident
            plan = root / "plan.json"
            key = f"{model}.navhard" if hard else model
            ref = WORK / "dsw" / f"{key}.plan.json"
            source = data["NAVHARD"] if hard else data["TEST"] + data["TRAIN"] + data["TUNE"]
            cases = preview(read(ref)["cases"], source, navhard=hard)
            freeze(plan, {"id": ident, "model": model, "split": "NAVHARD" if hard else "GATE",
                          "cases": cases, "ranks": RANKS, "seeds": SEEDS, "reference": key})
            jobs.append(job(ident, "gate", plan, root, required=[(WORK / "dsw" / f"{scope}-acceptance.json", "accepted")]))
            gates[model, scope] = (ident, root / "ACCEPTED.json")
    if gates_only:
        return jobs
    for split in ("TEST", "NAVHARD", "TRAIN", "TUNE"):
        rows = data[split]
        n = (len(rows) + SHARD_LIMIT - 1) // SHARD_LIMIT
        for model in MODELS:
            gate, receipt = gates[model, "navhard" if split == "NAVHARD" else "single"]
            for index in range(n):
                ident = f"alpa1121-navsim-{model}-{split.lower()}-{index:03d}-{GENERATION}"
                root = WORK / "formal" / ident
                plan = root / "plan.json"
                cases = rows[index * len(rows) // n:(index + 1) * len(rows) // n]
                if len(cases) < RANKS:
                    raise ValueError(f"Shard {ident} would underfill its PPU allocation")
                freeze(plan, {"id": ident, "model": model, "split": split,
                              "cases": cases, "ranks": RANKS, "seeds": SEEDS})
                prior = test[model] if split in ("TRAIN", "TUNE") else []
                jobs.append(job(ident, "infer", plan, root, after=[gate, *[item[0] for item in prior]],
                                required=[(receipt, "accepted"), *[(p, "accepted") for _, p in prior]]))
                score_id = ident + "-score"
                jobs.append(job(score_id, "score", plan, root, after=[ident],
                                required=[(root / "INFERRED.json", "inferred")]))
                if split == "TEST":
                    test[model].append((score_id, root / "ACCEPTED.json"))
    return jobs


def submit(item):
    definition = QUEUE / "tasks" / (item["id"] + ".json")
    if definition.exists():
        existing = read(definition)
        if (existing["group"], existing["priority"], existing["after"]) != (GROUP, PRIORITY, item["after"]):
            raise ValueError(f"Queue has a conflicting task identity: {item['id']}")
        return
    anchors = [*HASHED, Path(item["plan"])]
    if item["mode"] == "gate":
        anchors += [WORK / "dsw" / f"{read(item['plan'])['reference']}.plan.json"]
    scopes = [
        *(arg for name in item["after"] for arg in ("--after", name)),
        *(arg for status in item["required"] for arg in ("--require-status", status)),
        *(arg for path in anchors for arg in ("--code", str(path))),
    ]
    subprocess.run([
        POOL / "bin/pool", "submit", "--id", item["id"], "--group", GROUP,
        "--gpus", str(item["gpus"]), "--cpus", str(item["cpus"]), "--mem-gb", str(item["mem_gb"]),
        "--priority", str(item["priority"]), "--stall-seconds", "1800", "--cwd", TASK,
        "--require-path", "/dev/shm/alpamayo-1121-pool-eligible",
        "--require-path", str(DATA), "--require-path", str(NAVHARD),
        *scopes, "--", "bash", CODE / "run.sh", item["mode"], item["plan"], item["output"],
    ], check=True, capture_output=True, text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true", help="Register prepared jobs in this workspace's pool")
    parser.add_argument("--gates-only", action="store_true")
    args = parser.parse_args()
    jobs = prepare(args.gates_only)
    target = WORK / ("gates-submission.json" if args.gates_only else "submission.json")
    previous = read(target) if target.exists() else None
    if previous and previous["jobs"] != jobs:
        raise ValueError(f"Existing dispatch manifest differs: {target}")
    already_submitted = previous is not None and previous["status"] == "submitted"
    if previous is None:
        write(target, {"group": GROUP, "jobs": jobs, "status": "prepared"})
    if args.submit:
        for item in jobs:
            try:
                submit(item)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"{item['id']}: {exc.stderr.strip()}") from exc
        if not already_submitted:
            write(target, {"group": GROUP, "jobs": jobs, "status": "submitted",
                           "updated_utc": datetime.now(timezone.utc).isoformat()})
    print(f"{len(jobs)} jobs, priority {PRIORITY}, {target}", flush=True)


if __name__ == "__main__":
    main()
