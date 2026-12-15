"""Submit two real 16-PPU gates and the corresponding formal shards."""

from pathlib import Path
import subprocess

from text_paths import COUNTS, GROUP, MODEL, NODES, PROJECT, SEED, SOURCE, WORK, freeze, read


CODE = Path(__file__).parent
POOL = PROJECT.parent / "compute-pool/bin/pool"
SDK = PROJECT / "public/tools/alpamayo2-edge/src/alpamayo2_edge/models"
DRIVER = PROJECT / "public/alpasim/src/driver/src/alpasim_driver/models/alpamayo2_edge_model.py"


def submit(item, gate_receipt):
    ident, node, kind = (item[key] for key in ("id", "job_id", "kind"))
    queue = POOL.parent.parent / "pools/main/tasks" / f"{ident}.json"
    if queue.exists():
        old = read(queue)
        if old["id"] != ident or old["group"] != GROUP or old["resources"]["gpus"] != 16:
            raise ValueError(f"Conflicting immutable task identity: {ident}")
        return
    anchors = [Path(item["plan"]), CODE / "text_paths.py", CODE / "launch.py", CODE / "replay.py",
               SOURCE / "code/navsim_r2/infer.py", SOURCE / "code/navsim_r2/contract.py",
               SOURCE / "code/hugsim/actor.py", SOURCE / "code/hugsim/common.py",
               SOURCE / "config/edge/driver-config.yaml", SDK / "alpamayo2_edge.py",
               SDK / "expert_utils.py", SDK / "token_utils.py", DRIVER, PROJECT / "env.sh"]
    requirements = [arg for p in anchors for arg in ("--code", str(p))]
    if kind == "formal":
        requirements.extend(["--after", item["gate"], "--require-status", f"{gate_receipt}=accepted"])
    else:
        requirements.extend(["--require-status", f"{WORK}/dsw/artifacts/ACCEPTED.json=accepted"])
    subprocess.run([POOL, "submit", "--id", ident, "--group", GROUP, "--priority", "0" if kind == "gate" else "10",
                    "--gpus", "16", "--cpus", "64", "--mem-gb", "256", "--stall-seconds", "1800",
                    "--require-path", f"/dev/shm/alpamayo-1125-navsim-text-{node}", *requirements,
                    "--", "bash", CODE / "run.sh", item["plan"], item["output"]],
                   check=True, stdout=subprocess.DEVNULL)


def job(node, kind, label, cases, gate=None):
    ident = f"{GROUP}-{label}-{kind}-v1"
    folder = WORK / kind / ident
    plan = folder / "plan.json"
    freeze(plan, {"id": ident, "job_id": node, "kind": kind, "model": MODEL, "seed": SEED,
                  "ranks": 16, "cases": cases})
    return {"id": ident, "job_id": node, "kind": kind, "plan": str(plan),
            "output": str(folder), "gate": gate, "cases": len(cases)}


def main():
    pop = read(WORK / "population.json")
    dsw = read(WORK / "dsw/artifacts/ACCEPTED.json")
    if (dsw["status"], dsw["scenes"], dsw["exact"], dsw["with_text"]) != ("accepted", 5, 5, 5):
        raise ValueError("DSW text and trajectory parity has not been confirmed")
    if pop["counts"] != COUNTS or len(pop["cases"]) != sum(COUNTS.values()):
        raise ValueError("Unexpected replay population")
    gates, formal = [], []
    for i, node in enumerate(NODES):
        if read(WORK / "placement" / f"{node}.json")["Code"] != "Success":
            raise ValueError(f"Missing placement proof for {node}")
        choices = pop["cases"][i::len(NODES)]
        gate_cases = []
        for split in COUNTS:
            split_rows = [row for row in choices if row["split"] == split]
            gate_cases.extend(split_rows[j * len(split_rows) // 16] for j in range(16))
        gate = job(node, "gate", f"node{i+1}", gate_cases)
        gates.append(gate)
        formal.append(job(node, "formal", f"node{i+1}", choices, gate=gate["id"]))
    for item in gates:
        submit(item, None)
    for item, gate in zip(formal, gates, strict=True):
        submit(item, Path(gate["output"]) / "ACCEPTED.json")
    freeze(WORK / "submission.json", {"group": GROUP, "gates": gates, "formal": formal})
    print([(row["id"], row["job_id"], row["cases"]) for row in gates + formal], flush=True)


if __name__ == "__main__":
    main()
