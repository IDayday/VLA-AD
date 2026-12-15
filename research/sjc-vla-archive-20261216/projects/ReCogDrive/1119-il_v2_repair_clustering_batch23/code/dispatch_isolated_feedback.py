"""Submit the cache-isolated B23 jobs, with explicit recovery dependencies."""
from pathlib import Path
import json
import subprocess


ROOT = Path(__file__).resolve().parents[1]
POOL = Path("/mnt/workspace/compute-pool/pools/main")
CLI = POOL.parents[1] / "bin/pool"
SOURCE = ROOT / "code/s0_feedback_v2.py"
GATE = "b23_s0_isolated_real16_v2"
GROUP = "b23_s0_feedback_v2"


def read(path):
    return json.loads(path.read_text())


def submit(task, args, files, gpu, priority, deps=(), needs=()):
    if (POOL / "tasks" / (task + ".json")).exists():
        return
    cmd = [str(CLI), "submit", "--id", task, "--group", GROUP,
           "--gpus", str(gpu), "--cpus", "160" if gpu else "15",
           "--mem-gb", "380" if gpu else "28", "--priority", str(priority),
           "--stall-seconds", "1200", "--timeout-seconds", "43200"]
    for file in files:
        cmd += ["--code", str(file)]
    for dep in deps:
        cmd += ["--after", dep]
    for need in needs:
        cmd += ["--require-status", need]
    cmd += ["--", "{python}", "-u", "-B", *map(str, args)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    print(task, flush=True)


def feedback(mode, task, bank, folder, priority, shard=0, shards=1, needs=()):
    manifest = ROOT / "libraries" / bank / "COMPLETE.json"
    sources = [SOURCE, ROOT / "resources/NODE_PREFLIGHT_V2.json",
               manifest, manifest.parent / "LIBRARY.npz"]
    a = ROOT / "engineering/S0_DSW_ACCEPTANCE_V2.json"
    submit(task, [SOURCE, "launch", manifest, folder, "--mode", mode, "--shard", shard,
                  "--shards", shards, "--processes", 2], sources, 16, priority,
           deps=() if mode == "gate16" else (GATE,),
           needs=[f"{a}=PASS_B23_SINGLE_CARD_ISOLATED_S0", *needs])


def main():
    prior = read(ROOT / "resources/FIRST_GPU_DISPATCH_V1.json")["tasks"]
    archive = read(ROOT / "resources/FEEDBACK_V1_ARCHIVE.json")["tasks"]
    feedback("gate16", GATE, "spherical_k32", ROOT / "engineering/real16_isolated_v2", 3)
    dispatch = []
    banks = {}
    for item in prior:
        if item["stage"] != "formal":
            continue
        old = item["task"]
        slot = item["shard"]
        bank = item["bank"]
        new = old.removesuffix("_v1") + "_v2"
        result = POOL / "results" / (old + ".json")
        claimed = archive[old]["status"] == "claimed_or_already_result"
        if result.exists() and read(result)["status"] == "COMPLETE":
            never_needed = POOL / "tasks" / (new + ".json")
            if never_needed.exists():
                assert not (POOL / "claims" / new).exists()
                queued = read(never_needed)
                assert f"{result}=FAILED" in [
                    f"{need['path']}={need['status']}" for need in queued["requires_status"]
                ]
                retired = POOL / "archive/b23_feedback_unneeded_v2_retries"
                retired.mkdir(exist_ok=True)
                assert not (retired / never_needed.name).exists()
                never_needed.rename(retired / never_needed.name)
            banks.setdefault(bank, []).append(old)
            dispatch.append(dict(task=old, bank=bank, shard=slot, disposition="reuse_complete_v1"))
            continue
        needs = [f"{result}=FAILED"] if claimed else []
        priority = 29 + slot + (20 if "match" in bank else 0)
        feedback("formal", new, bank, item["out"], priority, slot, item["shards"], needs)
        depends = new if (not claimed or result.exists()) else None
        banks.setdefault(bank, []).append(depends)
        dispatch.append(dict(task=new, bank=bank, shard=slot, supersedes=old,
                             dependency=needs, output=item["out"]))
    for bank, bindings in banks.items():
        assert len(bindings) == 4
        if not all(bindings):
            print("merge waiting for existing v1 shard terminal result", bank, flush=True)
            continue
        manifest = ROOT / "libraries" / bank / "COMPLETE.json"
        src = ROOT / "code/merge_s0.py"
        base = ROOT / "feedback" / bank
        task = f"b23_merge_{bank}_s0_v2"
        submit(task, [src, manifest, base / "formal_v1", base / "merged_v1"],
               [src, ROOT / "code/s0_feedback.py", manifest], 0, 25, deps=bindings)
        dispatch.append(dict(task=task, bank=bank, status="merge", after=bindings))
    out = ROOT / "resources/ISOLATED_FEEDBACK_DISPATCH_V2.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(status="SUBMITTED_B23_ISOLATED_S0", tasks=dispatch, gate=GATE),
                              indent=2) + "\n")
    tmp.replace(out)


if __name__ == "__main__":
    main()
