"""Launch one persistent fresh-menu batch per assigned device on the admitted job."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
from time import monotonic

from pipeline import COUNTS, INPUT, OUTPUT, ROOT, ROSTER, STUDY, check, digest, gate, load, save, supplement


JOB = "dlcapsaa397jh5ti"
HOST = JOB + "-master-0"
MARKER = Path("/dev/shm/icml2027-sparse-feedback-1201-admitted")
LOGS = ROOT / "logs/fresh-menus"
STAGES = {"train": ("train", ("render", "qwen", "alpa", "pack", "score")),
          "test-public": ("test", ("render", "qwen", "alpa", "pack")),
          "test-truth": ("test", ("score",))}


def require_node():
    host = socket.gethostname()
    claimed_ids = {os.environ[k] for k in ("PAI_JOB_ID", "DLC_JOB_ID") if os.environ.get(k)}
    check(host == HOST and claimed_ids <= {JOB}, "Outside the sole authorized DLC node")
    check(any(line.split()[1:3] == ["/dev/shm", "tmpfs"] for line in Path("/proc/self/mounts").read_text().splitlines())
          and load(MARKER) == {"job": JOB, "hostname": HOST, "task": str(STUDY)},
          "The expected node-local old admission marker is invalid")
    return {"job": JOB, "hostname": HOST, "old_marker_sha256": digest(MARKER)}


def result_path(stage, row):
    name = row["id"] + ".json"
    if stage == "render":
        return supplement(row) / row["id"] / "RENDER.json"
    if stage == "qwen":
        return INPUT / "candidates" / name
    if stage == "alpa":
        return INPUT / "alpa-candidates" / name
    kind = "public" if stage == "pack" else "truth"
    return OUTPUT / kind / row["split"] / name


def grid_manifest(kind, split, rows, runtime, seconds):
    directory = OUTPUT / kind / split
    accepted, missing = {}, []
    for row in rows:
        path = directory / (row["id"] + ".json")
        if not path.is_file():
            missing.append(row["id"])
            continue
        result = load(path)
        check(result["id"] == row["id"] and result["recording"] == row["recording"] and result["split"] == split,
              f"Receipt identifies another row: {row['id']}")
        if kind == "truth":
            public = OUTPUT / "public" / split / path.name
            if not result["all_equal"]:
                missing.append(row["id"])
                continue
            check(result["native_calls"] == 60 and result["parity_calls"] == 4 and result["public_sha256"] == digest(public),
                  f"Truth receipt failed scientific coverage or binding: {row['id']}")
        else:
            check(len(result["slot_names"]) == len(result["local_paths"]) == len(result["aliases"]) == 10,
                  f"Public receipt lost ten original slots: {row['id']}")
        accepted[row["id"]] = digest(path)
    full = not missing and len(accepted) == COUNTS[split]
    output = directory / ("ACCEPTED.json" if full else "INCOMPLETE.json")
    save(output, {"status": "accepted" if full else "incomplete", "n": len(accepted), "expected_n": COUNTS[split],
                  "rows_sha256": accepted, "roster_sha256": digest(ROSTER), "split": split,
                  "missing_or_rejected": missing, "runtime": runtime, "elapsed_s": seconds})
    print(kind, split, len(accepted), "accepted", "of", COUNTS[split], flush=True)
    return full


def launch(mode):
    runtime = require_node()
    if mode == "test-truth":
        runtime.update(gate())
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    check(len(visibility) == len(set(visibility)) == 16 and all(visibility), "An actual 16-device allocation is required")
    runtime["devices"] = visibility
    split, stages = STAGES[mode]
    rows = [r for r in load(ROSTER)["rows"] if r["split"] == split]
    check(len(rows) == COUNTS[split], "Incomplete frozen job roster")
    run = os.environ.get("COMPUTE_POOL_RUN_DIR", "")
    executor_id = os.environ.get("COMPUTE_POOL_TASK_ID", mode)
    folder = LOGS / executor_id / (Path(run).name or "runtime")
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "START.json", {"runtime": runtime, "stages": stages, "roster_sha256": digest(ROSTER)})
    start = monotonic()

    def work(rank):
        assigned = rows[rank::16]
        runner = ROOT / "src/fresh_menus/run.sh"
        failures = []
        with (folder / f"rank-{rank:02}.log").open("a") as log:
            def invoke(stage, case_id=None):
                cmd = ["bash", str(runner), stage, "--split", split, "--rank", str(rank), "--shards", "16"]
                if case_id:
                    cmd.extend(("--id", case_id))
                return subprocess.run(cmd, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": visibility[rank],
                                      "FRESH_MENU_SANDBOX": f"{mode}-{rank:02}"}, stdout=log,
                                      stderr=subprocess.STDOUT, check=False).returncode

            first_failure = False
            for stage in stages:
                if not first_failure and invoke(stage) == 0:
                    continue
                first_failure = True
                ready = []
                for row in assigned:
                    output = result_path(stage, row)
                    if (output.is_file() and stage != "score") or invoke(stage, row["id"]) == 0:
                        ready.append(row)
                    else:
                        failures.append({"id": row["id"], "stage": stage})
                assigned = ready
                if not assigned:
                    break
        if failures:
            save(folder / f"rank-{rank:02}-rejected.json", failures)
        return failures

    with ThreadPoolExecutor(max_workers=16) as pool:
        failures = [f for group in pool.map(work, range(16)) for f in group]
    public_ok = (grid_manifest("public", split, rows, runtime, monotonic() - start)
                 if "pack" in stages else True)
    truth_ok = (grid_manifest("truth", split, rows, runtime, monotonic() - start)
                if "score" in stages else True)
    check(not failures and public_ok and truth_ok, f"{len(failures)} rows require diagnosis; see {folder}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("preflight", *STAGES))
    args = cli.parse_args()
    if args.mode == "preflight":
        evidence = require_node()
        save(LOGS / "DLC_PREFLIGHT.json", evidence)
        print(evidence, flush=True)
    else:
        launch(args.mode)
