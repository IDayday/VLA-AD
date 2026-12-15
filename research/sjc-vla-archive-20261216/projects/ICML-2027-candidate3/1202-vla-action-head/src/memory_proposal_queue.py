"""Submit the registered audit and, after the predeclared promotion gate, development."""

import argparse
from pathlib import Path

import queue_job
from credit_inertia import identity, publish, read
from memory_proposal_screen import OUT, PROTOCOL_SHA256, TASK


FILES = ("src/memory_proposal_screen.py", "src/memory_proposal_native.py", "src/memory_proposal_report.py",
         "notes/memory-proposal-screen-contract.md", "src/credit_inertia_agentinput.py",
         "src/credit_inertia_agentinput_export.py", "src/native/score.py", "src/clean_bank_score.py",
         "src/spatial_vlm_formal.py", "src/spatial_vlm_geometry.py")


def submit(scope):
    earlier = "TRAIN-fixture" if scope=="TRAIN-audit" else "TRAIN-audit"
    required = OUT/earlier/"REPORT.json"
    gate = read(required)
    expected = "ENGINEERING_ONLY" if scope=="TRAIN-audit" else "UPGRADE"
    if (gate["status"],gate["result"],gate["screen_protocol_sha256"])!=("PASS",expected,PROTOCOL_SHA256):
        raise ValueError(f"Expected a verified {expected} receipt before {scope}")
    phase = "audit" if scope=="TRAIN-audit" else "dev"
    name = f"c3-1202-memory-proposal-{phase}"
    allow = str(required.relative_to(TASK))
    predictions = f"{name}-16-v1"
    root = OUT/scope
    proof = str((root/"PASS.json").relative_to(TASK))
    tasks = []

    def enqueue(job, gpus, cpus, memory, priority, cmd, after=(), status=()):
        receipt = TASK/"evidence"/f"{job}-submission.json"
        if not receipt.exists():
            queue_job.submit(job,gpus,cpus,memory,priority,cmd,code=FILES,after=after,status=status)
        saved=read(receipt)
        if saved["id"]!=job or saved["after"]!=list(after):
            raise ValueError(f"Changed queue identity for {job}")
        tasks.append(job)

    upstream = () if scope=="TRAIN-audit" else ("c3-1202-memory-proposal-audit-report-v1",)
    enqueue(predictions,16,48,160,11 if scope=="TRAIN-audit" else 12,
            ["python","-B","-u","src/memory_proposal_screen.py","--scope",scope,"--world","16"],
            after=upstream,status=(allow,))
    native = []
    statuses = []
    for version in ("v1.1","v2.2"):
        job = f"{name}-{version[:2]}-native-v1"
        enqueue(job,0,26,90,12,
                ["python","-B","-u","src/memory_proposal_native.py","--scope",scope,
                 "--version",version,"--workers","24"],after=(predictions,),status=(proof,))
        native.append(job)
        statuses.append(str((root/f"native-{version}-PASS.json").relative_to(TASK)))
    enqueue(f"{name}-report-v1",0,4,12,12,["python","-B","-u","src/memory_proposal_report.py","--scope",scope],
            after=native,status=statuses)
    return tasks


def dispatch():
    report = OUT/"TRAIN-audit"/"REPORT.json"
    gate = read(report)
    if (gate["status"],gate["scope"],gate["rows"],gate["screen_protocol_sha256"])!=(
            "PASS","TRAIN-audit",128,PROTOCOL_SHA256) or gate["result"] not in ("UPGRADE","STOP"):
        raise ValueError("No accepted TRAIN128 promotion decision")
    if any(row["candidate_scores"]!=128*192 for row in gate["native"].values()):
        raise ValueError("Both native versions must cover every registered candidate")
    jobs = submit("TUNE-dev") if gate["result"]=="UPGRADE" else []
    publish(OUT/"TRAIN-audit"/"DISPATCH.json",{"status":"PASS","result":gate["result"],
             "input_sha256":identity(report),"jobs":jobs})
    return jobs


def queue_dispatch():
    name = "c3-1202-memory-proposal-audit-dispatch-v1"
    receipt = TASK/"evidence"/f"{name}-submission.json"
    report = OUT/"TRAIN-audit"/"REPORT.json"
    if not receipt.exists():
        queue_job.submit(name,0,2,8,12,["python","-B","-u","src/memory_proposal_queue.py","dispatch"],
                         code=(*FILES,"src/memory_proposal_queue.py"),
                         after=("c3-1202-memory-proposal-audit-report-v1",),
                         status=(str(report.relative_to(TASK)),))
    return name


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope",choices=("TRAIN-audit","TUNE-dev","queue-dispatch","dispatch"))
    scope=p.parse_args().scope
    if scope=="queue-dispatch":
        print(queue_dispatch())
    elif scope=="dispatch":
        print("\n".join(dispatch()))
    else:
        print("\n".join(submit(scope)))
