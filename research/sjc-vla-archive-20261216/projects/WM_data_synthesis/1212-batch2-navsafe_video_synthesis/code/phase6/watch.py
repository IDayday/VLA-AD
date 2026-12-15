"""Foreground supervision for the repair, assembly, and second training jobs."""
import os
import subprocess
import sys
import time

from common import GROUP as FIT, POOL, REC as FIT_REC, TASK, phase5
from launch import GROUP as RENDER, STATE
from prepare import REC, WORK, read, write
from queue_jobs import benchmark

sys.path.insert(0,str(TASK/"code/phase3"))
from pool_watch_v3 import campaign_view, monitor


def watch():
    last=None
    audits=set()
    child=None
    while True:
        ids=[p.stem for p in (STATE.path/"tasks").glob(f"{RENDER}-*.json")]
        fits=[p.stem for p in (STATE.path/"tasks").glob(f"{FIT}-*.json")]
        # Only the current attempt participates in supervision after requeue.
        selected=sorted(ids+fits)
        states={}
        alerts=[]
        for group in (RENDER,FIT):
            keys=[k for k in selected if k.startswith(group+"-")]
            has_retry={k.rsplit("-v",1)[0] for k in keys if k.rsplit("-v",1)[-1].isdigit() and "-v" in k}
            keys=[k for k in keys if k not in has_retry]
            view=monitor.snapshot(campaign_view(STATE,keys),group,heartbeat_seconds=180)
            tasks={t["id"]:t for t in view["tasks"]}
            nodes={t["node"] for t in tasks.values() if t.get("node") and t["status"]=="RUNNING"}
            alerts.extend(a for a in view["alerts"] if a["subject"] in nodes or a["subject"] in keys)
            states.update(tasks)
        write(REC/"live.json",dict(tasks=list(states.values()),alerts=alerts))
        metrics=[(t["id"],t["status"],t.get("node"),t.get("progress",{}).get("completed")) for t in states.values()]
        if metrics!=last:
            print(metrics,flush=True)
            last=metrics
        if alerts:
            print(alerts,flush=True)
            return 2
        if child is not None and child.poll() is not None:
            if child.returncode:
                return child.returncode
            child=None
        for p in sorted(WORK.glob("*/assembled.json")):
            batch=p.parent.name
            if (p.parent/"audit.json").is_file():
                pending_review=not (p.parent/"arbiter.json").is_file()
                pending_contact=(batch.startswith("wave-") and not (p.parent/"qualified.json").is_file()
                                 and not (p.parent/"appearance.json").is_file())
                if child is None and not (p.parent/"arbiter.json").exists():
                    print("ORIENTATION_REVIEW_START",batch,flush=True)
                    out=(p.parent/"audit.log").open("a")
                    child=subprocess.Popen(["bash","code/phase6/run_super_review.sh",batch],cwd=TASK,
                                           stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES="0"))
                    out.close()
                elif child is None and not pending_review and pending_contact:
                    print("CONTACT_REVIEW_START",batch,flush=True)
                    out=(p.parent/"audit.log").open("a")
                    child=subprocess.Popen(["bash","code/phase4/run.sh","../phase6/appearance","--batch",batch],
                                           cwd=TASK,stdout=out,stderr=subprocess.STDOUT,
                                           env=dict(os.environ,CUDA_VISIBLE_DEVICES="0"))
                    out.close()
                elif not pending_review and not pending_contact and batch not in audits:
                    print("AUDIT_READY",batch,read(p.parent/"audit.json")["counts"],flush=True)
                    audits.add(batch)
            elif child is None:
                print("AUDIT_START",batch,flush=True)
                out=(p.parent/"audit.log").open("a")
                child=subprocess.Popen(["bash","code/phase4/run.sh","../phase6/qa","audit",batch],
                                       cwd=TASK,stdout=out,stderr=subprocess.STDOUT,
                                       env=dict(os.environ,CUDA_VISIBLE_DEVICES="0"))
                out.close()
        if (FIT_REC/"data.json").is_file():
            chosen=[]
            for label in ("e1","e2","e3","e4"):
                job=f"{FIT}-navsafe-{label}"
                candidates=[key for key in states if key==job or key.startswith(job+"-v")]
                if not candidates:
                    benchmark(label)
                else:
                    chosen.append(states[sorted(candidates)[-1]])
            if (len(chosen)==4 and all(t["status"]=="COMPLETE" for t in chosen)
                    and (phase5.REC/"result.json").is_file()):
                env=dict(os.environ,PYTHONPATH=f"{TASK/'code/phase6'}:{TASK/'code/phase5'}")
                return subprocess.run([sys.executable,"-B","code/phase6/compare.py"],cwd=TASK,env=env).returncode
        time.sleep(45)


if __name__=="__main__":
    raise SystemExit(watch())

