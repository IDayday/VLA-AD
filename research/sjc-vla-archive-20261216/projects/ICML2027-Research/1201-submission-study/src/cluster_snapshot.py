"""Read cloud and worker readiness for the two authorized jobs, without mutating the pool."""
import argparse
from datetime import datetime,timezone
import socket
import sys
from pathlib import Path

from dlc_scope import JOBS
from study_common import TASK,load,save

FACILITY=Path("/mnt/workspace/compute-pool/pools/main")
sys.path.insert(0,"/mnt/workspace/dlc-job-monitor")
from wait_for_jobs import get_job


def report():
    now=datetime.now(timezone.utc)
    members=[]
    for jid in sorted(JOBS):
        response=get_job("cn-wulanchabu",jid,10)
        if response.get("JobId")!=jid or str(response.get("WorkspaceId"))!="245760":
            raise ValueError("Unexpected cloud job identity")
        nodes=[]
        for f in sorted((FACILITY/"nodes").glob(jid+"-*/HELLO.json")):
            raw=load(f)
            livefile=f.with_name("LIVE.json")
            live=load(livefile) if livefile.is_file() else {}
            node=raw.get("node")
            if raw.get("instance_id")!=jid or not node:continue
            nodes.append({"node":node,"devices":raw.get("devices"),"labels":raw.get("labels"),
                          "cpus":raw.get("cpu_count"),"memory_gb":raw.get("memory_gb"),
                          "status":live.get("state",live.get("status")),"heartbeat":live.get("time",live.get("updated")),
                          "live_file_age_s":max(0,now.timestamp()-livefile.stat().st_mtime) if live else None})
        specs=[{"pod_count":s.get("PodCount"),"gpu":s.get("ResourceConfig",{}).get("GPU"),
                "cpu":s.get("ResourceConfig",{}).get("CPU"),"ram":s.get("ResourceConfig",{}).get("Memory")} for s in response.get("JobSpecs",[])]
        members.append({"id":jid,"status":response["Status"],"specs":specs,"duration_minutes":response.get("JobMaxRunningTimeMinutes"),
                        "workers":nodes})
    submissions=sorted((TASK/"monitor/pool-submissions").glob("*.json"))
    tasks={}
    for path in submissions:
        name=path.stem
        id_="icml27-driving-1201-"+name
        result=FACILITY/"results"/(id_+".json")
        claim=FACILITY/"claims"/id_
        tasks[name]=load(result).get("status","result_present") if result.is_file() else ("claimed" if claim.exists() else "queued")
    return {"utc":now.isoformat(),"jobs":members,"tasks":tasks}


if __name__=="__main__":
    r=report()
    save(TASK/"monitor/live-summary.json",r)
    for j in r["jobs"]:print(j["id"],j["status"],j["workers"],flush=True)
    from collections import Counter
    print("pool",dict(Counter(r["tasks"].values())),flush=True)
