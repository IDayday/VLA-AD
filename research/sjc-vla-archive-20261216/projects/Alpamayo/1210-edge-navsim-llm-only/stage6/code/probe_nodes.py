"""Visit only the five currently registered, live pool Pods."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
JOBS=["dlc1eyurd7t0qa1g","dlc1jonuvfsbuhmc","dlc19z22h7q4016k","dlcw7ybd7pcjmbu1","dlcvy04jvbvkwf4k"]

def probe(job):
    pod=job+"-master-0"
    cmd=["/mnt/workspace/bin/dlc-connect","exec",job,"-o","json","--pod",pod,
         "--exec-limits","relaxed","--timeout","90s","--",
         "/usr/local/bin/python3","-B",str(ROOT/"code/node_probe.py")]
    reply=json.loads(subprocess.check_output(cmd,text=True))
    assert reply.get("Code")=="Success" and reply.get("RemoteExitCode")==0, (job,reply)
    assert json.loads(reply["Stdout"])["node"]==pod
    return job,"PASS"

if __name__=="__main__":
    with ThreadPoolExecutor(5) as pool:
        for item in pool.map(probe,JOBS): print(item,flush=True)
