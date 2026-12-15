"""Register bounded experiments on the two current candidate4 workers."""
from pathlib import Path
import subprocess
import sys

T = Path(__file__).resolve().parents[2]
A = "dlch36bkb1sl1c3u"
B = "dlc1y655hnd6ohva"


def submit(name, node, gpus, cpus, gb, priority, requires, code, args):
    job = "c4-e4-" + name
    pool = T.parents[1] / "compute-pool/pools/main/tasks" / (job+".json")
    if pool.exists():
        return
    cmd = [sys.executable, "-B", "src/edge_cluster/submit.py", job, "--job", node,
           "--gpus", str(gpus), "--cpus", str(cpus), "--mem", str(gb), "--priority", str(priority)]
    for item in requires: cmd += ["--require-input", item]
    for item in code: cmd += ["--code", item]
    subprocess.run([*cmd, "--", "{python}", "-u", "-B", *args], cwd=T, check=True, stdout=subprocess.DEVNULL)
    print(job, flush=True)


def initial_hug():
    script = "src/edge_evening/hug.py"
    base = "runtime/edge-evening/hugsim/corrected_heading_v1/"
    for arm,stage,node,priority in (("native-soft-mix","gate",A,-19),("native-soft-mix","full",B,-12),
                                    ("expert","full",A,-8),("winner","full",A,-4),("main","full",B,-3)):
        required=base+"native-soft-mix/"+("smoke" if stage=="gate" else "gate")+"/complete.json"
        submit("heading-"+arm+"-"+stage,node,16,80,350,priority,[required],
               [script,"src/edge_hugsim/run.py","src/edge_hugsim/actor.py","src/edge_hugsim/proposal_followup.py"],
               [script,"launch","corrected_heading_v1",arm,stage])


if __name__ == "__main__":
    initial_hug()
