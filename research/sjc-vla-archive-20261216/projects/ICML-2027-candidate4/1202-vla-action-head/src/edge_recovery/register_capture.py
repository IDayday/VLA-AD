"""Run the registered time-matched source extraction on the two assigned workers."""
from pathlib import Path
import subprocess
import sys
T=Path(__file__).resolve().parents[2]
for role,node,priority in (("fit","dlch36bkb1sl1c3u",-17),("design","dlc1y655hnd6ohva",-11),("confirm","dlch36bkb1sl1c3u",-9)):
    task="c4-e4-source-recovery-"+role+"-replay"
    if (T/"records/edge-cluster/tasks"/(task+".json")).is_file():continue
    opt=[sys.executable,"-B","src/edge_cluster/submit.py",task,"--job",node,"--gpus","16","--cpus","80","--mem","400","--priority",str(priority)]
    for f in ("src/edge_recovery/capture.sh","src/edge_recovery/capture.py","src/edge_recovery/data.py","src/edge_expert_distill/label.py","src/edge_backbone/sft.py","src/features_online.py"):opt+=["--code",f]
    for root in ("rosters/complete.json","engineering/fit/complete.json"):opt+=["--require-input","runtime/edge-source-recovery/"+root]
    subprocess.run([*opt,"--","bash","src/edge_recovery/capture.sh","launch",role],cwd=T,check=True,stdout=subprocess.DEVNULL)
    print(task,flush=True)
