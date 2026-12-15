"""Hosted gate waiter and once-only highest-priority training submission."""
from s215_common_v1 import *
import subprocess
EXTRA=ROOT/'S218_v2_component_alignment'
if __name__=='__main__':
    proof=EXTRA/'DSW_TRAINING_ACCEPTANCE_V2.json';graph=ROOT/'resources/S218_TRAINING_TASK_GRAPH_V1.json'
    while not proof.exists():
        log=ROOT/'S218_DSW_TRAINING_CONTROLLER_V2.log'
        if log.exists() and 'Traceback (most recent call last)' in log.read_text():
            raise RuntimeError('S218 DSW gate failed; preserved controller log requires review')
        time.sleep(30)
    if not graph.exists():subprocess.run([sys.executable,'-u','-B',str(ROOT/'code/submit_s218_training_v1.py')],check=True)
    print('S218_DSW_COMPLETE_HIGHEST_PRIORITY_FORMAL_CHAIN_SUBMITTED',flush=True)
    # The shared S218 public group watcher was started when labels were submitted.
    result=subprocess.run(['/mnt/workspace/compute-pool/bin/pool','watch','--group','b16_s218_v2_component_alignment_v1'])
    raise SystemExit(result.returncode)
