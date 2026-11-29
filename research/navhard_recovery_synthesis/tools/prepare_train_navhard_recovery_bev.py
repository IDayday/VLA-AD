from pathlib import Path
import hashlib
import json
import shlex
root=Path('/mnt/project/navhard-recovery-research-20261124T170555Z')
out=root/'operations/train_navhard_recovery_bev_20261126';out.mkdir(exist_ok=False)
script=root/'tools/screen_train_navhard_recovery_bev.py'
cmd=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','nice','-n','10',
     'timeout','--signal=TERM','--kill-after=15s','600s','/root/miniconda3/envs/navsim/bin/python',str(script),'--out',str(out/'results')]
jobs=out/'jobs.tsv';jobs.write_text('train_navhard_recovery_bev\t-\t'+shlex.join(cmd)+'\n');jobs.chmod(0o444)
(out/'dispatch.json').write_text(json.dumps({'hostname':'training-vlawm-tsinghua-zt5-worker-0','gpus':[],
 'minimum_free_mb':0,'allowed_existing_command_paths':[],'out_root':str(out)},indent=2)+'\n')
(out/'PINS.json').write_text(json.dumps({'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest()},indent=2)+'\n')
