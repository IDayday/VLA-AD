from pathlib import Path
import hashlib,json,shlex
root=Path('/mnt/project/navhard-recovery-research-20261124T170555Z')
jobs=[('be726_zero_pdm_20261126','build_be726_zero_pdm.py','training-vlawm-tsinghua-zt5-worker-0'),
      ('screen_5a_plus05_recovery_bev_20261126','screen_5a_plus05_recovery_bev.py','zhangt-tsinghua-worker-4-worker-0')]
for name,filename,host in jobs:
    out=root/'operations'/name;out.mkdir(exist_ok=False);script=root/'tools'/filename
    cmd=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','nice','-n','10',
      'timeout','--signal=TERM','--kill-after=15s','600s','/root/miniconda3/envs/navsim/bin/python',str(script),'--out',str(out/'results')]
    table=out/'jobs.tsv';table.write_text(name+'\t-\t'+shlex.join(cmd)+'\n');table.chmod(0o444)
    (out/'dispatch.json').write_text(json.dumps({'hostname':host,'gpus':[],'minimum_free_mb':0,'allowed_existing_command_paths':[],
      'out_root':str(out)},indent=2)+'\n')
    (out/'PINS.json').write_text(json.dumps({'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest()},indent=2)+'\n')
