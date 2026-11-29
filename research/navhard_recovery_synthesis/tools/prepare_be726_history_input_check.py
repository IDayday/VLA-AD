from pathlib import Path
import hashlib,json,shlex
root=Path('/mnt/project/navhard-recovery-research-20261124T170555Z');out=root/'operations/be726_history_input_check_20261126';out.mkdir(exist_ok=False)
script=root/'tools/check_joint_observation_inputs.py';src=root/'operations/be726_chainflow_histories_20261126/results'
lines=[]
for branch in ('zero','minus_0p5'):
 cmd=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','nice','-n','10',
  'timeout','--signal=TERM','--kill-after=15s','600s','/root/miniconda3/envs/navsim/bin/python',str(script),
  '--observation-summary',str(src/branch/'summary.json'),'--output',str(out/f'{branch}_result.json')]
 lines.append(f'check_{branch}\t-\t'+shlex.join(cmd))
table=out/'jobs.tsv';table.write_text('\n'.join(lines)+'\n');table.chmod(0o444)
(out/'dispatch.json').write_text(json.dumps({'hostname':'training-vlawm-tsinghua-zt5-worker-0','gpus':[],
 'minimum_free_mb':0,'allowed_existing_command_paths':[],'out_root':str(out)},indent=2)+'\n')
(out/'PINS.json').write_text(json.dumps({'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest()},indent=2)+'\n')
