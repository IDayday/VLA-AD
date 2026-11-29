from pathlib import Path
import hashlib,json,shlex
root=Path('/mnt/project/navhard-recovery-research-20261124T170555Z')
out=root/'operations/be726_chainflow_offset_infer_20261126';out.mkdir(exist_ok=False)
script=root/'tools/infer_chainflow_joint_state.py'
obs=root/'operations/be726_chainflow_histories_20261126/results/minus_0p5/summary.json'
check=root/'operations/be726_history_input_check_20261126/minus_0p5_result.json'
assert json.loads(check.read_text())['status']=='passed_CPU_causal_observation_inputs'
cmd=['env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=1','timeout','--signal=TERM','--kill-after=15s','600s',
 '/root/miniconda3/envs/navsim/bin/python',str(script),'--observation',str(obs),'--causal-check',str(check),
 '--output',str(out/'predictions'),'--allocator-cap-gib','12']
table=out/'jobs.tsv';table.write_text('be726_chainflow_offset_infer\t0\t'+shlex.join(cmd)+'\n');table.chmod(0o444)
spec={'hostname':'zhangt-tsinghua-worker-4-worker-0','gpus':[0],'minimum_free_mb':20480,'allowed_existing_command_paths':[],
 'out_root':str(out),'resource_sharing_authorization':str(root/'operations/RESOURCE_SHARING_AUTHORIZATION_20261125.json'),
 'measured_memory_summary':str(root/'operations/navhard_baseline_selection_20261125/chainflow_throughput_probe/predictions/summary.json'),
 'memory_measurement_scope':'Same ChainFlow VLA checkpoint, 4 current cameras, batch1, 64 proposals, 12 DDIM steps; previously measured 5.67GB and 12GiB Torch cap; new train diagnostic observation, no optimization',
 'maximum_optimizer_updates':0,'pilot_reservation_gpu_hours':615/3600}
(out/'dispatch.json').write_text(json.dumps(spec,indent=2)+'\n')
(out/'PINS.json').write_text(json.dumps({str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in (script,obs,check)},indent=2)+'\n')
