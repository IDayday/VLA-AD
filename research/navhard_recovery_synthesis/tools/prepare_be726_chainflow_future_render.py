from pathlib import Path
import hashlib,json,shlex
root=Path('/mnt/project/navhard-recovery-research-20261124T170555Z');out=root/'operations/be726_chainflow_future_render_20261126';out.mkdir(exist_ok=False)
script=root/'tools/render_be726_chainflow_future.py'
prior=root/'operations/be726_idm_recovery_render_20261126/renders/summary.json';summary=json.loads(prior.read_text())
assert summary['status']=='rendered_diagnostic_not_training_qualified' and summary['peak_allocated_bytes']>0
receipt=out/'MEASURED_MEMORY.json';receipt.write_text(json.dumps({'status':'passed','peak_allocated_bytes':summary['peak_allocated_bytes'],
 'source_summary':str(prior),'scope':'same be726 reconstruction, prior four-camera 1080p batch1 with 8GiB cap; next one-camera new trajectory; per-view peak may vary'},indent=2)+'\n')
env=['env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4','MKL_NUM_THREADS=4','CUDA_HOME=/usr/local/cuda',
 'TORCH_CUDA_ARCH_LIST=8.0','MAX_JOBS=4',f'TORCH_EXTENSIONS_DIR={root}/envs/torch_extensions',
 f'PATH={root}/envs/renderer_packages/bin:/root/miniconda3/envs/navsim/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin']
cmd=env+['timeout','--signal=TERM','--kill-after=15s','600s','/root/miniconda3/envs/navsim/bin/python',str(script),'--output',str(out/'renders')]
table=out/'jobs.tsv';table.write_text('be726_chainflow_future_render\t0\t'+shlex.join(cmd)+'\n');table.chmod(0o444)
spec={'hostname':'zhangt-tsinghua-worker-4-worker-0','gpus':[0],'minimum_free_mb':16384,'allowed_existing_command_paths':[],
 'out_root':str(out),'resource_sharing_authorization':str(root/'operations/RESOURCE_SHARING_AUTHORIZATION_20261125.json'),
 'measured_memory_summary':str(receipt),'memory_measurement_scope':'Same be726 asset; prior 4-camera batch1 2.44GB peak, current one camera batch1 new poses, 8GiB cap',
 'maximum_optimizer_updates':0,'pilot_reservation_gpu_hours':615/3600}
(out/'dispatch.json').write_text(json.dumps(spec,indent=2)+'\n')
(out/'PINS.json').write_text(json.dumps({'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest()},indent=2)+'\n')
