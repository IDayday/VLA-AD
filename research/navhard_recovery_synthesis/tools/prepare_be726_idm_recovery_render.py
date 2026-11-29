from pathlib import Path
import hashlib,json,shlex
root=Path('/mnt/project/navhard-recovery-research-20261124T170555Z')
out=root/'operations/be726_idm_recovery_render_20261126';out.mkdir(exist_ok=False)
filenames=['be726_idm_recovery_render_watchdog.py','render_be726_idm_recovery_pair.py']
env=['env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4','MKL_NUM_THREADS=4','CUDA_HOME=/usr/local/cuda',
 'TORCH_CUDA_ARCH_LIST=8.0','MAX_JOBS=4',f'TORCH_EXTENSIONS_DIR={root}/envs/torch_extensions',
 f'PATH={root}/envs/renderer_packages/bin:/root/miniconda3/envs/navsim/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin']
cmd=env+['timeout','--signal=TERM','--kill-after=20s','630s','/root/miniconda3/envs/navsim/bin/python',str(root/'tools'/filenames[0])]
table=out/'jobs.tsv';table.write_text('be726_idm_recovery_render\t0\t'+shlex.join(cmd)+'\n');table.chmod(0o444)
pins={f:hashlib.sha256((root/'tools'/f).read_bytes()).hexdigest() for f in filenames}
spec={'hostname':'zhangt-tsinghua-worker-4-worker-0','gpus':[0],'minimum_free_mb':24576,'allowed_existing_command_paths':[],
 'out_root':str(out),'resource_sharing_authorization':str(root/'operations/RESOURCE_SHARING_AUTHORIZATION_20261125.json'),
 'first_run_memory_probe':'be726_idm_recovery_video','pinned_scripts_sha256':pins,'maximum_optimizer_updates':0,
 'pilot_reservation_gpu_hours':650/3600}
(out/'dispatch.json').write_text(json.dumps(spec,indent=2)+'\n')
(out/'PINS.json').write_text(json.dumps(pins,indent=2)+'\n')
