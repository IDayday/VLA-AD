from pathlib import Path
import hashlib
import json
import shlex
root=Path('/mnt/project/navhard-recovery-research-20261124T170555Z')
out=root/'operations/navhard_grid_render_62c1_20261126';out.mkdir(exist_ok=False)
script=root/'tools/render_navhard_grid_pair_62c1.py'
env=['env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4','MKL_NUM_THREADS=4','CUDA_HOME=/usr/local/cuda',
 'TORCH_CUDA_ARCH_LIST=8.0','MAX_JOBS=4',f'TORCH_EXTENSIONS_DIR={root}/envs/torch_extensions',
 f'PATH={root}/envs/renderer_packages/bin:/root/miniconda3/envs/navsim/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin']
cmd=env+['timeout','--signal=TERM','--kill-after=15s','600s','/root/miniconda3/envs/navsim/bin/python',str(script),'--output',str(out/'renders')]
jobs=out/'jobs.tsv';jobs.write_text('navhard_grid_render\t0\t'+shlex.join(cmd)+'\n');jobs.chmod(0o444)
spec={'out_root':str(out),'hostname':'zhangt-tsinghua-worker-4-worker-0','gpus':[0],'minimum_free_mb':16384,
 'allowed_existing_command_paths':[],'resource_sharing_authorization':str(root/'operations/RESOURCE_SHARING_AUTHORIZATION_20261125.json'),
 'measured_memory_summary':str(root/'operations/navhard_baseline_selection_20261125/worldengine_62c1_controlled_render_pair_20261125/MEASURED_MEMORY.json'),
 'memory_measurement_scope':'Same 62c1 MTGS, 1080p batch1 one camera, sequential new poses, 8GiB Torch cap; previous four-camera peak 2.12GB is not guaranteed',
 'maximum_optimizer_updates':0,'pilot_reservation_gpu_hours':615/3600}
(out/'dispatch.json').write_text(json.dumps(spec,indent=2)+'\n')
(out/'PINS.json').write_text(json.dumps({'script_sha256':hashlib.sha256(script.read_bytes()).hexdigest()},indent=2)+'\n')
