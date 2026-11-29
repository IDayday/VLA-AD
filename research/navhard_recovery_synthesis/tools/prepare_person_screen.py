from pathlib import Path
import json
import shlex

root = Path('/mnt/project/navhard-recovery-research-20261124T170555Z')
out = root / 'operations/front_person_screen_20261126'
out.mkdir(exist_ok=False)
cmd = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
       'OPENBLAS_NUM_THREADS=1', 'nice', '-n', '10', 'timeout', '--signal=TERM',
       '--kill-after=15s', '600s', '/root/miniconda3/envs/navsim/bin/python',
       str(root/'tools/screen_front_person_detector.py'), '--weights',
       str(root/'checkpoints/torchvision_ssdlite/ssdlite320_mobilenet_v3_large_coco-a79551df.pth'),
       '--out', str(out/'results')]
jobs = out/'jobs.tsv'
jobs.write_text('front_person_screen\t-\t' + shlex.join(cmd) + '\n')
jobs.chmod(0o444)
spec = {'hostname':'training-vlawm-tsinghua-zt5-worker-0','gpus':[],
        'minimum_free_mb':0,'allowed_existing_command_paths':[],'out_root':str(out)}
(out/'dispatch.json').write_text(json.dumps(spec,indent=2)+'\n')
