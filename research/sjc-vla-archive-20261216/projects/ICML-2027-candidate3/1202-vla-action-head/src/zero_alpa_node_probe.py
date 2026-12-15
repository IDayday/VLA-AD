"""Read-only ABI and path probe on the authorized zero-GPU DLC slot."""

import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
ALPA=Path('/mnt/workspace/Alpamayo')
STACK=Path('/mnt/workspace/Qwen-Drive/1125-qwen_drive_integration')
PROFILE=STACK/'work/alpasim-sdk20'
BASELINE=ALPA/'1121-first-baselines'
NODE='dlcapsaa397jh5ti-master-0'
PROBE=ROOT/'cache/zero_alpa-probe'


def probe(run_args,env,timeout=80):
    started=perf_counter()
    try:
        proc=subprocess.run([str(p) for p in run_args],env=env,capture_output=True,text=True,timeout=timeout)
        return {'returncode':proc.returncode,'stdout':proc.stdout[-5500:],'stderr':proc.stderr[-5500:],
                'wall_seconds':round(perf_counter()-started,3)}
    except subprocess.TimeoutExpired:
        return {'returncode':124,'wall_seconds':round(perf_counter()-started,3)}


def main():
    if socket.gethostname()!=NODE or not Path('/dev/shm/icml2027-sparse-feedback-1201-admitted').exists():
        raise RuntimeError('Use only the authorized marker-bound node')
    PROBE.mkdir(exist_ok=True,parents=True)
    paths=[PROFILE/'public/nurec-26.10/nurec/grpc/serve.py',PROFILE/'gsplat-install/gsplat/lib/libgsplat_core.so',
           PROFILE/'site-packages/debugpy/__init__.py',ALPA/'public/manifests/nurec-26.01-eval875.csv',
           ALPA/'public/datasets/NuRec-26.01/all-usdzs',ALPA/'public/alpasim/data/nav/v5_anonymized',
           ALPA/'public/alpasim/data/ego-textures/public_carline_transformed/banks',
           BASELINE/'work/recogdrive/models/IL.ckpt']
    files={str(path):{'readable':os.access(path,os.R_OK),'bytes':path.stat().st_size if path.exists() else None}
           for path in paths}
    sdk=Path(os.environ.get('CUDA_HOME','/usr/local/PPU_SDK/CUDA_SDK'))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
             QWEN_DRIVE_RUN_CACHE=str(PROBE),QWEN_DRIVE_NUREC_PROFILE=str(PROFILE),TRANSFORMERS_OFFLINE='1',
             HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    code='import json,sys,torch; print(json.dumps(dict(python=sys.version,torch=torch.__version__,cuda_abi=torch.version.cuda,torch_file=torch.__file__,visibility=__import__("os").environ["CUDA_VISIBLE_DEVICES"])))'
    results={name:probe([python,'-B','-c',code],env) for name,python in {
        'container':Path('/usr/local/bin/python3'),
        'historical_driver':BASELINE/'work/recogdrive/env/bin/python',
        'renderer_venv':ALPA/'public/envs/nurec-ppu-sdk22/bin/python'}.items()}
    renderer=probe([STACK/'bin/nurec-ppu','serve-alpasim','--help'],env)
    link=probe(['ldd',PROFILE/'gsplat-install/gsplat/lib/libgsplat_core.so'],env)
    path=ROOT/'evidence/zero_alpa/dlc-static.json'
    payload={'scope':'CPU imports, readonly files and renderer CLI help; no scene, renderer server or GPU initialization',
        'host':socket.gethostname(),'files':files,'sdk':str(sdk),
        'cudart_libraries':[p.name for p in sorted((sdk/'lib64').glob('libcudart.so*'))],
        'torch_import':results,'renderer_help':renderer,'libgsplat_ldd':link}
    path.write_text(json.dumps(payload,indent=2)+'\n')
    print(path,flush=True)


if __name__=='__main__':
    main()
