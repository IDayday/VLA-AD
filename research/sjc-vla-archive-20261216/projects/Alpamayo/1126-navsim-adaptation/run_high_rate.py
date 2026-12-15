"""Run the raw-nuPlan 10 Hz protocol on a manifest produced by the matching scripts."""
import argparse
import os
from pathlib import Path
import sys

TASK=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=['1.5','edge-single'])
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[20261121])
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not a.worker:
        program=TASK.parent/'public/envs/alpamayo-drivers-ppu22/bin/python'
        tool='alpamayo1-5' if a.model=='1.5' else 'alpamayo2-edge'
        cache=TASK/'work/cache'
        cache.mkdir(exist_ok=True)
        env=dict(os.environ,PYTHONPATH=str(TASK.parent/'public/tools'/tool/'src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                 HF_HUB_CACHE=str(TASK.parent/'public/models/hf/hub'),TMPDIR=str(cache),XDG_CACHE_HOME=str(cache),
                 MPLCONFIGDIR=str(cache/'mpl'),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        cmd=[str(program),'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--worker']
        if a.model=='1.5':cmd.insert(0,str(TASK.parent/'bin/with-team-weights-readonly'))
        os.execvpe(cmd[0],cmd,env)
    sys.path.insert(0,str(TASK/'code'))
    from adapter import infer
    from resample import prepare
    import torch
    rows=infer.read(a.manifest)
    if not rows or not a.output.resolve().is_relative_to(TASK.parent.resolve()) or len(set(a.seeds))!=len(a.seeds):
        p.error('Provide a nonempty manifest, project-local output and unique seeds')
    if torch.cuda.device_count()!=1:p.error('Expose a single device')
    torch.set_num_threads(1)
    model=infer.load_model(a.model)
    if len({c['token'] for c in rows})!=len(rows):raise ValueError('Duplicate input token')
    for c in rows:
        token=c['token']
        if not token.isalnum():raise ValueError('Invalid token')
        dest=a.output/(token+'.json')
        if dest.exists():raise FileExistsError(dest)
        for cam in model.camera_ids:
            physical=infer.CAMERAS[cam]
            required=[-300000,-200000,-100000,0] if a.model=='1.5' else (
                model.FRONT_OFFSETS_US if 'camera_front_' in cam else model.OTHER_OFFSETS_US)
            if physical not in c.get('dense',{}) or not set(map(str,required))<=set(c['dense'][physical]):
                raise ValueError(f'{token} lacks required raw history for {physical}')
        obs=prepare(c,model,a.model,'dense')
        plans=[infer.trajectory(model.predict(infer.PredictionInput(**obs,inference_seed=s))).tolist() for s in a.seeds]
        infer.write(dest,dict(token=token,model=a.model,seeds=a.seeds,candidate_count=1,variant='dense',plans=plans,
                              input_protocol='raw_nuplan_10hz',device=str(torch.cuda.get_device_properties(0).uuid)))
if __name__=='__main__':
    main()
