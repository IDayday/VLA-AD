"""Keep one frozen Edge planner per process and prefetch only the next scene's observations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import time

from checkpoint import TASK, checked, digest, read, save
from native_outcomes import NO_TOKEN, produced


class RepeatedInputs:
    """Memoize the three deterministic input operations for the duration of one scene."""
    def __init__(self, model):
        self.helper = model._helper
        self.prepare = model._prepare_sample
        self.reset()
        model._prepare_sample = self.prepare_sample
        model._helper = self

    def reset(self):
        self.raw = self.cpu = self.gpu = None

    def prepare_sample(self, prediction, timestamp):
        if self.raw is None:
            self.raw = self.prepare(prediction, timestamp)
        return self.raw

    def prepare_model_inputs(self, sample, *args, **kwargs):
        assert sample is self.raw['sample']
        if self.cpu is None:
            self.cpu = self.helper.prepare_model_inputs(sample, *args, **kwargs)
        return self.cpu

    def to_device(self, data, device):
        assert data is self.cpu
        if self.gpu is None:
            self.gpu = self.helper.to_device(data, device)
        return self.gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('version','manifest','output','timings'):parser.add_argument(key)
    parser.add_argument('--seeds',nargs='+',type=int,required=True)
    parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--ranks',type=int,default=1)
    parser.add_argument('--plain',action='store_true')
    args = parser.parse_args()
    launch = time.time()
    policy = checked(args.version)/'policy'
    sys.path.insert(0,str(policy))
    import infer_edge as archived
    import torch
    import numpy as np
    from alpasim_driver.models.alpamayo2_edge_model import Alpamayo2EdgeModel
    assert torch.cuda.device_count()==1 and 0<=args.rank<args.ranks
    torch.set_num_threads(1)
    archived.actor.PROJECT = TASK.parent
    cfg = read(policy/'config.json')
    assert cfg['planner_contract']=='stock-edge-input-only-v1' and cfg['num_trajectory_samples']==1
    model = archived.load_native(archived.actor,cfg)
    assert model.predict.__func__ is Alpamayo2EdgeModel.predict
    cache = RepeatedInputs(model) if not args.plain and len(args.seeds)>1 else None
    loc = Path(args.manifest); out = Path(args.output); out.mkdir(exist_ok=True,parents=True)
    base = dict(version=args.version,archive=digest(policy.parent/'CHECKPOINT.json'),manifest=digest(loc),
                seeds=args.seeds,model='edge-single',candidate_count=1)
    rows = read(loc)
    assert all(set(c)=={'token','frame_index','raw_path','sensor_root'} for c in rows)
    # Small adjacent groups keep the four-image decoder cache useful without separate model launches.
    chunk = 2 if len(rows)<200 else 6
    assigned = [c for i,c in enumerate(rows) if (i//chunk)%args.ranks==args.rank]
    pending=[]
    for c in assigned:
        f=out/(c['token']+'.json')
        if f.exists():
            o=read(f)
            assert all(o[k]==v for k,v in base.items()) and o['token']==c['token']
            produced(o,args.seeds)
        else:pending.append(c)

    def prepare(c):
        start=time.monotonic()
        if cfg['geometry']=='wide':
            obs=archived.observations(c,model,cfg['model'],'wide')
        else:
            from camera_geometry import apply_geometry
            obs=archived.infer.observations(c,cfg['model'],model.camera_ids)
            apply_geometry(obs,c,model,cfg)
        if cfg['ego_history_resampling']=='body_twist':
            obs['ego_pose_history']=archived.curved_history(obs['ego_pose_history'])
        return obs,time.monotonic()-start

    load_done = time.time(); first=None; elapsed_prepare=elapsed_predict=wait_images=0.
    device=str(torch.cuda.get_device_properties(0).uuid)
    with ThreadPoolExecutor(1) as ex:
        future=ex.submit(prepare,pending[0]) if pending and not args.plain else None
        for i,c in enumerate(pending):
            begin=time.monotonic()
            inputs,elapsed=future.result() if future is not None else prepare(c)
            wait_images+=time.monotonic()-begin; elapsed_prepare+=elapsed
            if not args.plain and i+1<len(pending):
                future=ex.submit(prepare,pending[i+1])
            begin=time.monotonic()
            if cache:cache.reset()
            plans=[];missing=[]
            for seed in args.seeds:
                try:
                    output=model.predict(archived.infer.PredictionInput(**inputs,inference_seed=seed))
                except ValueError as err:
                    if str(err)!=NO_TOKEN:raise
                    missing.append(dict(seed=seed,error=str(err)));plans.append(None)
                else:plans.append(archived.infer.trajectory(output).tolist())
            outcome={}
            if missing:
                outcome=dict(native_no_output=missing,generated_candidate_count_by_seed=[int(t is not None) for t in plans])
            elapsed_predict+=time.monotonic()-begin
            if first is None:first=time.time()
            archived.infer.write(out/(c['token']+'.json'),dict(base,token=c['token'],plans=plans,device=device,**outcome))
            del inputs
    save(Path(args.timings),dict(launch=launch,loaded=load_done,first=first,finished=time.time(),rank=args.rank,
         assigned=len(assigned),generated=len(pending),seeds=args.seeds,device=device,prepare_s=elapsed_prepare,
         wait_for_images_s=wait_images,predict_s=elapsed_predict,max_allocated_mb=torch.cuda.max_memory_allocated()/2**20))


if __name__=='__main__':main()
