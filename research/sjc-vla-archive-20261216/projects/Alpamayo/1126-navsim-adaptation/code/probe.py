"""Run a second input protocol with the original checkpoint, route, poses and sampler."""
import sys
import torch
from adapter import infer
from resample import prepare
from cohorts import TASK

phase,stage,name,rank,ranks,*seeds=sys.argv[1:]
seeds=list(map(int,seeds))
variant={'frequency':'dense','interpolation':'flow','navigation':'cfg'}[phase]
root=TASK/'work'/phase
rows=infer.read(root/(stage+'.json'))[int(rank)::int(ranks)]
torch.set_num_threads(1)
assert torch.cuda.device_count()==1
driver=infer.load_model(name)
for case in rows:
    if variant=='cfg':
        assert name=='1.5'
        driver._cfg_guidance_weight=1.5
        obs=infer.observations(case,name,driver.camera_ids)
    else:
        obs=prepare(case,driver,name,variant)
    pred=[infer.trajectory(driver.predict(infer.PredictionInput(**obs,inference_seed=s))).tolist() for s in seeds]
    token=case['token']
    infer.write(root/stage/name/variant/(token+'.json'),dict(token=token,model=name,candidate_count=1,seeds=seeds,
                plans=pred,device=str(torch.cuda.get_device_properties(0).uuid)))
    print(token,flush=True)
