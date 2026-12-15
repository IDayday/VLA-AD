"""Independently exercise the official CPU controller and scorer on four stored three-seed submissions."""
import importlib.util,sys
from pathlib import Path
import numpy as np
from state import DATA,STAGE,case,read,write,SEEDS
from core_packs import source
sys.path.insert(0,str(STAGE.parent/'phase2/code'))
spec=importlib.util.spec_from_file_location('official_phase2',STAGE.parent/'phase2/code/service.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
def main():
    pairs=read(DATA/'accepted-pairs.json')
    general=next(t for t,p in sorted(pairs.items()) if p['chosen']['format']=='v3' and p['execution_alignment']=='aligned')
    tokens=[general,'84808faecf235a1f','b6b0d74d78435064','be5f6f380cea5595']
    evaluate=module.cpu()
    out={}
    for t in tokens:
        result={};p=pairs[t]['chosen'];path=Path(p['path'])
        for seed in SEEDS:
            k=str(seed);cached=source(path,p['format'],seed)
            inf=read(path/'inference.json')['runs'][k]
            submitted=inf['submitted_trajectory']
            assert submitted==inf['native_trajectory'][4:40:5]
            fresh=evaluate(case(t),submitted)
            metric=max(abs(fresh['metrics'][key]-float(value)) for key,value in p['scores'][k].items())
            pose=float(np.max(np.abs(np.asarray(fresh['simulated_poses'])-np.asarray(cached['simulated_poses']))))
            assert metric<=1e-9 and pose<=1e-8,(t,k,metric,pose)
            result[k]=dict(max_metric_difference=metric,max_simulated_pose_component_difference=pose)
        out[t]={'chosen':str(path),'seeds':result}
    write(DATA/'rescore-spot.json',{'official_cpu_only':True,'scenes':out})
    print(len(out),'scenes',sum(len(v['seeds']) for v in out.values()),'trajectories')
if __name__=='__main__':main()
