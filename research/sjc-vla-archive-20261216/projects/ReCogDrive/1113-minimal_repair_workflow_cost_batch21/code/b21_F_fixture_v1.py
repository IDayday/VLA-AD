"""Engineering-only slices of accepted assets; never a formal training initialization."""
from b21_common_v1 import *


def main():
    import numpy as np
    cfg=dict(read(REPRO/'METHOD_SPEC.json')['config']);cfg.pop('engineering_recovery',None)
    folder=ROOT/'engineering/F_fixture_v1';folder.mkdir(parents=True,exist_ok=False)
    train=np.asarray(read(NV/'resources/DATA.json')['indices']['TRAIN'],np.int64)
    source=read(cfg['feedback']);paths={}
    for key in ['components','conditional_marginal']:
        values=np.load(source['arrays'][key],mmap_mode='r');path=folder/(key+'.npy')
        out=np.lib.format.open_memmap(path,mode='w+',dtype=values.dtype,shape=(len(train),*values.shape[1:]))
        for start in range(0,len(train),512):out[start:start+512]=values[train[start:start+512]]
        out.flush();paths[key]=str(path)
    np.save(folder/'INDICES.npy',train)
    feedback=folder/'FEEDBACK.json';save(feedback,dict(only_TRAIN=True,indices=str(folder/'INDICES.npy'),arrays=paths,engineering_only=True,source=ref(cfg['feedback'])))
    spec=read(REPRO/'METHOD_SPEC.json');ini=read(Path(spec['final']['scorer']['path']).parents[1]/'INITIALIZATION.json')
    prediction=read(ini['behavior_prediction']['path']);cache=np.load(prediction['result']['path'])
    meta=read(NV/'resources/DATA.json');ids=np.sort(np.asarray(meta['indices']['TRAIN']+meta['indices']['TUNE']))
    lookup={int(index):j for j,index in enumerate(cache['indices'])}
    destination=folder/'workflow/predictions/B21_F_DSW/TRAIN_TUNE';destination.mkdir(parents=True)
    from b21_pair_worker_v1 import artifact
    result=artifact(destination/'PREDICTED.npz',indices=ids,trajectories=cache['trajectories'][[lookup[int(i)] for i in ids]])
    save(destination/'COMPLETE.json',dict(status='ENGINEERING_ONLY_REUSED_BEHAVIOR_NOT_FORMAL_A',scenes=len(ids),result=result,source=ref(ini['behavior_prediction']['path'])))
    cfg.update(name='B21_F_DSW',workflow_root=str(folder/'workflow'),feedback=str(feedback))
    save(ROOT/'configs/F_DSW_INTEGRATION_V1.json',cfg)
    save(folder/'COMPLETE.json',dict(status='READY_B21_F_ENGINEERING_FIXTURE_ONLY',time=stamp(),formal_training_may_not_use_these_labels_or_A=True))
    print('B21_F_DSW_FIXTURE_READY',flush=True)


if __name__=='__main__':main()
